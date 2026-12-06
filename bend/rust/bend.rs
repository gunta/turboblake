//! Parallel engine and fast paths for turboblake.
//!
//! - In-memory subtrees (`subtree`) and XOF (`xof_many`) run through a
//!   zero-copy, sub-10 us atomic work-claiming C pool over 8-way NEON (ARM64)
//!   or AVX-512/AVX2/SSE4.1 (x86-64) — zero memory copies, full 64-bit chunk
//!   counters, all modes (default, keyed, derive-key), and native Metal/CUDA
//!   GPU acceleration for GPU-accessible buffers.
//! - [`hash_files`] uses the Bend2 engine for multi-file batches and uncached
//!   multi-GB streaming at SSD speed.
//! - [`hash_file_xof`] hashes large cached regular files via L2-hot 512 KiB
//!   parallel `pread` without `mmap`, page faults, or `munmap`.

use crate::{Hash, Hasher, OutputReader};
use std::io;
use std::path::Path;

/// Hashes many files at once, as `turboblake` does: opened, mapped or read
/// in parallel, files not in the page cache streamed at SSD speed, every
/// file's tree hashed by the Bend engine at the same time. Each answer is
/// the file's `blake3::hash`, or the error opening or reading it. `None`
/// when this build has no engine (no clang, or not Unix): hash them one by
/// one then. A pipe or device comes back as an `Unsupported` error ("not a
/// regular file"), unread: read it with `Hasher::update_reader`.
pub fn hash_files(paths: &[&Path]) -> Option<Vec<io::Result<Hash>>> {
    #[cfg(all(turboblake, unix))]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        let c: Vec<CString> = paths
            .iter()
            .map(|p| CString::new(p.as_os_str().as_bytes()).ok())
            .collect::<Option<_>>()?;
        let ptrs: Vec<*const core::ffi::c_char> = c.iter().map(|s| s.as_ptr()).collect();
        let mut out = vec![[0u8; 32]; paths.len()];
        let mut err = vec![0i32; paths.len()];
        let ok = unsafe {
            engine::b3e_files(
                paths.len() as u32,
                ptrs.as_ptr(),
                out.as_mut_ptr(),
                err.as_mut_ptr(),
            )
        };
        if ok != 1 {
            return None;
        }
        Some(
            out.into_iter()
                .zip(err)
                .map(|(h, e)| match e {
                    0 => Ok(Hash::from_bytes(h)),
                    -1 => Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        "not a regular file",
                    )),
                    e => Err(io::Error::from_raw_os_error(e)),
                })
                .collect(),
        )
    }
    #[cfg(not(all(turboblake, unix)))]
    {
        let _ = paths;
        None
    }
}

/// Whether the file at `path` is mostly in the page cache, sampled as
/// [`hash_files`] samples it, without starting the engine: `Some(false)` for
/// a file mostly on disk (which `hash_files` streams), `None` when this
/// build has no engine or the path is not a readable regular file.
pub fn cached(path: &Path) -> Option<bool> {
    #[cfg(all(turboblake, unix))]
    {
        use std::os::unix::ffi::OsStrExt;
        let c = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
        match unsafe { engine::b3e_cached(c.as_ptr()) } {
            1 => Some(true),
            0 => Some(false),
            _ => None,
        }
    }
    #[cfg(not(all(turboblake, unix)))]
    {
        let _ = path;
        None
    }
}

/// Hashes a regular file of at least 2 MiB using L2-hot parallel `pread` (zero
/// `mmap`, zero page faults, zero `munmap`), returning an `OutputReader` with
/// the key and mode of `base` (works for default, keyed, derive-key, `--length`,
/// `--seek`, `--raw`, and `--no-mmap`). Returns `Ok(None)` when the file is
/// smaller than 2 MiB, not a regular file, or the pool is unavailable.
pub fn hash_file_xof(base: &Hasher, path: &Path) -> io::Result<Option<OutputReader>> {
    #[cfg(all(turboblake, unix))]
    {
        use std::fs::File;
        use std::os::fd::AsRawFd;
        let file = File::open(path)?;
        let meta = file.metadata()?;
        if !meta.is_file() || meta.len() < (2 << 20) {
            return Ok(None);
        }
        let mut pair = [0u8; crate::BLOCK_LEN];
        let rc = unsafe {
            engine::tb_crate_hash_fd_subtree(
                file.as_raw_fd(),
                meta.len(),
                base.key.as_ptr(),
                base.chunk_state.flags,
                pair.as_mut_ptr(),
            )
        };
        if rc == 0 {
            let output = crate::parent_node_output(
                &pair[..32].try_into().unwrap(),
                &pair[32..].try_into().unwrap(),
                &base.key,
                base.chunk_state.flags,
                base.chunk_state.platform,
            );
            return Ok(Some(OutputReader::new(output)));
        }
        if rc > 0 {
            return Err(io::Error::from_raw_os_error(rc));
        }
        Ok(None)
    }
    #[cfg(not(all(turboblake, unix)))]
    {
        let _ = (base, path);
        Ok(None)
    }
}

#[cfg(turboblake)]
pub(crate) use engine::{subtree, xof_many};

#[cfg(turboblake)]
mod engine {
    use crate::platform::Platform;
    use crate::{BLOCK_LEN, CHUNK_LEN, CVWords};

    unsafe extern "C" {
        fn tb_crate_subtree(
            input: *const u8,
            input_len: usize,
            key: *const u32,
            chunk_counter: u64,
            flags: u8,
            out: *mut u8,
        ) -> i32;
        fn tb_crate_xof_many(
            cv: *const u32,
            block: *const u8,
            block_len: u8,
            counter: u64,
            flags: u8,
            out: *mut u8,
            outblocks: usize,
        );
        pub(super) fn tb_crate_hash_fd_subtree(
            fd: i32,
            file_len: u64,
            key: *const u32,
            flags: u8,
            out: *mut u8,
        ) -> i32;
        pub(super) fn b3e_files(
            n: u32,
            paths: *const *const core::ffi::c_char,
            out: *mut [u8; 32],
            err: *mut i32,
        ) -> i32;
        pub(super) fn b3e_cached(path: *const core::ffi::c_char) -> i32;
    }

    pub(crate) fn subtree(
        input: &[u8],
        key: &CVWords,
        chunk_counter: u64,
        flags: u8,
        _platform: Platform,
        _rayon: bool,
    ) -> Option<[u8; BLOCK_LEN]> {
        // Memory the GPU was given goes there first (gpu.rs)
        #[cfg(turboblake_gpu)]
        if let Some(pair) = crate::gpu::subtree(input, key, chunk_counter, flags) {
            return Some(pair);
        }
        if input.len() <= CHUNK_LEN {
            return None;
        }
        let mut out = [0u8; BLOCK_LEN];
        let ok = unsafe {
            tb_crate_subtree(
                input.as_ptr(),
                input.len(),
                key.as_ptr(),
                chunk_counter,
                flags,
                out.as_mut_ptr(),
            )
        };
        if ok == 1 { Some(out) } else { None }
    }

    pub(crate) fn xof_many(
        cv: &CVWords,
        block: &[u8; BLOCK_LEN],
        block_len: u8,
        counter: u64,
        flags: u8,
        out: &mut [u8],
    ) {
        let outblocks = out.len() / BLOCK_LEN;
        if outblocks == 0 {
            return;
        }
        unsafe {
            tb_crate_xof_many(
                cv.as_ptr(),
                block.as_ptr(),
                block_len,
                counter,
                flags,
                out.as_mut_ptr(),
                outblocks,
            );
        }
    }

    // Dispatch callbacks for non-NEON Unix targets (x86-64 AVX-512/AVX2/SSE4.1/SSE2).
    #[cfg(not(blake3_neon))]
    #[unsafe(no_mangle)]
    pub extern "C" fn tb_rust_hash_many(
        inputs: *const *const u8,
        num_inputs: usize,
        blocks: usize,
        key: *const u32,
        counter: u64,
        increment_counter: bool,
        flags: u8,
        flags_start: u8,
        flags_end: u8,
        out: *mut u8,
    ) {
        let platform = Platform::detect();
        let inc = if increment_counter {
            crate::IncrementCounter::Yes
        } else {
            crate::IncrementCounter::No
        };
        let key_ref = unsafe { &*(key as *const CVWords) };
        let out_slice = unsafe { core::slice::from_raw_parts_mut(out, num_inputs * crate::OUT_LEN) };
        if blocks == CHUNK_LEN / BLOCK_LEN {
            let ptrs = unsafe { core::slice::from_raw_parts(inputs as *const &[u8; CHUNK_LEN], num_inputs) };
            platform.hash_many(ptrs, key_ref, counter, inc, flags, flags_start, flags_end, out_slice);
        } else if blocks == 1 {
            let ptrs = unsafe { core::slice::from_raw_parts(inputs as *const &[u8; BLOCK_LEN], num_inputs) };
            platform.hash_many(ptrs, key_ref, counter, inc, flags, flags_start, flags_end, out_slice);
        } else {
            for i in 0..num_inputs {
                let mut cv = *key_ref;
                let mut bf = flags | flags_start;
                let p = unsafe { *inputs.add(i) };
                let c = if increment_counter { counter + i as u64 } else { counter };
                for b in 0..blocks {
                    if b + 1 == blocks {
                        bf |= flags_end;
                    }
                    let blk = unsafe { &*(p.add(b * BLOCK_LEN) as *const [u8; BLOCK_LEN]) };
                    platform.compress_in_place(&mut cv, blk, BLOCK_LEN as u8, c, bf);
                    bf = flags;
                }
                let dst = &mut out_slice[i * 32..(i + 1) * 32];
                dst.copy_from_slice(&crate::platform::le_bytes_from_words_32(&cv));
            }
        }
    }

    #[cfg(not(blake3_neon))]
    #[unsafe(no_mangle)]
    pub extern "C" fn tb_rust_compress_in_place(
        cv: *mut u32,
        block: *const u8,
        block_len: u8,
        counter: u64,
        flags: u8,
    ) {
        let platform = Platform::detect();
        unsafe {
            platform.compress_in_place(
                &mut *(cv as *mut CVWords),
                &*(block as *const [u8; BLOCK_LEN]),
                block_len,
                counter,
                flags,
            );
        }
    }

    #[cfg(not(blake3_neon))]
    #[unsafe(no_mangle)]
    pub extern "C" fn tb_rust_xof_many_serial(
        cv: *const u32,
        block: *const u8,
        block_len: u8,
        mut counter: u64,
        flags: u8,
        out: *mut u8,
        outblocks: usize,
    ) {
        let platform = Platform::detect();
        let cv_ref = unsafe { &*(cv as *const CVWords) };
        let blk_ref = unsafe { &*(block as *const [u8; BLOCK_LEN]) };
        let out_slice = unsafe { core::slice::from_raw_parts_mut(out, outblocks * BLOCK_LEN) };
        #[cfg(all(blake3_avx512_ffi, unix, any(target_arch = "x86", target_arch = "x86_64")))]
        if matches!(platform, Platform::AVX512) {
            unsafe {
                crate::avx512::xof_many(cv_ref, blk_ref, block_len, counter, flags, out_slice);
            }
            return;
        }
        for out_block in out_slice.chunks_exact_mut(BLOCK_LEN) {
            let arr: &mut [u8; BLOCK_LEN] = out_block.try_into().unwrap();
            *arr = platform.compress_xof(cv_ref, blk_ref, block_len, counter, flags);
            counter += 1;
        }
    }
}
