#!/usr/bin/env python3
"""Turns a copy of the official blake3 crate into turboblake, in place.

  patch_crate.py <crate dir> [package name]

Each patch must apply exactly once, so an upstream change that moves an
anchor stops the generator instead of producing a crate without its hook.
"""
import pathlib
import re
import sys

HOOK = """    debug_assert!(input.len() > CHUNK_LEN);
    let mut cv_array = [0; MAX_SIMD_DEGREE_OR_2 * OUT_LEN];
    let mut num_cvs =
        compress_subtree_wide::<J>(input, &key, chunk_counter, flags, platform, &mut cv_array);
"""

ENGINE_BUILD = r'''
// turboblake: the Bend engine (csrc/engine.c, the C that Bend2 emits for
// bend/lib/engine.bend), compiled with clang's SLP vectorizer tuned as in
// bend/build.sh, and beside it the GPU backend (csrc/turboblake_gpu.c,
// ADR 0017), which loads Metal or CUDA at run time; TURBOBLAKE_NO_GPU=1
// leaves that out. Without clang the crate builds as upstream's, engine-less.
fn build_bend_engine() {
    println!("cargo::rerun-if-changed=csrc/engine.c");
    println!("cargo::rerun-if-changed=csrc/turboblake_pool.c");
    println!("cargo::rerun-if-changed=csrc/turboblake_pool.h");
    println!("cargo::rerun-if-changed=csrc/turboblake_gpu.c");
    println!("cargo::rerun-if-changed=csrc/turboblake_kernels.h");
    println!("cargo::rerun-if-env-changed=TURBOBLAKE_TARGET_CPU");
    println!("cargo::rerun-if-env-changed=TURBOBLAKE_NO_GPU");
    if env::var_os("CARGO_FEATURE_STD").is_none() || env::var_os("CARGO_FEATURE_PURE").is_some() {
        return;
    }
    // The engine is POSIX C (threads, mmap): no engine on Windows yet, where
    // the crate is the official blake3 (ADR 0020).
    if env::var("CARGO_CFG_TARGET_FAMILY").unwrap_or_default() != "unix" {
        return;
    }
    let cc = env::var("CC").unwrap_or_else(|_| "clang".into());
    let version = std::process::Command::new(&cc)
        .arg("--version")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default();
    if !version.contains("clang") {
        println!(
            "cargo::warning=turboblake: no clang (set CC to one): building without the Bend \
             engine, as the official blake3"
        );
        return;
    }
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let use_neon = (is_arm() && is_neon())
        || (!is_no_neon() && !is_pure() && is_aarch64() && is_little_endian());
    let mut b = cc::Build::new();
    b.compiler(&cc)
        .file("csrc/engine.c")
        .file("csrc/turboblake_pool.c")
        .std("c11")
        .opt_level(3)
        .define("BEND_EMBED", None)
        .define("main", "b3e_bend_main")
        .warnings(false)
        .flag("-w");
    if use_neon {
        b.define("BLAKE3_USE_NEON", "1");
    }
    // tuned for the machine that builds, unless cross-compiling
    // TURBOBLAKE_TARGET_CPU (e.g. "-march=x86-64-v3") sets a baseline instead,
    // for binaries that must run on every machine of their target.
    match env::var("TURBOBLAKE_TARGET_CPU") {
        Ok(cpu) if !cpu.is_empty() => {
            b.flag(&cpu);
        }
        _ if env::var("HOST") == env::var("TARGET") && env::var_os("TURBOBLAKE_PORTABLE").is_none() => {
            b.flag(if arch == "x86_64" { "-march=native" } else { "-mcpu=native" });
        }
        _ => {}
    }
    for f in [
        "-slp-max-reg-size=512",
        "-slp-recursion-max-depth=100000",
        "-slp-threshold=-20",
        "-inline-threshold=20000",
    ] {
        b.flag("-mllvm").flag(f);
    }
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let gpu = (os == "macos" || os == "linux") && env::var_os("TURBOBLAKE_NO_GPU").is_none();
    if gpu {
        b.file("csrc/turboblake_gpu.c");
    }
    b.compile("turboblake_engine");
    println!("cargo::rustc-link-lib=pthread");
    println!("cargo::rustc-cfg=turboblake");
    if gpu {
        println!("cargo::rustc-cfg=turboblake_gpu");
        if os == "linux" {
            println!("cargo::rustc-link-lib=dl");
        }
    }
}
'''

PATCHES = {
    "Cargo.toml": [
        ('name = "blake3"\n', 'name = "{name}"\n'),
        ('description = "the BLAKE3 hash function"\n',
         'description = "the BLAKE3 hash function, with big inputs hashed on every core by a Bend2 '
         'engine: a drop-in for the blake3 crate"\n'),
        ('repository = "https://github.com/BLAKE3-team/BLAKE3"\n',
         'repository = "https://github.com/gunta/turboblake"\n'
         'homepage = "https://gunta.github.io/turboblake/"\n'),
        ('documentation = "https://docs.rs/blake3"\n',
         'documentation = "https://docs.rs/turboblake"\n'
         'links = "turboblake_engine"\n'),
        ('[features]\n', '[lib]\nname = "blake3"\n\n[features]\n'),
    ],
    "build.rs": [
        ('        "blake3_wasm32_simd",\n    ];',
         '        "blake3_wasm32_simd",\n        "turboblake",\n        "turboblake_gpu",\n    ];'),
        ('    if is_wasm32() && is_wasm32_simd() {\n        build_wasm32_simd();\n    }\n',
         '    if is_wasm32() && is_wasm32_simd() {\n        build_wasm32_simd();\n    }\n\n'
         '    if !is_wasm32() {\n        build_bend_engine();\n    }\n'),
        ('fn main() -> Result<(), Box<dyn std::error::Error>> {\n',
         ENGINE_BUILD.lstrip("\n") + '\nfn main() -> Result<(), Box<dyn std::error::Error>> {\n'),
    ],
    # The hook asks whether the caller wanted rayon: a span the engine must
    # copy loses to rayon on every core, so those stay upstream's.
    "src/join.rs": [
        ('pub trait Join {\n',
         'pub trait Join {\n'
         '    /// turboblake: true for `RayonJoin`, whose callers hash on every core\n'
         '    const PARALLEL: bool = false;\n\n'),
        ('impl Join for RayonJoin {\n',
         'impl Join for RayonJoin {\n    const PARALLEL: bool = true;\n\n'),
    ],
    "src/ffi_neon.rs": [
        ('pub mod ffi {\n    unsafe extern "C" {\n        pub fn blake3_hash_many_neon(',
         'pub unsafe fn xof_many(\n'
         '    cv: &CVWords,\n'
         '    block: &[u8; BLOCK_LEN],\n'
         '    block_len: u8,\n'
         '    counter: u64,\n'
         '    flags: u8,\n'
         '    out: &mut [u8],\n'
         ') {\n'
         '    debug_assert_eq!(0, out.len() % BLOCK_LEN);\n'
         '    unsafe {\n'
         '        ffi::blake3_xof_many_neon(\n'
         '            cv.as_ptr(),\n'
         '            block.as_ptr(),\n'
         '            block_len,\n'
         '            counter,\n'
         '            flags,\n'
         '            out.as_mut_ptr(),\n'
         '            out.len() / BLOCK_LEN,\n'
         '        )\n'
         '    }\n'
         '}\n\n'
         '#[unsafe(no_mangle)]\n'
         'pub extern "C" fn blake3_compress_xof_portable(\n'
         '    cv: *const u32,\n'
         '    block: *const u8,\n'
         '    block_len: u8,\n'
         '    counter: u64,\n'
         '    flags: u8,\n'
         '    out: *mut u8,\n'
         ') {\n'
         '    unsafe {\n'
         '        let res = crate::portable::compress_xof(\n'
         '            &*(cv as *const [u32; 8]),\n'
         '            &*(block as *const [u8; 64]),\n'
         '            block_len,\n'
         '            counter,\n'
         '            flags,\n'
         '        );\n'
         '        core::ptr::copy_nonoverlapping(res.as_ptr(), out, 64);\n'
         '    }\n'
         '}\n\n'
         'pub mod ffi {\n    unsafe extern "C" {\n        pub fn blake3_xof_many_neon(\n'
         '            cv: *const u32,\n'
         '            block: *const u8,\n'
         '            block_len: u8,\n'
         '            counter: u64,\n'
         '            flags: u8,\n'
         '            out: *mut u8,\n'
         '            outblocks: usize,\n'
         '        );\n        pub fn blake3_hash_many_neon('),
    ],
    "src/platform.rs": [
        ('    } else if #[cfg(blake3_neon)] {\n        pub const MAX_SIMD_DEGREE: usize = 4;\n',
         '    } else if #[cfg(blake3_neon)] {\n        pub const MAX_SIMD_DEGREE: usize = 8;\n'),
        ('    } else if #[cfg(blake3_neon)] {\n        pub const MAX_SIMD_DEGREE_OR_2: usize = 4;\n',
         '    } else if #[cfg(blake3_neon)] {\n        pub const MAX_SIMD_DEGREE_OR_2: usize = 8;\n'),
        ('            #[cfg(blake3_neon)]\n            Platform::NEON => 4,\n',
         '            #[cfg(blake3_neon)]\n            Platform::NEON => 8,\n'),
        ('        mut counter: u64,\n        flags: u8,\n        out: &mut [u8],\n    ) {\n        debug_assert_eq!(0, out.len() % BLOCK_LEN, "whole blocks only");\n'
         '        if out.is_empty() {\n'
         '            // The current assembly implementation always outputs at least 1 block.\n'
         '            return;\n'
         '        }\n'
         '        match self {\n',
         '        #[allow(unused_mut)] mut counter: u64,\n        flags: u8,\n        out: &mut [u8],\n    ) {\n        debug_assert_eq!(0, out.len() % BLOCK_LEN, "whole blocks only");\n'
         '        if out.is_empty() {\n'
         '            // The current assembly implementation always outputs at least 1 block.\n'
         '            return;\n'
         '        }\n'
         '        #[cfg(all(turboblake, feature = "std"))]\n'
         '        {\n'
         '            crate::bend::xof_many(cv, block, block_len, counter, flags, out);\n'
         '            return;\n'
         '        }\n'
         '        #[allow(unreachable_code)]\n'
         '        match self {\n'
         '            #[cfg(blake3_neon)]\n'
         '            Platform::NEON => unsafe {\n'
         '                crate::neon::xof_many(cv, block, block_len, counter, flags, out)\n'
         '            },\n'),
    ],
    "src/lib.rs": [
        ('mod io;\nmod join;\n',
         'mod io;\nmod join;\n\n#[cfg(feature = "std")]\npub mod bend;\n#[cfg(feature = "std")]\npub mod gpu;\n'),
        (HOOK, HOOK.replace("    let mut cv_array",
                            "    // turboblake: a big subtree goes to the Bend engine, on every core\n"
                            "    #[cfg(all(turboblake, feature = \"std\"))]\n"
                            "    if let Some(pair) = bend::subtree(input, key, chunk_counter, flags, platform, J::PARALLEL) {\n"
                            "        return pair;\n"
                            "    }\n"
                            "    let mut cv_array", 1)),
    ],
}


def main():
    crate = pathlib.Path(sys.argv[1])
    name = sys.argv[2] if len(sys.argv) > 2 else "turboblake"
    # turboblake's own version (bend/VERSION, every package's), not upstream's;
    # a [patch] copy named blake3 keeps upstream's, which its dependents ask for
    if name != "blake3":
        version = (pathlib.Path(__file__).resolve().parent.parent / "VERSION").read_text().strip()
        toml = crate / "Cargo.toml"
        s = toml.read_text()
        s, n = re.subn(r'^version = "[^"]*"$', f'version = "{version}"', s, count=1, flags=re.M)
        if n != 1:
            sys.exit(f"patch_crate.py: {toml}: no version line")
        toml.write_text(s)
    for rel, pairs in PATCHES.items():
        path = crate / rel
        s = path.read_text()
        for old, new in pairs:
            new = new.replace("{name}", name)
            if s.count(old) != 1:
                sys.exit(f"patch_crate.py: {path}: anchor not found once:\n{old}")
            s = s.replace(old, new)
        path.write_text(s)


if __name__ == "__main__":
    main()
