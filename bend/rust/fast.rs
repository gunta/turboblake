//! turboblake's fast path.
//!
//! This is the official b3sum, on this crate's library, with three additions:
//!
//! - In the default mode (32-byte output, no seek, no --keyed, --derive-key,
//!   --check or --no-mmap), a batch of files the engine is faster on is
//!   hashed many at a time by the Bend engine (`blake3::bend::hash_files`):
//!   opened in parallel, mapped or read, files not in the page cache
//!   streamed at SSD speed, every file's tree at once. Each file's line is
//!   then printed by the same code as upstream's, in order.
//! - Everything else goes through upstream's `hash_one_input`, where a small
//!   file is hashed on one thread (`update_path`): starting rayon's threads
//!   costs more than they save on it.
//! - rayon's threads start when a file first needs them (`pool`), not
//!   before the first file.
//! - --check reads its lines a batch at a time and hashes their files as a
//!   batch of arguments is hashed (`check_batch`).
//! - --recursive (b3sum has no such flag) hashes the regular files in each
//!   directory given and in every directory under it, as `find DIR -type f`
//!   lists them; a thread walks them ahead of the hashing (`walk`).
//!
//! The engine is not faster on everything (ADR 0016). Starting it costs
//! about what a few small files cost upstream, and one big file in the page
//! cache is bound by its page faults, which upstream's mapping takes as fast
//! as the engine's. So a batch goes to the engine when it holds many files,
//! more than one big one, or a big one mostly on disk.

use super::{Args, FilepathString, filepath_to_string};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::fs::File;
use std::io::{self, BufRead, Read, Write};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;

/// Files a batch: bounds the memory of files read into the heap, and keeps
/// lines coming for a long list.
const BATCH: usize = 2048;
/// A batch of more files than this goes to the engine unseen (its parallel
/// opens win); a smaller one is looked at first.
const FEW: usize = 16;
/// The engine overlaps big files' page faults, one file's with another's:
/// it takes a few files when, past the biggest, they hold this much.
const REST: u64 = 32 << 20;
/// Below this size a single file is read on the stack and hashed on one thread
/// with 8-way NEON (zero mmap, zero malloc, zero thread spawn).
const SMALL_FILE: u64 = 2 << 20;
/// Below this size a read input is hashed on one thread.
const SERIAL_COLD: u64 = 1 << 20;

/// rayon's threads are running.
static RAYON: AtomicBool = AtomicBool::new(false);

/// Runs main's work in a pool of n threads if --num-threads asked for one,
/// as upstream does; otherwise in rayon's global pool, whose threads start
/// when a file first needs them.
pub(crate) fn pool<R: Send>(n: Option<usize>, work: impl FnOnce() -> R + Send) -> anyhow::Result<R> {
    match n {
        Some(n) => {
            RAYON.store(true, Ordering::Relaxed);
            Ok(rayon_core::ThreadPoolBuilder::new().num_threads(n).build()?.install(work))
        }
        None => Ok(work()),
    }
}

/// Reads a small regular file in L1-hot 64 KiB stack chunks and hashes on one
/// thread (each 64 KiB chunk stays below TB_DEFAULT_MIN, avoiding cold thread
/// pool creation, mmap/munmap, and heap allocation).
fn read_small_serial(hasher: &mut blake3::Hasher, file: &mut File) -> io::Result<()> {
    let mut buf = [0u8; 64 << 10];
    loop {
        match file.read(&mut buf) {
            Ok(0) => return Ok(()),
            Ok(n) => {
                hasher.update(&buf[..n]);
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
}

/// Hashes a file below 2 MiB via L1-hot stack reads (zero mmap/munmap, zero
/// cold thread spawn), falling back to `update_mmap` for non-regular or larger files.
pub(crate) fn update_path(hasher: &mut blake3::Hasher, path: &Path) -> io::Result<()> {
    let mut file = File::open(path)?;
    let meta = file.metadata()?;
    if meta.is_file() && meta.len() <= SMALL_FILE {
        return read_small_serial(hasher, &mut file);
    }
    drop(file);
    hasher.update_mmap(path)?;
    Ok(())
}

/// Fast buffered hex output for `--length` (XOF): fills 256 KiB chunks via
/// parallel SIMD XOF and encodes with a lookup table in one write per chunk,
/// avoiding upstream's per-64-byte allocation and lock overhead.
pub(crate) fn write_hex_output(mut output: blake3::OutputReader, args: &Args) -> io::Result<()> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut rem = args.len();
    let stdout = io::stdout();
    let mut out = stdout.lock();
    if rem <= 64 {
        let mut raw = [0u8; 64];
        let mut hex = [0u8; 128];
        let n = rem as usize;
        output.fill(&mut raw[..n]);
        for i in 0..n {
            hex[2 * i] = HEX[(raw[i] >> 4) as usize];
            hex[2 * i + 1] = HEX[(raw[i] & 0xf) as usize];
        }
        out.write_all(&hex[..2 * n])?;
        return Ok(());
    }
    let chunk = (rem as usize).min(256 << 10);
    let mut raw = vec![0u8; chunk];
    let mut hex = vec![0u8; chunk * 2];
    while rem > 0 {
        let n = (rem as usize).min(raw.len());
        output.fill(&mut raw[..n]);
        for i in 0..n {
            let b = raw[i];
            hex[2 * i] = HEX[(b >> 4) as usize];
            hex[2 * i + 1] = HEX[(b & 0xf) as usize];
        }
        out.write_all(&hex[..2 * n])?;
        rem -= n as u64;
    }
    Ok(())
}

/// Fast buffered raw output for `--raw --length` (XOF): 256 KiB parallel XOF
/// chunks instead of `io::copy`'s 8 KiB buffer.
pub(crate) fn write_raw_output(mut output: blake3::OutputReader, args: &Args) -> io::Result<()> {
    let mut rem = args.len();
    let stdout = io::stdout();
    let mut out = stdout.lock();
    let chunk = (rem as usize).min(256 << 10);
    let mut buf = vec![0u8; chunk.max(64)];
    while rem > 0 {
        let n = (rem as usize).min(buf.len());
        output.fill(&mut buf[..n]);
        out.write_all(&buf[..n])?;
        rem -= n as u64;
    }
    Ok(())
}

#[cfg(unix)]
#[cfg(unix)]
/// Blocks of a read input: a power of two, so each is a whole subtree at
/// its offset, and `update_rayon` spreads it over every core.
const BLOCK: usize = 32 << 20;
/// Threads reading one block of a regular file at once (`read_at`): one
/// pread copies ~20 GB/s out of the page cache, about half what the cores
/// hash.
const READERS: usize = 4;

#[cfg(unix)]
/// Where read input comes from: a regular file (positional reads from an
/// offset, several at once) or anything else (in order).
pub(crate) enum Source<'a> {
    At(&'a File, u64),
    Seq(&'a mut (dyn Read + Send)),
}

#[cfg(unix)]
/// Upstream's `update_reader`, which reads 64 KiB at a time and hashes them
/// on one thread (~2 GB/s here): this reads `BLOCK`s on a thread of its
/// own while the block before hashes on every core. A regular file's block
/// takes `READERS` positional reads at once; either way it reads up to the
/// end, as upstream does, and maps nothing (--no-mmap, stdin).
pub(crate) fn update_read(hasher: &mut blake3::Hasher, mut src: Source) -> io::Result<u64> {
    let mut first = vec![0u8; BLOCK];
    let n = fill(&mut src, &mut first)?;
    if n < BLOCK {
        if (n as u64) < SERIAL_COLD {
            hasher.update(&first[..n]);
        } else {
            RAYON.store(true, Ordering::Relaxed);
            hasher.update_rayon(&first[..n]);
        }
        return Ok(n as u64);
    }
    RAYON.store(true, Ordering::Relaxed);
    let (full_tx, full_rx) = mpsc::sync_channel::<(Vec<u8>, usize)>(1);
    let (free_tx, free_rx) = mpsc::sync_channel::<Vec<u8>>(2);
    free_tx.send(vec![0u8; BLOCK]).ok();
    std::thread::scope(|s| {
        let reader = s.spawn(move || -> io::Result<()> {
            while let Ok(mut buf) = free_rx.recv() {
                let n = fill(&mut src, &mut buf)?;
                if n == 0 || full_tx.send((buf, n)).is_err() || n < BLOCK {
                    break;
                }
            }
            Ok(())
        });
        let mut total = n as u64;
        hasher.update_rayon(&first);
        free_tx.send(first).ok();
        // every block the reader sent, to the last: it may be done reading
        // (and the buffer not wanted back) before this one hashes
        for (buf, n) in full_rx {
            hasher.update_rayon(&buf[..n]);
            total += n as u64;
            free_tx.send(buf).ok();
        }
        drop(free_tx);
        reader.join().expect("turboblake: reader panicked")?;
        Ok(total)
    })
}

#[cfg(unix)]
/// Fills buf up to its end or the input's, and says how far.
fn fill(src: &mut Source, buf: &mut [u8]) -> io::Result<usize> {
    match src {
        Source::Seq(r) => read_full(|b, _| r.read(b), buf),
        Source::At(f, off) => {
            let (file, at): (&File, u64) = (f, *off);
            let per = buf.len().div_ceil(READERS);
            let got: Vec<io::Result<usize>> = std::thread::scope(|s| {
                let parts: Vec<_> = buf
                    .chunks_mut(per)
                    .enumerate()
                    .map(|(i, part)| s.spawn(move || read_full(|b, k| file.read_at(b, at + (i * per + k) as u64), part)))
                    .collect();
                parts.into_iter().map(|h| h.join().expect("turboblake: reader panicked")).collect()
            });
            // the input ends where the first part came up short
            let mut n = 0;
            for (i, g) in got.into_iter().enumerate() {
                let g = g?;
                n += g;
                if g < per.min(buf.len() - i * per) {
                    break;
                }
            }
            *off += n as u64;
            Ok(n)
        }
    }
}

#[cfg(unix)]
/// Reads into buf until it is full or the input ends; retries interrupts.
/// read gets the rest of buf and how much of it is already read.
fn read_full(mut read: impl FnMut(&mut [u8], usize) -> io::Result<usize>, buf: &mut [u8]) -> io::Result<usize> {
    let mut n = 0;
    while n < buf.len() {
        match read(&mut buf[n..], n) {
            Ok(0) => break,
            Ok(k) => n += k,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(n)
}

/// A file opened for --no-mmap: read as `update_read` reads, from its start.
#[cfg(not(unix))]
pub(crate) fn update_file(hasher: &mut blake3::Hasher, file: File) -> io::Result<()> {
    hasher.update_reader(file).map(|_| ())
}

/// A file opened for --no-mmap: read as `update_read` reads, from its start.
#[cfg(unix)]
pub(crate) fn update_file(hasher: &mut blake3::Hasher, mut file: File) -> io::Result<()> {
    let meta = file.metadata()?;
    if meta.is_file() {
        if meta.len() <= SMALL_FILE {
            return read_small_serial(hasher, &mut file);
        }
        update_read(hasher, Source::At(&file, 0))?;
    } else {
        update_read(hasher, Source::Seq(&mut file))?;
    }
    Ok(())
}

/// Standard input, read as `update_read` reads: from where its offset is
/// to the end, and the offset left at the end, as reading it leaves it.
/// Read through fd 0 itself: nothing has read stdin's buffer before this.
#[cfg(not(unix))]
pub(crate) fn update_stdin(hasher: &mut blake3::Hasher) -> io::Result<()> {
    hasher.update_reader(io::stdin().lock()).map(|_| ())
}

/// Standard input, read as `update_read` reads: from where its offset is
/// to the end, and the offset left at the end, as reading it leaves it.
/// Read through fd 0 itself: nothing has read stdin's buffer before this.
#[cfg(unix)]
pub(crate) fn update_stdin(hasher: &mut blake3::Hasher) -> io::Result<()> {
    use std::io::Seek;
    use std::os::fd::FromRawFd;
    let _lock = io::stdin().lock();
    // SAFETY: fd 0 stays open for the process; ManuallyDrop never closes it.
    let file = std::mem::ManuallyDrop::new(unsafe { File::from_raw_fd(0) });
    let mut f: &File = &file;
    match (file.metadata(), f.stream_position()) {
        (Ok(m), Ok(at)) if m.is_file() => {
            let n = update_read(hasher, Source::At(&file, at))?;
            f.seek(io::SeekFrom::Start(at + n))?;
        }
        _ => {
            update_read(hasher, Source::Seq(&mut f))?;
        }
    }
    Ok(())
}

/// A path to hash, or a directory --recursive could not list.
type Walked = Result<PathBuf, (PathBuf, io::Error)>;

/// The inputs main hashes, in order, each with its hash if the engine took
/// it: the arguments, or with --recursive what `walk` finds in them. They
/// are taken `BATCH` at a time, and a batch the engine is faster on is
/// hashed at once.
pub(crate) struct Inputs<'a> {
    on: bool,
    paths: Box<dyn Iterator<Item = Walked> + 'a>,
    batch: VecDeque<(PathBuf, Option<io::Result<blake3::Hash>>)>,
}

impl<'a> Inputs<'a> {
    pub(crate) fn new(args: &'a Args) -> Self {
        let on = !args.check()
            && !args.keyed()
            && args.inner.derive_key.is_none()
            && args.len() == blake3::OUT_LEN as u64
            && args.seek() == 0
            && !args.no_mmap()
            && std::env::var("TURBOBLAKE").as_deref() != Ok("0");
        let paths: Box<dyn Iterator<Item = Walked> + 'a> = if args.inner.recursive {
            Box::new(walk(args.file_args.clone()))
        } else {
            Box::new(args.file_args.iter().cloned().map(Ok))
        };
        Inputs { on, paths, batch: VecDeque::new() }
    }

    fn load(&mut self) {
        let walked: Vec<Walked> = self.paths.by_ref().take(BATCH).collect();
        let mut which = Vec::new();
        let mut paths: Vec<&Path> = Vec::new();
        for (i, w) in walked.iter().enumerate() {
            if let Ok(p) = w {
                if p.as_path() != Path::new("-") {
                    which.push(i);
                    paths.push(p);
                }
            }
        }
        let mut hashes: Vec<Option<io::Result<blake3::Hash>>> = walked.iter().map(|_| None).collect();
        if self.on && engine_wins(&paths) {
            match blake3::bend::hash_files(&paths) {
                Some(rs) => {
                    for (i, r) in which.into_iter().zip(rs) {
                        hashes[i] = match r {
                            Err(e) if e.kind() == io::ErrorKind::Unsupported => None,
                            r => Some(r),
                        };
                    }
                }
                None => self.on = false,
            }
        }
        self.batch.extend(walked.into_iter().zip(hashes).map(|(w, h)| match w {
            Ok(p) => (p, h),
            Err((dir, e)) => (dir, Some(Err(e))),
        }));
    }
}

impl Iterator for Inputs<'_> {
    type Item = (PathBuf, Option<io::Result<blake3::Hash>>);

    fn next(&mut self) -> Option<Self::Item> {
        if self.batch.is_empty() {
            self.load();
        }
        self.batch.pop_front()
    }
}

/// --recursive: the arguments, each directory among them replaced by the
/// regular files in it and in every directory under it, depth first and
/// each directory's entries in name order, as `find DIR -type f` lists
/// them: links inside are not followed (a link given as an argument is),
/// and fifos, sockets and devices are skipped. A thread of its own walks
/// them, up to two batches ahead of the hashing.
fn walk(args: Vec<PathBuf>) -> impl Iterator<Item = Walked> {
    let (tx, rx) = mpsc::sync_channel::<Walked>(2 * BATCH);
    std::thread::spawn(move || -> Result<(), mpsc::SendError<Walked>> {
        for arg in args {
            if arg.as_path() == Path::new("-") || !std::fs::metadata(&arg).is_ok_and(|m| m.is_dir()) {
                tx.send(Ok(arg))?;
                continue;
            }
            // each directory still being listed, its entries left in order
            let mut open = Vec::new();
            match list(&arg) {
                Ok(entries) => open.push(entries.into_iter()),
                Err(e) => tx.send(Err((arg, e)))?,
            }
            while let Some(entries) = open.last_mut() {
                match entries.next() {
                    None => drop(open.pop()),
                    Some((path, false)) => tx.send(Ok(path))?,
                    Some((path, true)) => match list(&path) {
                        Ok(entries) => open.push(entries.into_iter()),
                        Err(e) => tx.send(Err((path, e)))?,
                    },
                }
            }
        }
        Ok(())
    });
    rx.into_iter()
}

/// A directory's regular files and directories, in name order, each with
/// whether it is a directory. The type comes with the entry (d_type), so
/// most need no stat.
fn list(dir: &Path) -> io::Result<Vec<(PathBuf, bool)>> {
    let mut entries = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        if kind.is_dir() || kind.is_file() {
            entries.push((entry.path(), kind.is_dir()));
        }
    }
    // one directory's paths differ only in their last component
    entries.sort_unstable();
    Ok(entries)
}

// --check: a batch of lines at a time, their files hashed as `Inputs` hashes
// a batch of arguments; check_one_line takes each file's hash in order.
thread_local! {
    static CHECKED: RefCell<VecDeque<(PathBuf, io::Result<blake3::Hash>)>> = const { RefCell::new(VecDeque::new()) };
}

/// Reads the next `BATCH` lines of a checkfile, and has the engine hash
/// their files at once if it is faster on them (see `Inputs`).
pub(crate) fn check_batch(lines: &mut dyn BufRead, args: &Args) -> io::Result<Vec<String>> {
    let mut batch = Vec::new();
    while batch.len() < BATCH {
        let mut line = String::new();
        if lines.read_line(&mut line)? == 0 {
            break;
        }
        batch.push(line);
    }
    let on = !args.no_mmap() && std::env::var("TURBOBLAKE").as_deref() != Ok("0");
    let files: Vec<PathBuf> = batch
        .iter()
        .filter_map(|l| super::parse_check_line(l).ok().map(|p| p.file_path))
        .filter(|p| p.as_path() != Path::new("-"))
        .collect();
    let paths: Vec<&Path> = files.iter().map(|p| p.as_path()).collect();
    CHECKED.with_borrow_mut(|c| c.clear());
    if on && engine_wins(&paths) {
        if let Some(rs) = blake3::bend::hash_files(&paths) {
            CHECKED.with_borrow_mut(|c| c.extend(files.iter().cloned().zip(rs)));
        }
    }
    Ok(batch)
}

/// The hash the engine found for the next checked file, if it took it.
pub(crate) fn checked(path: &Path) -> Option<anyhow::Result<blake3::Hash>> {
    CHECKED.with_borrow_mut(|c| {
        if c.front().is_none_or(|(p, _)| p != path) {
            c.clear();
            return None;
        }
        match c.pop_front()?.1 {
            Err(e) if e.kind() == io::ErrorKind::Unsupported => None,
            r => Some(r.map_err(Into::into)),
        }
    })
}

/// Whether the engine hashes these files faster than upstream, one by one.
/// Single files always skip the Bend engine: >= 2 MiB uses parallel L2-hot
/// `pread` (`hash_file_xof`, zero mmap/page faults/heap zero-fill) and < 2 MiB
/// uses L1-hot stack reads on one thread.
fn engine_wins(paths: &[&Path]) -> bool {
    if paths.len() <= 1 {
        return false;
    }
    if paths.len() > FEW {
        return true;
    }
    let mut sizes: Vec<u64> = paths
        .iter()
        .filter_map(|p| std::fs::metadata(p).ok().filter(|m| m.is_file()).map(|m| m.len()))
        .collect();
    sizes.sort_by(|a, b| b.cmp(a));
    if sizes.len() < 2 {
        return false;
    }
    let rest: u64 = sizes[1..].iter().sum();
    rest >= REST
}

/// Prints one file's line from its hash, as `hash_one_input` does.
pub(crate) fn print(path: &Path, hash: io::Result<blake3::Hash>, args: &Args) -> anyhow::Result<()> {
    let hash = hash?;
    if args.raw() {
        io::stdout().lock().write_all(hash.as_bytes())?;
        return Ok(());
    }
    if args.no_names() {
        println!("{}", hash.to_hex());
        return Ok(());
    }
    let FilepathString {
        filepath_string,
        is_escaped,
    } = filepath_to_string(path);
    if is_escaped {
        print!("\\");
    }
    if args.tag() {
        println!("BLAKE3 ({}) = {}", filepath_string, hash.to_hex());
        return Ok(());
    }
    println!("{}  {}", hash.to_hex(), filepath_string);
    Ok(())
}
