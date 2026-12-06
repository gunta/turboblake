use anyhow::{bail, ensure};
use clap::Parser;
#[allow(unused_imports)]
use std::cmp;
use std::fs::File;
use std::io;
use std::io::prelude::*;
use std::path::{Path, PathBuf};

#[cfg(test)]
mod unit_tests;

mod fast;

// turboblake: messages start with the binary's name, "turboblake", or "b3sum"
// for the `replace` install, which stays byte-identical to upstream.
const NAME: &str = env!("CARGO_BIN_NAME");

const DERIVE_KEY_ARG: &str = "derive_key";
const KEYED_ARG: &str = "keyed";
const LENGTH_ARG: &str = "length";
const NO_NAMES_ARG: &str = "no_names";
const RAW_ARG: &str = "raw";
const TAG_ARG: &str = "tag";
const CHECK_ARG: &str = "check";

#[derive(Parser)]
#[command(version, max_term_width(100))]
struct Inner {
    /// Files to hash, or checkfiles to check
    ///
    /// When no file is given, or when - is given, read standard input.
    file: Vec<PathBuf>,

    /// Use the keyed mode, reading the 32-byte key from stdin
    #[arg(long, requires("file"))]
    keyed: bool,

    /// Use the key derivation mode, with the given context string
    ///
    /// Cannot be used with --keyed.
    #[arg(long, value_name("CONTEXT"), conflicts_with(KEYED_ARG))]
    derive_key: Option<String>,

    /// The number of output bytes, before hex encoding
    #[arg(
        short,
        long,
        default_value_t = blake3::OUT_LEN as u64,
        value_name("LEN")
    )]
    length: u64,

    /// The starting output byte offset, before hex encoding
    #[arg(long, default_value_t = 0, value_name("SEEK"))]
    seek: u64,

    /// The maximum number of threads to use
    ///
    /// By default, this is the number of logical cores. If this flag is
    /// omitted, or if its value is 0, RAYON_NUM_THREADS is also respected.
    #[arg(long, value_name("NUM"))]
    num_threads: Option<usize>,

    /// Disable memory mapping
    ///
    /// Currently this also disables multithreading.
    #[arg(long)]
    no_mmap: bool,

    /// Omit filenames in the output
    #[arg(long)]
    no_names: bool,

    /// Write raw output bytes to stdout, rather than hex
    ///
    /// --no-names is implied. In this case, only a single input is allowed.
    #[arg(long)]
    raw: bool,

    /// Output BSD-style checksums: BLAKE3 ([FILE]) = [HASH]
    #[arg(long)]
    tag: bool,

    /// Read BLAKE3 sums from the [FILE]s and check them
    #[arg(
        short,
        long,
        conflicts_with(DERIVE_KEY_ARG),
        conflicts_with(KEYED_ARG),
        conflicts_with(LENGTH_ARG),
        conflicts_with(RAW_ARG),
        conflicts_with(TAG_ARG),
        conflicts_with(NO_NAMES_ARG)
    )]
    check: bool,

    /// Skip printing OK for each checked file
    ///
    /// Must be used with --check.
    #[arg(long, requires(CHECK_ARG))]
    quiet: bool,

    /// Hash the files in each directory given, and in every directory under it
    ///
    /// Each regular file gets its own line, as `find DIR -type f` lists them,
    /// with each directory's entries in name order, so the output is a
    /// checkfile for --check. Symbolic links inside the directories are not
    /// followed. Files given are hashed as without it. (turboblake only.)
    #[arg(long, conflicts_with(CHECK_ARG), conflicts_with(RAW_ARG))]
    recursive: bool,
}

struct Args {
    inner: Inner,
    file_args: Vec<PathBuf>,
    base_hasher: blake3::Hasher,
}

impl Args {
    fn parse() -> anyhow::Result<Self> {
        // wild::args_os() is equivalent to std::env::args_os() on Unix,
        // but on Windows it adds support for globbing.
        let inner = Inner::parse_from(wild::args_os());
        let file_args = if !inner.file.is_empty() {
            inner.file.clone()
        } else {
            vec!["-".into()]
        };
        if inner.raw && file_args.len() > 1 {
            bail!("Only one filename can be provided when using --raw");
        }
        let base_hasher = if inner.keyed {
            // In keyed mode, since stdin is used for the key, we can't handle
            // `-` arguments. Input::open handles that case below.
            blake3::Hasher::new_keyed(&read_key_from_stdin()?)
        } else if let Some(ref context) = inner.derive_key {
            blake3::Hasher::new_derive_key(context)
        } else {
            blake3::Hasher::new()
        };
        Ok(Self {
            inner,
            file_args,
            base_hasher,
        })
    }

    fn num_threads(&self) -> Option<usize> {
        self.inner.num_threads
    }

    fn check(&self) -> bool {
        self.inner.check
    }

    fn raw(&self) -> bool {
        self.inner.raw
    }

    fn tag(&self) -> bool {
        self.inner.tag
    }

    fn no_mmap(&self) -> bool {
        self.inner.no_mmap
    }

    fn no_names(&self) -> bool {
        self.inner.no_names
    }

    fn len(&self) -> u64 {
        self.inner.length
    }

    fn seek(&self) -> u64 {
        self.inner.seek
    }

    fn keyed(&self) -> bool {
        self.inner.keyed
    }

    fn quiet(&self) -> bool {
        self.inner.quiet
    }
}

fn hash_path(args: &Args, path: &Path) -> anyhow::Result<blake3::OutputReader> {
    let mut hasher = args.base_hasher.clone();
    if path == Path::new("-") {
        if args.keyed() {
            bail!("Cannot open `-` in keyed mode");
        }
        // (turboblake: big blocks, read while the one before hashes)
        fast::update_stdin(&mut hasher)?;
    } else if args.no_mmap() {
        if let Some(mut output_reader) = blake3::bend::hash_file_xof(&args.base_hasher, path)? {
            output_reader.set_position(args.seek());
            return Ok(output_reader);
        }
        fast::update_file(&mut hasher, File::open(path)?)?;
    } else {
        // The fast path: Try to mmap the file and hash it with multiple threads.
        // turboblake: L2-hot parallel pread for >= 2 MiB (zero mmap/faults/munmap),
        // or L1-hot stack reads for smaller files.
        if let Some(mut output_reader) = blake3::bend::hash_file_xof(&args.base_hasher, path)? {
            output_reader.set_position(args.seek());
            return Ok(output_reader);
        }
        fast::update_path(&mut hasher, path)?;
    }
    let mut output_reader = hasher.finalize_xof();
    output_reader.set_position(args.seek());
    Ok(output_reader)
}

fn write_hex_output(output: blake3::OutputReader, args: &Args) -> anyhow::Result<()> {
    fast::write_hex_output(output, args)?;
    Ok(())
}

fn write_raw_output(output: blake3::OutputReader, args: &Args) -> anyhow::Result<()> {
    fast::write_raw_output(output, args)?;
    Ok(())
}

fn read_key_from_stdin() -> anyhow::Result<[u8; blake3::KEY_LEN]> {
    let mut bytes = Vec::with_capacity(blake3::KEY_LEN + 1);
    let n = std::io::stdin()
        .lock()
        .take(blake3::KEY_LEN as u64 + 1)
        .read_to_end(&mut bytes)?;
    if n < blake3::KEY_LEN {
        bail!(
            "expected {} key bytes from stdin, found {}",
            blake3::KEY_LEN,
            n,
        )
    } else if n > blake3::KEY_LEN {
        bail!("read more than {} key bytes from stdin", blake3::KEY_LEN)
    } else {
        Ok(bytes[..blake3::KEY_LEN].try_into().unwrap())
    }
}

struct FilepathString {
    filepath_string: String,
    is_escaped: bool,
}

// returns (string, did_escape)
fn filepath_to_string(filepath: &Path) -> FilepathString {
    let unicode_cow = filepath.to_string_lossy();
    let mut filepath_string = unicode_cow.to_string();
    // If we're on Windows, normalize backslashes to forward slashes. This
    // avoids a lot of ugly escaping in the common case, and it makes
    // checkfiles created on Windows more likely to be portable to Unix. It
    // also allows us to set a blanket "no backslashes allowed in checkfiles on
    // Windows" rule, rather than allowing a Unix backslash to potentially get
    // interpreted as a directory separator on Windows.
    if cfg!(windows) {
        filepath_string = filepath_string.replace('\\', "/");
    }
    let mut is_escaped = false;
    if filepath_string.contains(['\\', '\n', '\r']) {
        filepath_string = filepath_string
            .replace('\\', "\\\\")
            .replace('\n', "\\n")
            .replace('\r', "\\r");
        is_escaped = true;
    }
    FilepathString {
        filepath_string,
        is_escaped,
    }
}

fn hex_half_byte(c: char) -> anyhow::Result<u8> {
    // The hex characters in the hash must be lowercase for now, though we
    // could support uppercase too if we wanted to.
    if '0' <= c && c <= '9' {
        return Ok(c as u8 - '0' as u8);
    }
    if 'a' <= c && c <= 'f' {
        return Ok(c as u8 - 'a' as u8 + 10);
    }
    bail!("Invalid hex");
}

// The `check` command is a security tool. That means it's much better for a
// check to fail more often than it should (a false negative), than for a check
// to ever succeed when it shouldn't (a false positive). By forbidding certain
// characters in checked filepaths, we avoid a class of false positives where
// two different filepaths can get confused with each other.
fn check_for_invalid_characters(utf8_path: &str) -> anyhow::Result<()> {
    // Null characters in paths should never happen, but they can result in a
    // path getting silently truncated on Unix.
    if utf8_path.contains('\0') {
        bail!("Null character in path");
    }
    // Because we convert invalid UTF-8 sequences in paths to the Unicode
    // replacement character, multiple different invalid paths can map to the
    // same UTF-8 string.
    if utf8_path.contains('�') {
        bail!("Unicode replacement character in path");
    }
    // We normalize all Windows backslashes to forward slashes in our output,
    // so the only natural way to get a backslash in a checkfile on Windows is
    // to construct it on Unix and copy it over. (Or of course you could just
    // doctor it by hand.) To avoid confusing this with a directory separator,
    // we forbid backslashes entirely on Windows. Note that this check comes
    // after unescaping has been done.
    if cfg!(windows) && utf8_path.contains('\\') {
        bail!("Backslash in path");
    }
    Ok(())
}

fn unescape(mut path: &str) -> anyhow::Result<String> {
    let mut unescaped = String::with_capacity(2 * path.len());
    while let Some(i) = path.find('\\') {
        ensure!(i < path.len() - 1, "Invalid backslash escape");
        unescaped.push_str(&path[..i]);
        match path[i + 1..].chars().next().unwrap() {
            // Anything other than a recognized escape sequence is an error.
            'n' => unescaped.push_str("\n"),
            'r' => unescaped.push_str("\r"),
            '\\' => unescaped.push_str("\\"),
            _ => bail!("Invalid backslash escape"),
        }
        path = &path[i + 2..];
    }
    unescaped.push_str(path);
    Ok(unescaped)
}

#[derive(Debug)]
struct ParsedCheckLine {
    file_string: String,
    is_escaped: bool,
    file_path: PathBuf,
    expected_hash: blake3::Hash,
}

fn split_untagged_check_line(line_after_slash: &str) -> Option<(&str, &str)> {
    // Of the form "<hash>  <file>". The file might contain "  ", so we need to split from the
    // left.
    line_after_slash.split_once("  ")
}

fn split_tagged_check_line(line_after_slash: &str) -> Option<(&str, &str)> {
    // Of the form "BLAKE3 (<file>) = <hash>". The file might contain ") = ", so we need to split
    // from the *right*.
    let prefix = "BLAKE3 (";
    if !line_after_slash.starts_with(prefix) {
        return None;
    }
    line_after_slash[prefix.len()..].rsplit_once(") = ")
}

fn parse_check_line(mut line: &str) -> anyhow::Result<ParsedCheckLine> {
    // Trim off the trailing newlines, if any.
    line = line.trim_end_matches(['\r', '\n']);
    // If there's a backslash at the front of the line, that means we need to
    // unescape the path below. This matches the behavior of e.g. md5sum.
    let Some(first) = line.chars().next() else {
        bail!("Empty line");
    };
    let line_after_slash;
    let is_escaped;
    if first == '\\' {
        is_escaped = true;
        line_after_slash = &line[1..];
    } else {
        is_escaped = false;
        line_after_slash = line;
    }

    // Split the line. It might be "<hash>  <file>" or "BLAKE3 (<file>) = <hash>". The latter comes
    // from the --tag flag.
    let hash_hex;
    let file_str;
    if let Some((left, right)) = split_untagged_check_line(line_after_slash) {
        hash_hex = left;
        file_str = right;
    } else if let Some((left, right)) = split_tagged_check_line(line_after_slash) {
        file_str = left;
        hash_hex = right;
    } else {
        bail!("Invalid check line format");
    }

    // Decode the hex hash.
    ensure!(hash_hex.len() == 2 * blake3::OUT_LEN, "Invalid hash length");
    let mut hex_chars = hash_hex.chars();
    let mut hash_bytes = [0; blake3::OUT_LEN];
    for byte in &mut hash_bytes {
        let high_char = hex_chars.next().unwrap();
        let low_char = hex_chars.next().unwrap();
        *byte = 16 * hex_half_byte(high_char)? + hex_half_byte(low_char)?;
    }
    let expected_hash: blake3::Hash = hash_bytes.into();

    // Unescape and validate the filepath.
    let file_path_string = if is_escaped {
        unescape(file_str)?
    } else {
        file_str.to_string()
    };
    ensure!(!file_path_string.is_empty(), "empty file path");
    check_for_invalid_characters(&file_path_string)?;

    Ok(ParsedCheckLine {
        file_string: file_str.to_string(),
        is_escaped,
        file_path: file_path_string.into(),
        expected_hash,
    })
}

fn hash_one_input(path: &Path, args: &Args) -> anyhow::Result<()> {
    let output = hash_path(args, path)?;
    if args.raw() {
        write_raw_output(output, args)?;
        return Ok(());
    }
    if args.no_names() {
        write_hex_output(output, args)?;
        println!();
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
        print!("BLAKE3 ({}) = ", filepath_string);
        write_hex_output(output, args)?;
        println!();
        return Ok(());
    }
    write_hex_output(output, args)?;
    println!("  {}", filepath_string);
    Ok(())
}

// Returns true for success. Having a boolean return value here, instead of
// passing down the files_failed reference, makes it less likely that we might
// forget to set it in some error condition.
fn check_one_line(line: &str, args: &Args) -> bool {
    let parse_result = parse_check_line(&line);
    let ParsedCheckLine {
        file_string,
        is_escaped,
        file_path,
        expected_hash,
    } = match parse_result {
        Ok(parsed) => parsed,
        Err(e) => {
            eprintln!("{}: {}", NAME, e);
            return false;
        }
    };
    let file_string = if is_escaped {
        "\\".to_string() + &file_string
    } else {
        file_string
    };
    let found_hash: blake3::Hash;
    // turboblake: the engine may have hashed it with its batch (fast.rs)
    match fast::checked(&file_path).unwrap_or_else(|| {
        hash_path(args, &file_path).map(|mut output| {
            let mut found_hash_bytes = [0; blake3::OUT_LEN];
            output.fill(&mut found_hash_bytes);
            found_hash_bytes.into()
        })
    }) {
        Ok(hash) => found_hash = hash,
        Err(e) => {
            println!("{}: FAILED ({})", file_string, e);
            return false;
        }
    };
    // This is a constant-time comparison.
    if expected_hash == found_hash {
        if !args.quiet() {
            println!("{}: OK", file_string);
        }
        true
    } else {
        println!("{}: FAILED", file_string);
        false
    }
}

fn check_one_checkfile(path: &Path, args: &Args, files_failed: &mut u64) -> anyhow::Result<()> {
    let mut file;
    let stdin;
    let mut stdin_lock;
    let mut bufreader: io::BufReader<&mut dyn Read>;
    if path == Path::new("-") {
        stdin = io::stdin();
        stdin_lock = stdin.lock();
        bufreader = io::BufReader::new(&mut stdin_lock);
    } else {
        file = File::open(path)?;
        bufreader = io::BufReader::new(&mut file);
    }
    loop {
        // turboblake: a batch of lines at a time, their files hashed at once
        let lines = fast::check_batch(&mut bufreader, args)?;
        if lines.is_empty() {
            return Ok(());
        }
        for line in &lines {
            // check_one_line() prints errors and turns them into a success=false
            // return, so it doesn't return a Result.
            let success = check_one_line(line, args);
            if !success {
                // We use `files_failed > 0` to indicate a mismatch, so it's important for correctness
                // that it's impossible for this counter to overflow.
                *files_failed = files_failed.saturating_add(1);
            }
        }
    }
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse()?;
    // turboblake: --num-threads caps our worker pool and the Bend engine.
    // SAFETY: no other thread runs yet.
    if let Some(n) = args.num_threads() {
        unsafe { std::env::set_var("TURBOBLAKE_THREADS", n.to_string()) };
    }
    // turboblake: rayon's threads start only if a path needs them
    fast::pool(args.num_threads(), || {
        let mut files_failed = 0u64;
        // Note that file_args automatically includes `-` if nothing is given.
        // turboblake: each input with its hash if the engine took it, and
        // with --recursive the files in the directories given (fast.rs)
        for (path, hash) in fast::Inputs::new(&args) {
            let path = path.as_path();
            if args.check() {
                check_one_checkfile(path, &args, &mut files_failed)?;
            } else {
                // Errors encountered in hashing are tolerated and printed to
                // stderr. This allows e.g. `b3sum *` to print errors for
                // non-files and keep going. However, if we encounter any
                // errors we'll still return non-zero at the end.
                let result = match hash {
                    Some(hash) => fast::print(path, hash, &args),
                    None => hash_one_input(path, &args),
                };
                if let Err(e) = result {
                    files_failed = files_failed.saturating_add(1);
                    eprintln!("{}: {}: {}", NAME, path.to_string_lossy(), e);
                }
            }
        }
        if args.check() && files_failed > 0 {
            eprintln!(
                "{}: WARNING: {} computed checksum{} did NOT match",
                NAME,
                files_failed,
                if files_failed == 1 { "" } else { "s" },
            );
        }
        std::process::exit(if files_failed > 0 { 1 } else { 0 });
    })?
}

#[cfg(test)]
mod test {
    use clap::CommandFactory;

    #[test]
    fn test_args() {
        crate::Inner::command().debug_assert();
    }
}
