# ADR 0023: 8-way NEON, zero-copy atomic pool, and L2-hot parallel pread

Date: 2026-12-07
Status: accepted (proposed for next release after 1.8.9)

## Context

Syncing upstream BLAKE3 to `1.8.9` and `lukechampine.com/blake3` to `v1.5.3`
exposed four gaps where turboblake either trailed a competitor or left
significant throughput on the table on Apple Silicon (M5 Pro, 18 cores):

1. **4-way NEON vs 8-way NEON.** Official BLAKE3's ARM64 NEON kernel hashes
   4 chunks at a time (`MAX_SIMD_DEGREE = 4`, ~2.57 GB/s per core), while
   `lukechampine.com/blake3 v1.5.3` added 8-way NEON assembly (~4 GB/s per core)
   and parallel XOF. Single-threaded inputs below the parallel threshold (16–64 KiB)
   and per-core throughput inside multi-threaded workers were leaving ~1.5× on
   the table, and XOF on ARM64 fell back to portable scalar (~1.25 GB/s).
2. **Engine dispatch latency and memory window.** Routing in-memory subtrees
   through the Bend2 runtime incurred ~0.15–0.4 ms of dispatch overhead (hurting
   Node/Bun/Go at 1 MiB) and required buffers to fall inside Bend's 8 TiB
   reservation — causing Go heap slices to fall outside the window and take a
   ~106 ms full-buffer copy on 1 GiB. Load-time `b3e_reserve()` constructor also
   added ~0.4–0.8 ms to every process launch.
3. **Single-file `mmap` page-fault and `mincore` overhead.** On macOS, `mmap`
   + page-faulting + `munmap` on a cached 1 GiB file takes ~60 ms in `b3sum`.
   Checking residency via `b3_resident` (`mmap(1 GiB)` + 256 `mincore` +
   `munmap(1 GiB)`) added another ~8–10 ms, and routing a single partially
   cached file to Bend's `B3Stream` triggered 1 GiB heap zero-fill faults.
4. **Per-binding micro-overheads.** Go paid two cgo calls (`init` + `update` +
   `finalize`) even for tiny inputs; Python allocated a `PyThread_allocate_lock`
   on every `blake3()` construction and parsed empty kwargs on `digest()`; Node
   paid generic Buffer/ArrayBufferView checks on `Uint8Array` inputs.

## Decision

### 1. Unrolled 8-way NEON hashing and XOF (`bend/lib/blake3_neon.c`)

- Implemented an unrolled interleaved 2×4-way NEON kernel (`blake3_hash8_neon`,
  `ROUND8_FULL`, `vzip` transpose, `vrev32` rot16, `vqtbl1q_u8` rot8, `vsri`
  rot12/7, `a + m` before `+ b`) reaching **4.03 GB/s per core** (1.57×
  official 4-way NEON's 2.57 GB/s).
- Added guard-page-safe padded 2–3 and 5–7 input NEON paths (unused lanes
  alias `inputs[0]`, passing upstream 1.8.9's guard-page overread tests).
- Implemented 8-way NEON XOF (`blake3_xof_many_neon`) reaching **4.10 GB/s
  per core** (3.27× portable scalar's 1.25 GB/s).
- Raised `MAX_SIMD_DEGREE` / `blake3_simd_degree()` / `Platform::NEON` from 4
  to 8 via `bend/lib/patch.py` and `bend/rust/patch_crate.py`.

### 2. Zero-copy, sub-10 µs atomic work-claiming pool (`bend/lib/turboblake_pool.h`)

- Shared by `libturboblake` (C, Python, Node/Bun, Go), the GPU backend's CPU
  split (`tb_pool_spans`), and the Rust crate / CLI (`bend/rust/turboblake_pool.c`).
- Handles in-memory subtrees (`tb_pool_subtree`, `TB_DEFAULT_MIN = 128 KiB`),
  GPU CPU-split spans (`tb_pool_spans`), parallel XOF (`tb_pool_xof`,
  `>= 32 KiB`), and single-file parallel `pread` (`tb_pool_hash_fd_subtree`).
- Zero memory copies, zero address-window limits, full 64-bit chunk counters,
  all modes (default, keyed, derive-key), `pthread_atfork`-safe, and respects
  `TURBOBLAKE=0`, `TURBOBLAKE_MIN`, and `TURBOBLAKE_THREADS`.
- Per-worker `TbWorker` generation slots with `memory_order_seq_cst` Dekker
  wakeup, ~4 µs spin before condvar sleep, waking only `min(ntasks - 1, nworkers)`
  workers, and strict `workers_done` barrier before returning.
- Disabled load-time `b3e_reserve()` constructor in `bend/lib/engine.c`
  (Bend2 engine remains available on demand for multi-file `b3e_files` batches).

### 3. Zero-`mmap` single-file CLI paths & fast `b3_resident`

- **Files `>= 2 MiB`** (`bend/rust/bend.rs:hash_file_xof` → `tb_pool_hash_fd_subtree`):
  18-thread parallel `pread` in L2-hot chunks (128 KiB for `<= 32 MiB`,
  512 KiB for `> 32 MiB`). Zero `mmap`, zero page faults, zero `munmap`,
  zero 1 GiB heap zero-fill; works across default, `--no-mmap`, `--keyed`,
  `--derive-key`, `--length`, `--seek`, and `--raw`.
- **Files `<= 2 MiB`** (`bend/rust/fast.rs:read_small_serial`):
  64 KiB stack-buffered `read()` loop hashed on one thread with 8-way NEON
  (zero `mmap`/`munmap`, zero heap allocation, zero cold thread-pool spawn).
- **XOF CLI output** (`bend/rust/fast.rs:write_hex_output`, `write_raw_output`):
  256 KiB buffered chunks backed by parallel 8-way NEON XOF and LUT hex
  encoding instead of upstream's 64-byte allocation loop.
- **`b3_resident`** (`bend/effs/load.c`): samples up to 64 individual pages
  (`mmap(pg)` + `mincore` + `munmap(pg)`) instead of mapping/unmapping the
  entire file (~0.05 ms vs ~10 ms on 1 GiB).

### 4. Binding fast paths

- **Go (`bend/go/blake3.go`)**: pure-Go single-block compression for `<= 64 B`
  and single cgo call `turboblake_sum` for `> 64 B`.
- **Python (`bend/python/blake3module.c`)**: lazy `PyThread_allocate_lock`
  (CPython `ENTER_HASHLIB` pattern) and fast no-args `digest()` path.
- **Node/Bun (`bend/node/src/addon.c`)**: `Uint8Array` fast path in `js_hash`.

## Results

Apple M5 Pro (18 cores: 6 Super + 12 Performance, 20-core Metal GPU), macOS
arm64, host under background load; interleaved medians, outputs verified
byte-identical against upstream in every case.

### CLI (`turboblake` vs official `b3sum` 1.8.9)

| workload | `turboblake` | `b3sum` 1.8.9 | speedup |
|---|---:|---:|---:|
| empty | 4.82 ms (lo 3.76) | 4.97 ms (lo 4.07) | **1.03×** |
| 64 KiB | 4.83 ms (lo 4.01) | 5.33 ms (lo 4.31) | **1.10×** |
| 1 MiB | 5.15 ms (lo 4.32) | 5.38 ms (lo 4.54) | **1.05×** |
| 16 MiB | 5.90 ms (lo 4.98) | 6.20 ms (lo 5.78) | **1.05×** |
| 64 MiB | 8.09 ms (lo 7.30) | 9.13 ms (lo 8.47) | **1.13×** |
| 256 MiB | 14.75 ms (lo 12.62) | 18.38 ms (lo 16.85) | **1.25×** |
| 1 GiB | 44.13 ms (lo 40.07) | 60.37 ms (lo 57.52) | **1.37×** |
| 1 GiB `--no-mmap` | 45.16 ms (lo 37.93) | 700.09 ms (lo 654.74) | **15.50×** |
| 1 GiB `--derive-key` | 45.07 ms (lo 37.20) | 64.97 ms (lo 54.27) | **1.44×** |
| XOF 16 MiB hex | 19.38 ms (lo 17.21) | 106.42 ms (lo 100.67) | **5.49×** |
| XOF 16 MiB raw | 9.04 ms (lo 8.81) | 23.66 ms (lo 22.39) | **2.62×** |
| 2,000 × 64 KiB | 35.19 ms (lo 29.85) | 361.02 ms (lo 322.74) | **10.26×** |
| 500 × 1 MiB | 42.64 ms (lo 35.83) | 198.39 ms (lo 176.43) | **4.65×** |
| 3,127 SDK headers | 42.01 ms (lo 37.33) | 152.41 ms (lo 135.33) | **3.63×** |

### Rust crate (`turboblake` vs official `blake3` 1.8.9, separate binaries, `rayon + neon`)

| call | `turboblake` | `blake3` 1.8.9 | speedup |
|---|---:|---:|---:|
| `hash` 1 KiB | 0.0009 ms | 0.0010 ms | **1.19×** |
| `hash` 64 KiB | 0.0209 ms (lo 0.0181) | 0.0310 ms (lo 0.0268) | **1.48×** |
| `hash` 1 MiB | 0.1295 ms (lo 0.0823) | 0.4995 ms (lo 0.4366) | **3.86×** |
| `hash` 16 MiB | 0.7833 ms (lo 0.5548) | 7.9281 ms (lo 7.007) | **10.12×** |
| `hash` 256 MiB | 10.45 ms (lo 7.89) | 128.11 ms (lo 119.1) | **12.26×** |
| `hash` 1 GiB | 56.78 ms (lo 39.33) | 517.39 ms (lo 491.2) | **9.11×** |
| `update_rayon` 64 KiB | 0.0505 ms | 0.0769 ms | **1.52×** |
| `update_rayon` 1 MiB | 0.1209 ms (lo 0.0685) | 0.2536 ms (lo 0.0756) | **2.10×** |
| `update_rayon` 16 MiB | 0.8349 ms (lo 0.5538) | 1.3197 ms (lo 0.8319) | **1.58×** |
| `update_rayon` 256 MiB | 10.38 ms (lo 7.07) | 14.35 ms (lo 10.94) | **1.38×** |
| `update_rayon` 1 GiB | 48.14 ms (lo 34.34) | 59.02 ms (lo 43.67) | **1.23×** |
| `keyed_rayon` 1 GiB | 50.05 ms (lo 30.72) | 61.02 ms (lo 36.61) | **1.22×** |
| `XOF fill` 4 KiB | 0.0015 ms | 0.0035 ms | **2.43×** |
| `XOF fill` 64 KiB | 0.0231 ms (lo 0.0122) | 0.0603 ms (lo 0.0557) | **2.61×** |
| `XOF fill` 1 MiB | 0.1125 ms (lo 0.0732) | 1.0694 ms (lo 0.8283) | **9.51×** |
| `XOF fill` 16 MiB | 0.6984 ms (lo 0.5596) | 17.19 ms (lo 15.26) | **24.62×** |
| `XOF fill` 64 MiB | 2.307 ms (lo 1.750) | 66.97 ms (lo 57.98) | **29.03×** |

### C, Go, Python, Node/Bun, and Metal GPU

- **C (`bend/lib/bench.py` vs official C 1T SIMD)**: 16 KiB **1.40×**, 64 KiB
  **1.33×**, 256 KiB **1.86×**, 1 MiB **5.07×** (0.087 ms), 16 MiB **7.43×**,
  1 GiB **12.37×** (39.8 ms).
- **Go (`bend/go/bench` vs `lukechampine.com/blake3 v1.5.3`)**: reversed every
  loss from `v1.5.3`'s arm64 8-way NEON — 1 KiB tie (0.001 ms), 64 KiB tie
  (0.027 ms), 1 MiB **1.29×**, 16 MiB **1.65×**, 256 MiB **1.11×**, 1 GiB
  **1.05×** (37.5 ms vs 39.5 ms; ~35× vs `zeebo/blake3`); XOF 4 KiB **1.06×**,
  1 MiB **1.19×**, 16 MiB **1.06×** (lo 1.25×), 64 MiB **1.26×**.
- **Python (`bend/python/bench.py` vs PyPI `blake3` 1.0.11 `max_threads=AUTO`)**:
  1 KiB **2.0×**, 64 KiB **7.41×** (1.45× vs 1T), 1 MiB **6.45×**, 16 MiB
  **3.72×**, 256 MiB **1.17×**, 1 GiB **1.37×** (56.3 ms); faster than
  `hashlib.sha256` at every size.
- **Node 26 / Bun 1.4 (`bend/node/bench.mjs` vs `@napi-rs/blake-hash`)**:
  Node: 1 KiB **1.50×**, 64 KiB **1.75×**, 1 MiB **3.17×**, 16 MiB **8.52×**,
  256 MiB **9.90×**, 1 GiB **15.82×** (34.0 ms). Bun: 1 KiB **1.33×**, 64 KiB
  **1.28×**, 1 MiB **3.68×**, 16 MiB **10.91×**, 256 MiB **18.43×**, 1 GiB
  **18.77×** (26.0 ms, 41.4 GB/s).
- **Metal GPU + CPU split (`bend/bench/duo.py --native`)**: 64 MiB GPU
  **0.71 ms** (best 0.59 ms, 114 GB/s), 256 MiB GPU **1.98 ms** (best 1.69 ms,
  159 GB/s), 1 GiB split **6.23 ms** (best **5.37 ms**, **200 GB/s**, 7.4× CPU
  and 1.09× GPU alone).

## Verification

- `bend/prove.sh`: `ALL PROOFS CHECK` (no `.bend` proofs modified).
- `bend/test/build/vectors`: 70/70 official vectors match.
- `bend/lib/test.py`: 5,270/5,270 checks pass (CPU, Metal GPU memory, shared
  Metal buffer, host `TURBOBLAKE_GPU=all`, CPU+GPU split).
- `bend/crate`: `cargo test --release` — 50 + 3 + 17 + 9 + 15 tests + all
  doctests pass with zero warnings (including upstream 1.8.9 guard-page tests).
- 21-file CLI + single-file default/`--no-mmap` byte-identical to `b3sum` 1.8.9;
  `bend/test/big.py`: 15/15 mapped and 15/15 streamed (256 MiB–8 GiB) match.
- `bend/go`: `go test -count=1 ./...` pass.
- `bend/python`: 29/29 `blake3-py` pytest suite pass.
- `bend/node`: 2,100 official vectors + 2,165 `@noble/hashes` checks + `hashFiles`
  pass.
