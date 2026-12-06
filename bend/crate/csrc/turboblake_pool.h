// Zero-copy, low-latency atomic work-claiming thread pool for turboblake.
//
// Shared by libturboblake (C, Python, Node/Bun, Go), the GPU backend's CPU
// split, and the turboblake Rust crate / CLI:
//   - tb_pool_subtree:          parallel subtree hashing -> 2 child CVs
//   - tb_pool_spans:            parallel multi-span hashing (for GPU split)
//   - tb_pool_xof:              parallel XOF output generation
//   - tb_pool_hash_fd_subtree:  L2-hot parallel pread file hashing -> 2 child CVs
//
// Zero memory copies, zero address-window restrictions, full 64-bit chunk
// counters, full keyed / derive-key support, adaptive short spin (~4 us) for
// sub-2 us warm wakeup without macOS QoS demotion, caller-participates so cold
// calls never stall, and dynamic atomic claiming to balance Apple Silicon
// Super/Performance cores and resist system load.
//
// Include once per translation unit that defines:
//   TB_HASH_MANY(inputs, num, blocks, key, ctr, inc, flags, fs, fe, out)
//   TB_COMPRESS_IN_PLACE(cv, block, blen, ctr, flags)
//   TB_XOF_MANY_SERIAL(cv, block, blen, ctr, flags, out, outblocks)
#ifndef TURBOBLAKE_POOL_H
#define TURBOBLAKE_POOL_H

#if !defined(_WIN32)

#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define TB_CHUNK_LEN 1024u
#define TB_BLOCK_LEN 64u
#define TB_OUT_LEN 32u
#define TB_CHUNK_START (1u << 0)
#define TB_CHUNK_END (1u << 1)
#define TB_PARENT (1u << 2)

#define TB_MAX_WORKERS 64
#define TB_DEFAULT_MIN (128u << 10)  // 128 KiB: below this, 8-way NEON on 1 core wins
#define TB_XOF_MIN_BLOCKS 512u       // 32 KiB: below this, 8-way NEON XOF on 1 core wins
#define TB_XOF_BATCH 256u            // 16 KiB per atomic claim
#define TB_FILE_TASK_CHUNKS 512u     // 512 KiB per pread task (L2-hot, low syscall overhead)

#if defined(__aarch64__) || defined(__arm__)
#define TB_YIELD() __asm__ volatile("yield")
#elif defined(__x86_64__) || defined(__i386__)
#define TB_YIELD() __asm__ volatile("pause")
#else
#define TB_YIELD() ((void)0)
#endif

static inline uint64_t tb_left_len(uint64_t len) {
  uint64_t full = (len - 1) / TB_CHUNK_LEN;
  uint64_t p = 1;
  while (p * 2 <= full) {
    p *= 2;
  }
  return p * TB_CHUNK_LEN;
}

static inline void tb_parent_cv(const uint32_t key[8], uint8_t flags,
                                const uint8_t l[32], const uint8_t r[32],
                                uint8_t out[32]) {
  uint8_t blk[TB_BLOCK_LEN];
  uint32_t cv[8];
  memcpy(blk, l, 32);
  memcpy(blk + 32, r, 32);
  memcpy(cv, key, 32);
  TB_COMPRESS_IN_PLACE(cv, blk, TB_BLOCK_LEN, 0, (uint8_t)(flags | TB_PARENT));
  memcpy(out, cv, 32);
}

static inline void tb_compress_chunk_cv(const uint8_t *chunk, size_t len,
                                        const uint32_t key[8], uint64_t ctr,
                                        uint8_t flags, uint8_t out[32]) {
  uint32_t cv[8];
  memcpy(cv, key, 32);
  uint8_t bf = (uint8_t)(flags | TB_CHUNK_START);
  while (len > TB_BLOCK_LEN) {
    TB_COMPRESS_IN_PLACE(cv, chunk, TB_BLOCK_LEN, ctr, bf);
    chunk += TB_BLOCK_LEN;
    len -= TB_BLOCK_LEN;
    bf = flags;
  }
  uint8_t last[TB_BLOCK_LEN];
  memset(last, 0, sizeof last);
  if (len > 0) {
    memcpy(last, chunk, len);
  }
  TB_COMPRESS_IN_PLACE(cv, last, (uint8_t)len, ctr, (uint8_t)(bf | TB_CHUNK_END));
  memcpy(out, cv, 32);
}

// Hash a full power-of-two subtree of 2^k chunks (k >= 4, i.e. >= 16 chunks)
// into a single 32-byte CV using SIMD batches of 16 chunks and SIMD parents.
static void tb_hash_full_pow2_16(const uint8_t *input, size_t nchunks,
                                 const uint32_t key[8], uint64_t ctr,
                                 uint8_t flags, uint8_t out_cv[32]) {
  uint8_t stack[20][32];
  uint8_t tmp[16 * 32];
  const uint8_t *in16[16];
  const uint8_t *p8[8] = {tmp + 0,   tmp + 64,  tmp + 128, tmp + 192,
                          tmp + 256, tmp + 320, tmp + 384, tmp + 448};
  const uint8_t *p4[4] = {tmp + 0, tmp + 64, tmp + 128, tmp + 192};
  size_t sp = 0;

  for (size_t done = 0; done < nchunks; done += 16) {
    const uint8_t *base = input + done * TB_CHUNK_LEN;
    for (size_t j = 0; j < 16; j++) {
      in16[j] = base + j * TB_CHUNK_LEN;
    }
    TB_HASH_MANY(in16, 16, TB_CHUNK_LEN / TB_BLOCK_LEN, key, ctr + done, true,
                 flags, TB_CHUNK_START, TB_CHUNK_END, tmp);
    TB_HASH_MANY(p8, 8, 1, key, 0, false, (uint8_t)(flags | TB_PARENT), 0, 0, tmp);
    TB_HASH_MANY(p4, 4, 1, key, 0, false, (uint8_t)(flags | TB_PARENT), 0, 0, tmp);
    uint8_t q0[32], q1[32], cv[32];
    tb_parent_cv(key, flags, tmp + 0, tmp + 32, q0);
    tb_parent_cv(key, flags, tmp + 64, tmp + 96, q1);
    tb_parent_cv(key, flags, q0, q1, cv);

    size_t units = (done >> 4) + 1;
    while ((units & 1) == 0 && sp > 0) {
      tb_parent_cv(key, flags, stack[--sp], cv, cv);
      units >>= 1;
    }
    memcpy(stack[sp++], cv, 32);
  }
  memcpy(out_cv, stack[0], 32);
}

// Hash any aligned subtree of len bytes (len >= 1) starting at chunk counter
// `ctr` into a single 32-byte CV.
static void tb_hash_subtree_serial(const uint8_t *input, size_t len,
                                   const uint32_t key[8], uint64_t ctr,
                                   uint8_t flags, uint8_t out_cv[32]) {
  if (len <= TB_CHUNK_LEN) {
    tb_compress_chunk_cv(input, len, key, ctr, flags, out_cv);
    return;
  }
  // Fast path: full power-of-two subtree >= 16 chunks
  if ((len & (TB_CHUNK_LEN - 1)) == 0) {
    size_t nc = len / TB_CHUNK_LEN;
    if (nc >= 16 && (nc & (nc - 1)) == 0) {
      tb_hash_full_pow2_16(input, nc, key, ctr, flags, out_cv);
      return;
    }
  }
  // General path: iterative CV stack (matches BLAKE3's left-full tree exactly)
  uint8_t stack[54][32];
  size_t sp = 0;
  uint64_t rel_chunks = 0;
  size_t off = 0;

  while (len - off >= 16 * TB_CHUNK_LEN && (rel_chunks & 15) == 0) {
    uint8_t cv[32];
    tb_hash_full_pow2_16(input + off, 16, key, ctr + rel_chunks, flags, cv);
    off += 16 * TB_CHUNK_LEN;
    rel_chunks += 16;
    size_t post = (size_t)__builtin_popcountll(rel_chunks);
    while (sp + 1 > post) {
      tb_parent_cv(key, flags, stack[--sp], cv, cv);
    }
    memcpy(stack[sp++], cv, 32);
  }

  while (len - off > TB_CHUNK_LEN) {
    size_t full_rem = (len - off) / TB_CHUNK_LEN;
    size_t batch = full_rem >= 8 ? 8 : full_rem >= 4 ? 4 : full_rem;
    if (batch > 1) {
      const uint8_t *in8[8];
      uint8_t cvs[8 * 32];
      for (size_t j = 0; j < batch; j++) {
        in8[j] = input + off + j * TB_CHUNK_LEN;
      }
      TB_HASH_MANY(in8, batch, TB_CHUNK_LEN / TB_BLOCK_LEN, key,
                   ctr + rel_chunks, true, flags, TB_CHUNK_START, TB_CHUNK_END,
                   cvs);
      for (size_t j = 0; j < batch; j++) {
        uint8_t cv[32];
        memcpy(cv, cvs + j * 32, 32);
        rel_chunks += 1;
        size_t post = (size_t)__builtin_popcountll(rel_chunks);
        while (sp + 1 > post) {
          tb_parent_cv(key, flags, stack[--sp], cv, cv);
        }
        memcpy(stack[sp++], cv, 32);
      }
      off += batch * TB_CHUNK_LEN;
    } else {
      uint8_t cv[32];
      tb_compress_chunk_cv(input + off, TB_CHUNK_LEN, key, ctr + rel_chunks,
                           flags, cv);
      off += TB_CHUNK_LEN;
      rel_chunks += 1;
      size_t post = (size_t)__builtin_popcountll(rel_chunks);
      while (sp + 1 > post) {
        tb_parent_cv(key, flags, stack[--sp], cv, cv);
      }
      memcpy(stack[sp++], cv, 32);
    }
  }

  uint8_t cv[32];
  if (off < len) {
    tb_compress_chunk_cv(input + off, len - off, key, ctr + rel_chunks, flags,
                         cv);
  } else {
    memcpy(cv, stack[--sp], 32);
  }
  while (sp > 0) {
    tb_parent_cv(key, flags, stack[--sp], cv, cv);
  }
  memcpy(out_cv, cv, 32);
}

static void tb_merge_cvs(const uint32_t key[8], uint8_t flags,
                         uint8_t (*cvs)[32], size_t n) {
  if (n < 2) {
    return;
  }
  size_t p = 1;
  while (p * 2 <= n - 1) {
    p *= 2;
  }
  tb_merge_cvs(key, flags, cvs, p);
  tb_merge_cvs(key, flags, cvs + p, n - p);
  tb_parent_cv(key, flags, cvs[0], cvs[p], cvs[0]);
}

// ---- Worker Pool ----

enum {
  TB_KIND_SUBTREE = 0,
  TB_KIND_SPANS = 1,
  TB_KIND_XOF = 2,
  TB_KIND_FD = 3,
};

typedef struct {
  int kind;
  // SUBTREE / FD
  const uint8_t *input;
  uint64_t input_len;
  size_t task_chunks;
  size_t ntasks;
  const uint32_t *key;
  uint64_t ctr;
  uint8_t flags;
  uint8_t (*cvs)[32];
  // SPANS
  const uint8_t *const *sp_p;
  const uint64_t *sp_len;
  const uint64_t *sp_cb;
  // XOF
  const uint32_t *xof_cv;
  const uint8_t *xof_block;
  uint8_t xof_block_len;
  uint8_t xof_flags;
  uint64_t xof_ctr;
  uint8_t *xof_out;
  size_t xof_blocks;
  // FD
  int fd;
  _Atomic int fd_err;
  // Progress
  _Atomic size_t next;
  _Atomic uint32_t workers_done;
} TbPoolJob;

typedef struct {
  _Atomic uint64_t gen;
  _Atomic uint32_t sleeping;
  pthread_mutex_t mu;
  pthread_cond_t cv;
  uint8_t *fd_buf;
  size_t fd_cap;
  char pad[64];
} TbWorker;

static TbPoolJob tb_job;
static TbWorker tb_workers[TB_MAX_WORKERS];
static uint8_t *tb_caller_fd_buf;
static size_t tb_caller_fd_cap;
static pthread_mutex_t tb_job_mu = PTHREAD_MUTEX_INITIALIZER;
static int tb_state = 0;  // 0 = uninit, 1 = ready, -1 = disabled
static int tb_nworkers = 0;
static bool tb_atfork_set = false;

static void tb_after_fork(void) {
  tb_state = 0;
  tb_nworkers = 0;
  pthread_mutex_init(&tb_job_mu, NULL);
}

static size_t tb_env_min(void) {
  static _Atomic size_t cached = 0;
  size_t v = atomic_load_explicit(&cached, memory_order_relaxed);
  if (v != 0) {
    return v;
  }
  const char *off = getenv("TURBOBLAKE");
  if (off != NULL && strcmp(off, "0") == 0) {
    v = SIZE_MAX;
  } else {
    const char *m = getenv("TURBOBLAKE_MIN");
    if (m != NULL && atoll(m) >= 2 * (long long)TB_CHUNK_LEN) {
      v = (size_t)atoll(m);
    } else {
      v = TB_DEFAULT_MIN;
    }
  }
  atomic_store_explicit(&cached, v, memory_order_relaxed);
  return v;
}

static int tb_env_disabled(void) {
  const char *off = getenv("TURBOBLAKE");
  return off != NULL && strcmp(off, "0") == 0;
}

static void tb_run_tasks(int slot) {
  int kind = tb_job.kind;
  size_t n = tb_job.ntasks;

  if (kind == TB_KIND_SUBTREE) {
    size_t tc = tb_job.task_chunks;
    size_t tbytes = tc * TB_CHUNK_LEN;
    size_t ilen = (size_t)tb_job.input_len;
    const uint8_t *in = tb_job.input;
    const uint32_t *key = tb_job.key;
    uint64_t ctr = tb_job.ctr;
    uint8_t flags = tb_job.flags;
    uint8_t (*cvs)[32] = tb_job.cvs;
    for (;;) {
      size_t i = atomic_fetch_add_explicit(&tb_job.next, 1, memory_order_relaxed);
      if (i >= n) break;
      size_t at = i * tbytes;
      size_t len = ilen - at < tbytes ? ilen - at : tbytes;
      tb_hash_subtree_serial(in + at, len, key, ctr + i * tc, flags, cvs[i]);
    }
  } else if (kind == TB_KIND_SPANS) {
    const uint32_t *key = tb_job.key;
    uint8_t flags = tb_job.flags;
    uint8_t (*cvs)[32] = tb_job.cvs;
    for (;;) {
      size_t i = atomic_fetch_add_explicit(&tb_job.next, 1, memory_order_relaxed);
      if (i >= n) break;
      tb_hash_subtree_serial(tb_job.sp_p[i], (size_t)tb_job.sp_len[i], key,
                             tb_job.sp_cb[i], flags, cvs[i]);
    }
  } else if (kind == TB_KIND_XOF) {
    size_t total_blocks = tb_job.xof_blocks;
    for (;;) {
      size_t i = atomic_fetch_add_explicit(&tb_job.next, 1, memory_order_relaxed);
      if (i >= n) break;
      size_t blk_off = i * TB_XOF_BATCH;
      size_t cnt = total_blocks - blk_off < TB_XOF_BATCH
                       ? total_blocks - blk_off
                       : TB_XOF_BATCH;
      TB_XOF_MANY_SERIAL(tb_job.xof_cv, tb_job.xof_block, tb_job.xof_block_len,
                         tb_job.xof_ctr + blk_off, tb_job.xof_flags,
                         tb_job.xof_out + blk_off * TB_BLOCK_LEN, cnt);
    }
  } else if (kind == TB_KIND_FD) {
    size_t tc = tb_job.task_chunks;
    uint64_t tbytes = (uint64_t)tc * TB_CHUNK_LEN;
    uint64_t flen = tb_job.input_len;
    int fd = tb_job.fd;
    const uint32_t *key = tb_job.key;
    uint8_t flags = tb_job.flags;
    uint8_t (*cvs)[32] = tb_job.cvs;
    uint8_t **bufp = slot == 0 ? &tb_caller_fd_buf : &tb_workers[slot - 1].fd_buf;
    size_t *capp = slot == 0 ? &tb_caller_fd_cap : &tb_workers[slot - 1].fd_cap;
    if (*bufp == NULL || *capp < (size_t)tbytes) {
      uint8_t *nb = NULL;
      if (posix_memalign((void **)&nb, 4096, (size_t)tbytes) == 0) {
        free(*bufp);
        *bufp = nb;
        *capp = (size_t)tbytes;
      }
    }
    uint8_t *buf = *bufp;
    for (;;) {
      size_t i = atomic_fetch_add_explicit(&tb_job.next, 1, memory_order_relaxed);
      if (i >= n) break;
      if (buf == NULL || atomic_load_explicit(&tb_job.fd_err, memory_order_relaxed) != 0) {
        if (buf == NULL) {
          atomic_store_explicit(&tb_job.fd_err, ENOMEM, memory_order_relaxed);
        }
        continue;
      }
      uint64_t at = (uint64_t)i * tbytes;
      size_t want = (size_t)(flen - at < tbytes ? flen - at : tbytes);
      size_t got = 0;
      int err = 0;
      while (got < want) {
        ssize_t r = pread(fd, buf + got, want - got, (off_t)(at + got));
        if (r > 0) {
          got += (size_t)r;
        } else if (r < 0 && errno == EINTR) {
          continue;
        } else {
          err = r < 0 ? errno : EIO;
          break;
        }
      }
      if (err != 0) {
        atomic_store_explicit(&tb_job.fd_err, err, memory_order_relaxed);
      } else {
        tb_hash_subtree_serial(buf, want, key, i * tc, flags, cvs[i]);
      }
    }
  }
}

static void *tb_worker_main(void *arg) {
  uint32_t id = (uint32_t)(uintptr_t)arg;
  TbWorker *w = &tb_workers[id];
  uint64_t seen = 0;
  for (;;) {
    uint64_t cur = atomic_load_explicit(&w->gen, memory_order_acquire);
    if (cur == seen) {
      // Short spin (~3-5 us): sub-microsecond back-to-back wakeup without
      // burning CPU or triggering macOS QoS demotion under load.
      for (int s = 0; s < 400; s++) {
        TB_YIELD();
        cur = atomic_load_explicit(&w->gen, memory_order_acquire);
        if (cur != seen) break;
      }
    }
    if (cur == seen) {
      pthread_mutex_lock(&w->mu);
      atomic_store_explicit(&w->sleeping, 1, memory_order_seq_cst);
      while ((cur = atomic_load_explicit(&w->gen, memory_order_seq_cst)) == seen) {
        pthread_cond_wait(&w->cv, &w->mu);
      }
      atomic_store_explicit(&w->sleeping, 0, memory_order_relaxed);
      pthread_mutex_unlock(&w->mu);
    }
    seen = cur;
    tb_run_tasks((int)id + 1);
    atomic_fetch_add_explicit(&tb_job.workers_done, 1, memory_order_release);
  }
  return NULL;
}

static int tb_pool_ensure(void) {
  if (tb_state != 0) {
    return tb_state == 1;
  }
  if (tb_env_disabled()) {
    tb_state = -1;
    return 0;
  }
  long n = sysconf(_SC_NPROCESSORS_ONLN);
  const char *env_t = getenv("TURBOBLAKE_THREADS");
  if (env_t != NULL && atoi(env_t) > 0) {
    n = atoi(env_t);
  }
  if (n <= 1) {
    tb_nworkers = 0;
    tb_state = 1;
    return 1;
  }
  if (!tb_atfork_set) {
    pthread_atfork(NULL, NULL, tb_after_fork);
    tb_atfork_set = true;
  }
  int want = (int)n - 1;
  if (want > TB_MAX_WORKERS) {
    want = TB_MAX_WORKERS;
  }
  int spawned = 0;
  for (int i = 0; i < want; i++) {
    TbWorker *w = &tb_workers[spawned];
    atomic_store_explicit(&w->gen, 0, memory_order_relaxed);
    atomic_store_explicit(&w->sleeping, 0, memory_order_relaxed);
    pthread_mutex_init(&w->mu, NULL);
    pthread_cond_init(&w->cv, NULL);
    w->fd_buf = NULL;
    w->fd_cap = 0;
    pthread_t t;
    if (pthread_create(&t, NULL, tb_worker_main, (void *)(uintptr_t)spawned) == 0) {
      pthread_detach(t);
      spawned++;
    }
  }
  tb_nworkers = spawned;
  tb_state = 1;
  return 1;
}

static void tb_pool_dispatch(size_t ntasks) {
  atomic_store_explicit(&tb_job.next, 0, memory_order_relaxed);
  atomic_store_explicit(&tb_job.workers_done, 0, memory_order_relaxed);
  uint32_t want = ntasks > 1 ? (uint32_t)(ntasks - 1) : 0;
  if ((int)want > tb_nworkers) {
    want = (uint32_t)tb_nworkers;
  }
  for (uint32_t i = 0; i < want; i++) {
    TbWorker *w = &tb_workers[i];
    atomic_fetch_add_explicit(&w->gen, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&w->sleeping, memory_order_seq_cst)) {
      pthread_mutex_lock(&w->mu);
      pthread_cond_signal(&w->cv);
      pthread_mutex_unlock(&w->mu);
    }
  }
  tb_run_tasks(0);
  // Wait for every woken worker to finish tb_run_tasks before returning so
  // no worker can ever read a subsequent job's state or a freed cvs buffer.
  while (atomic_load_explicit(&tb_job.workers_done, memory_order_acquire) < want) {
    TB_YIELD();
  }
}

static int tb_pool_running(void) {
  return tb_state == 1;
}

// Hashes a subtree (input_len > 1024) into its two child CVs (64 bytes).
// Returns 1 if handled by the pool, 0 if caller should use single-threaded SIMD.
static int tb_pool_subtree(const uint8_t *input, size_t input_len,
                           const uint32_t key[8], uint64_t chunk_counter,
                           uint8_t flags, uint8_t out[2 * TB_OUT_LEN]) {
  size_t min_len = tb_env_min();
  if (input_len <= TB_CHUNK_LEN || input_len < min_len) {
    return 0;
  }
  uint64_t left = tb_left_len(input_len);
  uint64_t left_chunks = left / TB_CHUNK_LEN;
  // Pick power-of-two task granularity dividing left_chunks, L1/L2 cache friendly:
  size_t target_tc = input_len <= (2u << 20)   ? 16
                     : input_len <= (32u << 20) ? 64
                                                : 128;
  size_t tc = target_tc;
  while ((uint64_t)tc > left_chunks) {
    tc >>= 1;
  }
  if (tc == 0 || (chunk_counter % tc) != 0) {
    return 0;
  }
  // Ensure at least 2 tasks if we're actually parallelizing
  size_t nl = (size_t)(left_chunks / tc);
  size_t nr = (size_t)(((input_len - left) + tc * TB_CHUNK_LEN - 1) / (tc * TB_CHUNK_LEN));
  size_t n = nl + nr;
  if (n < 2) {
    return 0;
  }

  pthread_mutex_lock(&tb_job_mu);
  if (!tb_pool_ensure() || tb_nworkers == 0) {
    pthread_mutex_unlock(&tb_job_mu);
    return 0;
  }
  uint8_t stack_cvs[512][32];
  uint8_t (*cvs)[32] = n <= 512 ? stack_cvs : (uint8_t (*)[32])malloc(n * 32);
  if (cvs == NULL) {
    pthread_mutex_unlock(&tb_job_mu);
    return 0;
  }
  tb_job.kind = TB_KIND_SUBTREE;
  tb_job.input = input;
  tb_job.input_len = input_len;
  tb_job.task_chunks = tc;
  tb_job.ntasks = n;
  tb_job.key = key;
  tb_job.ctr = chunk_counter;
  tb_job.flags = flags;
  tb_job.cvs = cvs;
  tb_pool_dispatch(n);
  pthread_mutex_unlock(&tb_job_mu);

  tb_merge_cvs(key, flags, cvs, nl);
  tb_merge_cvs(key, flags, cvs + nl, nr);
  memcpy(out, cvs[0], 32);
  memcpy(out + 32, cvs[nl], 32);
  if (cvs != stack_cvs) {
    free(cvs);
  }
  return 1;
}

// Hashes n independent aligned spans into out[0..n-1] (used by GPU CPU-split).
// Splits big spans further if needed so every core stays busy!
static int tb_pool_spans(uint32_t n, const uint8_t *const *p,
                         const uint64_t *len, const uint64_t *cb,
                         const uint32_t key[8], uint32_t kf,
                         uint8_t (*out)[32]) {
  if (n == 0) {
    return 1;
  }
  pthread_mutex_lock(&tb_job_mu);
  if (!tb_pool_ensure()) {
    pthread_mutex_unlock(&tb_job_mu);
    return 0;
  }
  if (tb_nworkers == 0) {
    pthread_mutex_unlock(&tb_job_mu);
    for (uint32_t i = 0; i < n; i++) {
      tb_hash_subtree_serial(p[i], (size_t)len[i], key, cb[i], (uint8_t)kf, out[i]);
    }
    return 1;
  }
  // If we have few huge spans (e.g. 1-10 slices of 16 MiB from a GPU split),
  // hash each span through tb_pool_subtree's fine-grained tasks? No, even
  // simpler: if n >= 2 * nworkers, 1 task per span is plenty; otherwise if
  // total bytes >= 256 KiB, subdivide spans into fine-grained tasks!
  if (n >= (uint32_t)tb_nworkers) {
    tb_job.kind = TB_KIND_SPANS;
    tb_job.ntasks = n;
    tb_job.sp_p = p;
    tb_job.sp_len = len;
    tb_job.sp_cb = cb;
    tb_job.key = key;
    tb_job.flags = (uint8_t)kf;
    tb_job.cvs = out;
    tb_pool_dispatch(n);
    pthread_mutex_unlock(&tb_job_mu);
    return 1;
  }
  pthread_mutex_unlock(&tb_job_mu);
  // Fewer spans than workers (e.g. 8-12 slices of 16 MiB in a 1 GiB GPU split):
  // parallelize EACH span across all cores via tb_pool_subtree!
  for (uint32_t i = 0; i < n; i++) {
    uint8_t pair[64];
    if (len[i] > TB_CHUNK_LEN &&
        tb_pool_subtree(p[i], (size_t)len[i], key, cb[i], (uint8_t)kf, pair)) {
      tb_parent_cv(key, (uint8_t)kf, pair, pair + 32, out[i]);
    } else {
      tb_hash_subtree_serial(p[i], (size_t)len[i], key, cb[i], (uint8_t)kf, out[i]);
    }
  }
  return 1;
}

// Parallel XOF output generation (falls back to serial SIMD below 32 KiB).
static void tb_pool_xof(const uint32_t cv[8], const uint8_t block[TB_BLOCK_LEN],
                        uint8_t block_len, uint64_t counter, uint8_t flags,
                        uint8_t *out, size_t outblocks) {
  if (outblocks == 0) {
    return;
  }
  if (outblocks < TB_XOF_MIN_BLOCKS || tb_env_disabled()) {
    TB_XOF_MANY_SERIAL(cv, block, block_len, counter, flags, out, outblocks);
    return;
  }
  size_t n = (outblocks + TB_XOF_BATCH - 1) / TB_XOF_BATCH;
  pthread_mutex_lock(&tb_job_mu);
  if (!tb_pool_ensure() || tb_nworkers == 0) {
    pthread_mutex_unlock(&tb_job_mu);
    TB_XOF_MANY_SERIAL(cv, block, block_len, counter, flags, out, outblocks);
    return;
  }
  tb_job.kind = TB_KIND_XOF;
  tb_job.ntasks = n;
  tb_job.xof_cv = cv;
  tb_job.xof_block = block;
  tb_job.xof_block_len = block_len;
  tb_job.xof_flags = flags;
  tb_job.xof_ctr = counter;
  tb_job.xof_out = out;
  tb_job.xof_blocks = outblocks;
  tb_pool_dispatch(n);
  pthread_mutex_unlock(&tb_job_mu);
}

// L2-hot parallel pread hashing of a regular file (file_len > 1024) into its
// two root child CVs (64 bytes): zero mmap, zero page faults, zero munmap.
// Returns 0 on success, -1 if pool disabled/not worthwhile, or positive errno.
static int tb_pool_hash_fd_subtree(int fd, uint64_t file_len,
                                   const uint32_t key[8], uint8_t flags,
                                   uint8_t out[2 * TB_OUT_LEN]) {
  if (file_len <= TB_CHUNK_LEN || tb_env_disabled()) {
    return -1;
  }
  uint64_t left = tb_left_len(file_len);
  uint64_t left_chunks = left / TB_CHUNK_LEN;
  size_t tc = file_len <= (32ull << 20) ? 128 : TB_FILE_TASK_CHUNKS;
  while ((uint64_t)tc > left_chunks) {
    tc >>= 1;
  }
  if (tc < 16) {
    return -1;
  }
  size_t nl = (size_t)(left_chunks / tc);
  size_t nr = (size_t)(((file_len - left) + tc * TB_CHUNK_LEN - 1) / (tc * TB_CHUNK_LEN));
  size_t n = nl + nr;
  if (n < 2) {
    return -1;
  }

  pthread_mutex_lock(&tb_job_mu);
  if (!tb_pool_ensure() || tb_nworkers == 0) {
    pthread_mutex_unlock(&tb_job_mu);
    return -1;
  }
  uint8_t stack_cvs[512][32];
  uint8_t (*cvs)[32] = n <= 512 ? stack_cvs : (uint8_t (*)[32])malloc(n * 32);
  if (cvs == NULL) {
    pthread_mutex_unlock(&tb_job_mu);
    return ENOMEM;
  }
  tb_job.kind = TB_KIND_FD;
  tb_job.fd = fd;
  tb_job.input_len = file_len;
  tb_job.task_chunks = tc;
  tb_job.ntasks = n;
  tb_job.key = key;
  tb_job.flags = flags;
  tb_job.cvs = cvs;
  atomic_store_explicit(&tb_job.fd_err, 0, memory_order_relaxed);
  tb_pool_dispatch(n);
  int err = atomic_load_explicit(&tb_job.fd_err, memory_order_acquire);
  pthread_mutex_unlock(&tb_job_mu);

  if (err == 0) {
    tb_merge_cvs(key, flags, cvs, nl);
    tb_merge_cvs(key, flags, cvs + nl, nr);
    memcpy(out, cvs[0], 32);
    memcpy(out + 32, cvs[nl], 32);
  }
  if (cvs != stack_cvs) {
    free(cvs);
  }
  return err;
}

#endif  // !_WIN32
#endif  // TURBOBLAKE_POOL_H
