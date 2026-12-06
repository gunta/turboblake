// libturboblake's one hook into the official C library
// ======================================================
//
// blake3.c (patched by build.sh) asks turboblake_subtree first whenever an
// update reaches a complete power-of-two subtree of 2+ chunks: the work its
// SIMD loop would do on one thread. If the subtree is big enough to beat
// the trip to the engine, it is cut into spans of at most 1 GiB (whole
// subtrees), the Bend engine (engine.bend) hashes every span at once on
// every core, and the span CVs merge here, as parent nodes, into the two
// CVs the C library expects. Anything else (small subtrees, a forked child,
// an engine that failed to start) answers 0 and C hashes it as upstream does.
//
// The GPU backend (turboblake_gpu.c, built with -DTURBOBLAKE_GPU) asks
// first, for memory the GPU was given, and hashes GPU memory itself
// (turboblake_hasher_update_metal/_cuda below).
//
// Environment:
//   TURBOBLAKE=0          never use the engine
//   TURBOBLAKE_MIN=n      smallest subtree in bytes for the engine (default:
//                          calibrated at the first big update)
//   TURBOBLAKE_THREADS=n  the engine's threads (default: every core)
//   TURBOBLAKE_GPU*       the GPU's (turboblake_gpu.c)

#define _GNU_SOURCE  // clock_gettime under -std=c11
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "blake3_impl.h"
#include "turboblake.h"
#ifdef TURBOBLAKE_GPU
#include "turboblake_gpu.h"
#endif

void blake3_xof_many_serial(const uint32_t cv[8],
                            const uint8_t block[BLAKE3_BLOCK_LEN],
                            uint8_t block_len, uint64_t counter, uint8_t flags,
                            uint8_t *out, size_t outblocks);

#define TB_HASH_MANY blake3_hash_many
#define TB_COMPRESS_IN_PLACE blake3_compress_in_place
#define TB_XOF_MANY_SERIAL blake3_xof_many_serial
#include "turboblake_pool.h"

int turboblake_subtree(const uint8_t* input, size_t input_len, const uint32_t key[8],
                        uint64_t chunk_counter, uint8_t flags, uint8_t out[2 * BLAKE3_OUT_LEN]) {
#ifdef TURBOBLAKE_GPU
  if (tbg_subtree(input, input_len, key, chunk_counter, flags, out)) {
    return 1;
  }
#endif
#if !defined(_WIN32)
  return tb_pool_subtree(input, input_len, key, chunk_counter, flags, out);
#else
  (void)input; (void)input_len; (void)key; (void)chunk_counter; (void)flags; (void)out;
  return 0;
#endif
}

int turboblake_spans(uint32_t n, const unsigned char* const* p, const uint64_t* len,
                     const uint64_t* cb, const uint32_t key[8], uint32_t kf,
                     unsigned char (*out)[32]) {
#if !defined(_WIN32)
  return tb_pool_spans(n, p, len, cb, key, kf, out);
#else
  (void)n; (void)p; (void)len; (void)cb; (void)key; (void)kf; (void)out;
  return 0;
#endif
}

void turboblake_xof_many(const uint32_t cv[8], const uint8_t block[BLAKE3_BLOCK_LEN],
                         uint8_t block_len, uint64_t counter, uint8_t flags,
                         uint8_t* out, size_t outblocks) {
#if !defined(_WIN32)
  tb_pool_xof(cv, block, block_len, counter, flags, out, outblocks);
#else
  blake3_xof_many_serial(cv, block, block_len, counter, flags, out, outblocks);
#endif
}

void turboblake_sum(const void* input, size_t input_len, uint8_t* out, size_t out_len) {
  blake3_hasher h;
  blake3_hasher_init(&h);
  if (input_len > 0) {
    blake3_hasher_update(&h, input, input_len);
  }
  if (out_len > 0) {
    blake3_hasher_finalize(&h, out, out_len);
  }
}

int turboblake_running(void) {
#if !defined(_WIN32)
  return tb_pool_running();
#else
  return 0;
#endif
}

// The GPU
// -------

#ifdef TURBOBLAKE_GPU
// blake3.c's hasher steps (hasher_merge_cv_stack, hasher_push_cv), for
// bytes the CPU cannot read: blake3_hasher's fields are public, and this
// is the same blake3.c.
static void hasher_merge(blake3_hasher* self, uint64_t total_len) {
  size_t post = (size_t)popcnt(total_len);
  while (self->cv_stack_len > post) {
    uint8_t* parent = &self->cv_stack[(self->cv_stack_len - 2) * BLAKE3_OUT_LEN];
    uint32_t cv[8];
    memcpy(cv, self->key, 32);
    blake3_compress_in_place(cv, parent, BLAKE3_BLOCK_LEN, 0, self->chunk.flags | PARENT);
    store_cv_words(parent, cv);
    self->cv_stack_len -= 1;
  }
}

static void hasher_push(blake3_hasher* self, const uint8_t cv[BLAKE3_OUT_LEN], uint64_t counter) {
  hasher_merge(self, counter);
  memcpy(&self->cv_stack[self->cv_stack_len * BLAKE3_OUT_LEN], cv, BLAKE3_OUT_LEN);
  self->cv_stack_len += 1;
}

// A full chunk state, with more input to come: its CV goes on the stack,
// as blake3_hasher_update does when the next bytes arrive.
static void hasher_flush(blake3_hasher* self) {
  blake3_chunk_state* c = &self->chunk;
  if ((size_t)c->blocks_compressed * BLAKE3_BLOCK_LEN + c->buf_len < BLAKE3_CHUNK_LEN) {
    return;
  }
  uint32_t cv[8];
  uint8_t out[BLAKE3_OUT_LEN];
  memcpy(cv, c->cv, 32);
  blake3_compress_in_place(cv, c->buf, c->buf_len, c->chunk_counter,
                           c->flags | (c->blocks_compressed == 0 ? CHUNK_START : 0) | CHUNK_END);
  store_cv_words(out, cv);
  hasher_push(self, out, c->chunk_counter);
  memcpy(c->cv, self->key, 32);
  c->chunk_counter += 1;
  memset(c->buf, 0, BLAKE3_BLOCK_LEN);
  c->buf_len = 0;
  c->blocks_compressed = 0;
}

// Bytes of GPU memory through the CPU: copied, then a plain update.
static int host_update(blake3_hasher* self, int kind, void* obj, uint64_t off, uint64_t len,
                       void* stream) {
  uint8_t* buf = malloc(len);
  int ok = buf != NULL && tbg_read(kind, obj, off, len, stream, buf);
  if (ok) {
    blake3_hasher_update(self, buf, len);
  }
  free(buf);
  return ok;
}

// blake3_hasher_update's loop over GPU memory: the bytes that finish a
// chunk, and subtrees below tbg_dev_min(), go through the CPU; the rest are
// subtrees the GPU hashes into the two CVs blake3.c would push.
static int dev_update(blake3_hasher* self, int kind, void* obj, uint64_t off, uint64_t len,
                      void* stream) {
  size_t have = (size_t)self->chunk.blocks_compressed * BLAKE3_BLOCK_LEN + self->chunk.buf_len;
  if (have > 0) {
    uint64_t take = BLAKE3_CHUNK_LEN - have < len ? BLAKE3_CHUNK_LEN - have : len;
    if (!host_update(self, kind, obj, off, take, stream)) {
      return 0;
    }
    off += take;
    len -= take;
  }
  uint64_t small = tbg_dev_min();
  while (len > BLAKE3_CHUNK_LEN) {
    hasher_flush(self);
    uint64_t sub = round_down_to_power_of_2(len);
    uint64_t so_far = self->chunk.chunk_counter * BLAKE3_CHUNK_LEN;
    while (((sub - 1) & so_far) != 0) {
      sub /= 2;
    }
    if (sub < small || sub <= BLAKE3_CHUNK_LEN) {
      // whole chunks: the update keeps the last one in the chunk state
      if (!host_update(self, kind, obj, off, sub, stream)) {
        return 0;
      }
    } else {
      uint8_t pair[2 * BLAKE3_OUT_LEN];
      if (!tbg_dev_subtree(kind, obj, off, sub, stream, self->key, self->chunk.chunk_counter,
                           self->chunk.flags, pair)) {
        return 0;
      }
      uint64_t chunks = sub / BLAKE3_CHUNK_LEN;
      hasher_push(self, pair, self->chunk.chunk_counter);
      hasher_push(self, pair + BLAKE3_OUT_LEN, self->chunk.chunk_counter + chunks / 2);
      self->chunk.chunk_counter += chunks;
    }
    off += sub;
    len -= sub;
  }
  if (len > 0) {
    hasher_flush(self);
    return host_update(self, kind, obj, off, len, stream);
  }
  return 1;
}

int turboblake_gpu(void) {
  return tbg_backend();
}

int turboblake_hasher_update_metal(blake3_hasher* self, void* buffer, size_t offset, size_t len) {
  if (len == 0) {
    return 1;
  }
  if (buffer == NULL || tbg_backend() != TURBOBLAKE_GPU_METAL) {
    return 0;
  }
  uint64_t have = 0;
  uint8_t* p = tbg_metal_contents(buffer, &have);
  if (p != NULL) {
    if (offset > have || len > have - offset) {
      return 0;
    }
    // shared: host memory the GPU reads, through the hook
    int reg = tbg_register_metal(buffer);
    blake3_hasher_update(self, p + offset, len);
    if (reg) {
      tbg_unregister(p);
    }
    return 1;
  }
  blake3_hasher saved = *self;
  if (!dev_update(self, TBG_METAL, buffer, offset, len, NULL)) {
    *self = saved;
    return 0;
  }
  return 1;
}

int turboblake_hasher_update_cuda(blake3_hasher* self, uint64_t device_ptr, size_t len,
                                  void* stream) {
  if (len == 0) {
    return 1;
  }
  if (device_ptr == 0 || tbg_backend() != TURBOBLAKE_GPU_CUDA) {
    return 0;
  }
  blake3_hasher saved = *self;
  if (!dev_update(self, TBG_CUDA, (void*)(uintptr_t)device_ptr, 0, len, stream)) {
    *self = saved;
    return 0;
  }
  return 1;
}

void* turboblake_alloc(size_t len) {
  return tbg_alloc(len);
}

void turboblake_free(void* p) {
  tbg_free(p);
}

int turboblake_register(void* p, size_t len) {
  return tbg_register(p, len);
}

void turboblake_unregister(void* p) {
  tbg_unregister(p);
}
#else
// A build without the GPU backend: the CPU hashes everything.
int turboblake_gpu(void) {
  return 0;
}

int turboblake_hasher_update_metal(blake3_hasher* self, void* buffer, size_t offset, size_t len) {
  (void)self, (void)buffer, (void)offset;
  return len == 0;
}

int turboblake_hasher_update_cuda(blake3_hasher* self, uint64_t device_ptr, size_t len,
                                  void* stream) {
  (void)self, (void)device_ptr, (void)stream;
  return len == 0;
}

void* turboblake_alloc(size_t len) {
  (void)len;
  return NULL;
}

void turboblake_free(void* p) {
  (void)p;
}

int turboblake_register(void* p, size_t len) {
  (void)p, (void)len;
  return 0;
}

void turboblake_unregister(void* p) {
  (void)p;
}
#endif
