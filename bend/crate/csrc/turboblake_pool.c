// Thin wrapper exposing turboblake_pool.h to the turboblake Rust crate and
// its embedded GPU backend (turboblake_gpu.c).
#define _GNU_SOURCE
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#if defined(BLAKE3_USE_NEON) && BLAKE3_USE_NEON == 1
void blake3_hash_many_neon(const uint8_t *const *inputs, size_t num_inputs,
                           size_t blocks, const uint32_t key[8],
                           uint64_t counter, bool increment_counter,
                           uint8_t flags, uint8_t flags_start,
                           uint8_t flags_end, uint8_t *out);
void blake3_compress_in_place_portable(uint32_t cv[8],
                                       const uint8_t block[64],
                                       uint8_t block_len, uint64_t counter,
                                       uint8_t flags);
void blake3_xof_many_neon(const uint32_t cv[8], const uint8_t block[64],
                          uint8_t block_len, uint64_t counter, uint8_t flags,
                          uint8_t *out, size_t outblocks);

#define TB_HASH_MANY blake3_hash_many_neon
#define TB_COMPRESS_IN_PLACE blake3_compress_in_place_portable
#define TB_XOF_MANY_SERIAL blake3_xof_many_neon
#else
void tb_rust_hash_many(const uint8_t *const *inputs, size_t num_inputs,
                       size_t blocks, const uint32_t key[8], uint64_t counter,
                       bool increment_counter, uint8_t flags,
                       uint8_t flags_start, uint8_t flags_end, uint8_t *out);
void tb_rust_compress_in_place(uint32_t cv[8], const uint8_t block[64],
                               uint8_t block_len, uint64_t counter,
                               uint8_t flags);
void tb_rust_xof_many_serial(const uint32_t cv[8], const uint8_t block[64],
                             uint8_t block_len, uint64_t counter, uint8_t flags,
                             uint8_t *out, size_t outblocks);

#define TB_HASH_MANY tb_rust_hash_many
#define TB_COMPRESS_IN_PLACE tb_rust_compress_in_place
#define TB_XOF_MANY_SERIAL tb_rust_xof_many_serial
#endif

#include "turboblake_pool.h"

int tb_crate_subtree(const uint8_t *input, size_t input_len,
                     const uint32_t key[8], uint64_t chunk_counter,
                     uint8_t flags, uint8_t out[64]) {
#if !defined(_WIN32)
  return tb_pool_subtree(input, input_len, key, chunk_counter, flags, out);
#else
  (void)input; (void)input_len; (void)key; (void)chunk_counter; (void)flags; (void)out;
  return 0;
#endif
}

void tb_crate_xof_many(const uint32_t cv[8], const uint8_t block[64],
                       uint8_t block_len, uint64_t counter, uint8_t flags,
                       uint8_t *out, size_t outblocks) {
#if !defined(_WIN32)
  tb_pool_xof(cv, block, block_len, counter, flags, out, outblocks);
#else
  TB_XOF_MANY_SERIAL(cv, block, block_len, counter, flags, out, outblocks);
#endif
}

int tb_crate_hash_fd_subtree(int fd, uint64_t file_len, const uint32_t key[8],
                             uint8_t flags, uint8_t out[64]) {
#if !defined(_WIN32)
  return tb_pool_hash_fd_subtree(fd, file_len, key, flags, out);
#else
  (void)fd; (void)file_len; (void)key; (void)flags; (void)out;
  return -1;
#endif
}

// Symbols used by csrc/turboblake_gpu.c for its CPU+GPU split:
int turboblake_spans(uint32_t n, const unsigned char *const *p,
                     const uint64_t *len, const uint64_t *cb,
                     const uint32_t key[8], uint32_t kf,
                     unsigned char (*out)[32]) {
#if !defined(_WIN32)
  return tb_pool_spans(n, p, len, cb, key, kf, out);
#else
  (void)n; (void)p; (void)len; (void)cb; (void)key; (void)kf; (void)out;
  return 0;
#endif
}

int turboblake_running(void) {
#if !defined(_WIN32)
  return tb_pool_running();
#else
  return 0;
#endif
}
