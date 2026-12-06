// No engine on Windows yet (ADR 0020): the module is the official C there,
// and HashFiles reads every file with a Hasher.
#include <stddef.h>
#include <stdint.h>
#include "csrc/blake3.h"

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

int b3e_files(uint32_t n, const char* const* paths, unsigned char (*out)[32], int* err) {
  (void)n, (void)paths, (void)out, (void)err;
  return 0;
}
