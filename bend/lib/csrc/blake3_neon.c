// turboblake 8-way NEON implementation for AArch64 (with 4-way fallback).
//
// Interleaves two independent 4-way NEON groups (8 chunks at once) with fully
// unrolled rounds, hiding NEON instruction latency on wide ARM64 cores (Apple
// Silicon M1-M5, Neoverse, Cortex-X) for ~1.5x higher single-core throughput
// than upstream's 4-way NEON, plus an 8-way NEON XOF implementation (~3.3x
// faster than portable scalar XOF).
//
// Guard-page safe: padded 2-3 and 5-7 input calls only read valid bytes from
// inputs[0], never past any input buffer's end.
#include "blake3_impl.h"

#include <arm_neon.h>

#ifdef __ARM_BIG_ENDIAN
#error "This implementation only supports little-endian ARM."
#endif

INLINE uint32x4_t loadu_128(const uint8_t src[16]) {
  return vreinterpretq_u32_u8(vld1q_u8(src));
}

INLINE void storeu_128(uint32x4_t src, uint8_t dest[16]) {
  vst1q_u8(dest, vreinterpretq_u8_u32(src));
}

INLINE uint32x4_t set1_128(uint32_t x) { return vdupq_n_u32(x); }

INLINE uint32x4_t set4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  uint32_t array[4] = {a, b, c, d};
  return vld1q_u32(array);
}

INLINE uint32x4_t rot16_128(uint32x4_t x) {
  return vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(x)));
}

INLINE uint32x4_t rot12_128(uint32x4_t x) {
  return vsriq_n_u32(vshlq_n_u32(x, 32 - 12), x, 12);
}

INLINE uint32x4_t rot7_128(uint32x4_t x) {
  return vsriq_n_u32(vshlq_n_u32(x, 32 - 7), x, 7);
}

#if defined(__aarch64__) || defined(_M_ARM64)
INLINE uint32x4_t rot8_128(uint32x4_t x, uint8x16_t tbl) {
  return vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(x), tbl));
}

INLINE void transpose_vecs_128(uint32x4_t vecs[4]) {
  uint32x4_t t0 = vzip1q_u32(vecs[0], vecs[1]);
  uint32x4_t t1 = vzip2q_u32(vecs[0], vecs[1]);
  uint32x4_t t2 = vzip1q_u32(vecs[2], vecs[3]);
  uint32x4_t t3 = vzip2q_u32(vecs[2], vecs[3]);
  vecs[0] = vreinterpretq_u32_u64(
      vzip1q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
  vecs[1] = vreinterpretq_u32_u64(
      vzip2q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
  vecs[2] = vreinterpretq_u32_u64(
      vzip1q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
  vecs[3] = vreinterpretq_u32_u64(
      vzip2q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
}
#else
INLINE uint32x4_t rot8_128(uint32x4_t x, uint8x16_t tbl) {
  (void)tbl;
  return vsriq_n_u32(vshlq_n_u32(x, 32 - 8), x, 8);
}

INLINE void transpose_vecs_128(uint32x4_t vecs[4]) {
  uint32x4x2_t rows01 = vtrnq_u32(vecs[0], vecs[1]);
  uint32x4x2_t rows23 = vtrnq_u32(vecs[2], vecs[3]);
  vecs[0] =
      vcombine_u32(vget_low_u32(rows01.val[0]), vget_low_u32(rows23.val[0]));
  vecs[1] =
      vcombine_u32(vget_low_u32(rows01.val[1]), vget_low_u32(rows23.val[1]));
  vecs[2] =
      vcombine_u32(vget_high_u32(rows01.val[0]), vget_high_u32(rows23.val[0]));
  vecs[3] =
      vcombine_u32(vget_high_u32(rows01.val[1]), vget_high_u32(rows23.val[1]));
}
#endif

INLINE void transpose_msg_vecs4(const uint8_t *const *inputs,
                                size_t block_offset, uint32x4_t out[16]) {
  for (int q = 0; q < 4; q++) {
    size_t off = block_offset + (size_t)q * 16;
    out[4 * q + 0] = loadu_128(&inputs[0][off]);
    out[4 * q + 1] = loadu_128(&inputs[1][off]);
    out[4 * q + 2] = loadu_128(&inputs[2][off]);
    out[4 * q + 3] = loadu_128(&inputs[3][off]);
    transpose_vecs_128(&out[4 * q]);
  }
}

INLINE void load_counters4(uint64_t counter, bool increment_counter,
                           uint32x4_t *out_low, uint32x4_t *out_high) {
  uint64_t mask = increment_counter ? ~0ULL : 0ULL;
  *out_low = set4(
      counter_low(counter + (mask & 0)), counter_low(counter + (mask & 1)),
      counter_low(counter + (mask & 2)), counter_low(counter + (mask & 3)));
  *out_high = set4(
      counter_high(counter + (mask & 0)), counter_high(counter + (mask & 1)),
      counter_high(counter + (mask & 2)), counter_high(counter + (mask & 3)));
}

#define B3_ROT16(x, tbl) rot16_128(x)
#define B3_ROT8(x, tbl) rot8_128((x), (tbl))

#define B3_HALF4(v, m, i0, i1, i2, i3, j0, j1, j2, j3, k0, k1, k2, k3, l0, l1, \
                 l2, l3, m0, m1, m2, m3, RD, RB, tbl)                          \
  do {                                                                          \
    v[i0] = vaddq_u32(v[i0], m[m0]);                                            \
    v[i1] = vaddq_u32(v[i1], m[m1]);                                            \
    v[i2] = vaddq_u32(v[i2], m[m2]);                                            \
    v[i3] = vaddq_u32(v[i3], m[m3]);                                            \
    v[i0] = vaddq_u32(v[i0], v[j0]);                                            \
    v[i1] = vaddq_u32(v[i1], v[j1]);                                            \
    v[i2] = vaddq_u32(v[i2], v[j2]);                                            \
    v[i3] = vaddq_u32(v[i3], v[j3]);                                            \
    v[l0] = RD(veorq_u32(v[l0], v[i0]), tbl);                                   \
    v[l1] = RD(veorq_u32(v[l1], v[i1]), tbl);                                   \
    v[l2] = RD(veorq_u32(v[l2], v[i2]), tbl);                                   \
    v[l3] = RD(veorq_u32(v[l3], v[i3]), tbl);                                   \
    v[k0] = vaddq_u32(v[k0], v[l0]);                                            \
    v[k1] = vaddq_u32(v[k1], v[l1]);                                            \
    v[k2] = vaddq_u32(v[k2], v[l2]);                                            \
    v[k3] = vaddq_u32(v[k3], v[l3]);                                            \
    v[j0] = RB(veorq_u32(v[j0], v[k0]));                                        \
    v[j1] = RB(veorq_u32(v[j1], v[k1]));                                        \
    v[j2] = RB(veorq_u32(v[j2], v[k2]));                                        \
    v[j3] = RB(veorq_u32(v[j3], v[k3]));                                        \
  } while (0)

#define B3_ROUND4(v, m, r, tbl)                                                 \
  do {                                                                          \
    B3_HALF4(v, m, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,       \
             MSG_SCHEDULE[r][0], MSG_SCHEDULE[r][2], MSG_SCHEDULE[r][4],        \
             MSG_SCHEDULE[r][6], B3_ROT16, rot12_128, tbl);                     \
    B3_HALF4(v, m, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,       \
             MSG_SCHEDULE[r][1], MSG_SCHEDULE[r][3], MSG_SCHEDULE[r][5],        \
             MSG_SCHEDULE[r][7], B3_ROT8, rot7_128, tbl);                       \
    B3_HALF4(v, m, 0, 1, 2, 3, 5, 6, 7, 4, 10, 11, 8, 9, 15, 12, 13, 14,       \
             MSG_SCHEDULE[r][8], MSG_SCHEDULE[r][10], MSG_SCHEDULE[r][12],      \
             MSG_SCHEDULE[r][14], B3_ROT16, rot12_128, tbl);                    \
    B3_HALF4(v, m, 0, 1, 2, 3, 5, 6, 7, 4, 10, 11, 8, 9, 15, 12, 13, 14,       \
             MSG_SCHEDULE[r][9], MSG_SCHEDULE[r][11], MSG_SCHEDULE[r][13],      \
             MSG_SCHEDULE[r][15], B3_ROT8, rot7_128, tbl);                      \
  } while (0)

#define B3_ROUND8(va, vb, ma, mb, r, tbl)                                       \
  do {                                                                          \
    B3_ROUND4(va, ma, r, tbl);                                                  \
    B3_ROUND4(vb, mb, r, tbl);                                                  \
  } while (0)

static const uint8_t ROT8_TBL[16] = {
    1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12,
};

static void blake3_hash4_neon(const uint8_t *const *inputs, size_t blocks,
                              const uint32_t key[8], uint64_t counter,
                              bool increment_counter, uint8_t flags,
                              uint8_t flags_start, uint8_t flags_end,
                              uint8_t *out) {
  const uint8x16_t tbl = vld1q_u8(ROT8_TBL);
  uint32x4_t h_vecs[8] = {
      set1_128(key[0]), set1_128(key[1]), set1_128(key[2]), set1_128(key[3]),
      set1_128(key[4]), set1_128(key[5]), set1_128(key[6]), set1_128(key[7]),
  };
  uint32x4_t counter_low_vec, counter_high_vec;
  load_counters4(counter, increment_counter, &counter_low_vec,
                 &counter_high_vec);
  uint32x4_t block_len_vec = set1_128(BLAKE3_BLOCK_LEN);
  uint8_t block_flags = flags | flags_start;

  for (size_t block = 0; block < blocks; block++) {
    if (block + 1 == blocks) {
      block_flags |= flags_end;
    }
    uint32x4_t block_flags_vec = set1_128(block_flags);
    uint32x4_t msg_vecs[16];
    transpose_msg_vecs4(inputs, block * BLAKE3_BLOCK_LEN, msg_vecs);

    uint32x4_t v[16] = {
        h_vecs[0],       h_vecs[1],        h_vecs[2],     h_vecs[3],
        h_vecs[4],       h_vecs[5],        h_vecs[6],     h_vecs[7],
        set1_128(IV[0]), set1_128(IV[1]),  set1_128(IV[2]), set1_128(IV[3]),
        counter_low_vec, counter_high_vec, block_len_vec, block_flags_vec,
    };
    B3_ROUND4(v, msg_vecs, 0, tbl);
    B3_ROUND4(v, msg_vecs, 1, tbl);
    B3_ROUND4(v, msg_vecs, 2, tbl);
    B3_ROUND4(v, msg_vecs, 3, tbl);
    B3_ROUND4(v, msg_vecs, 4, tbl);
    B3_ROUND4(v, msg_vecs, 5, tbl);
    B3_ROUND4(v, msg_vecs, 6, tbl);
    for (int i = 0; i < 8; i++) {
      h_vecs[i] = veorq_u32(v[i], v[i + 8]);
    }
    block_flags = flags;
  }

  transpose_vecs_128(&h_vecs[0]);
  transpose_vecs_128(&h_vecs[4]);
  for (int i = 0; i < 4; i++) {
    storeu_128(h_vecs[i], &out[(2 * i) * sizeof(uint32x4_t)]);
    storeu_128(h_vecs[4 + i], &out[(2 * i + 1) * sizeof(uint32x4_t)]);
  }
}

static void blake3_hash8_neon(const uint8_t *const *inputs, size_t blocks,
                              const uint32_t key[8], uint64_t counter,
                              bool increment_counter, uint8_t flags,
                              uint8_t flags_start, uint8_t flags_end,
                              uint8_t *out) {
  const uint8x16_t tbl = vld1q_u8(ROT8_TBL);
  uint32x4_t ha[8], hb[8];
  for (int i = 0; i < 8; i++) {
    ha[i] = hb[i] = set1_128(key[i]);
  }
  uint32x4_t cla, cha, clb, chb;
  load_counters4(counter, increment_counter, &cla, &cha);
  load_counters4(increment_counter ? counter + 4 : counter, increment_counter,
                 &clb, &chb);
  uint32x4_t blen = set1_128(BLAKE3_BLOCK_LEN);
  uint32x4_t iv0 = set1_128(IV[0]);
  uint32x4_t iv1 = set1_128(IV[1]);
  uint32x4_t iv2 = set1_128(IV[2]);
  uint32x4_t iv3 = set1_128(IV[3]);
  uint8_t bf = flags | flags_start;

  for (size_t blk = 0; blk < blocks; blk++) {
    if (blk + 1 == blocks) {
      bf |= flags_end;
    }
    uint32x4_t fv = set1_128(bf);
    uint32x4_t ma[16], mb[16];
    transpose_msg_vecs4(inputs, blk * BLAKE3_BLOCK_LEN, ma);
    transpose_msg_vecs4(inputs + 4, blk * BLAKE3_BLOCK_LEN, mb);

    uint32x4_t va[16] = {
        ha[0], ha[1], ha[2], ha[3], ha[4], ha[5], ha[6], ha[7],
        iv0,   iv1,   iv2,   iv3,   cla,   cha,   blen,  fv,
    };
    uint32x4_t vb[16] = {
        hb[0], hb[1], hb[2], hb[3], hb[4], hb[5], hb[6], hb[7],
        iv0,   iv1,   iv2,   iv3,   clb,   chb,   blen,  fv,
    };
    B3_ROUND8(va, vb, ma, mb, 0, tbl);
    B3_ROUND8(va, vb, ma, mb, 1, tbl);
    B3_ROUND8(va, vb, ma, mb, 2, tbl);
    B3_ROUND8(va, vb, ma, mb, 3, tbl);
    B3_ROUND8(va, vb, ma, mb, 4, tbl);
    B3_ROUND8(va, vb, ma, mb, 5, tbl);
    B3_ROUND8(va, vb, ma, mb, 6, tbl);
    for (int i = 0; i < 8; i++) {
      ha[i] = veorq_u32(va[i], va[i + 8]);
      hb[i] = veorq_u32(vb[i], vb[i + 8]);
    }
    bf = flags;
  }

  transpose_vecs_128(&ha[0]);
  transpose_vecs_128(&ha[4]);
  for (int i = 0; i < 4; i++) {
    storeu_128(ha[i], &out[(2 * i) * sizeof(uint32x4_t)]);
    storeu_128(ha[4 + i], &out[(2 * i + 1) * sizeof(uint32x4_t)]);
  }
  transpose_vecs_128(&hb[0]);
  transpose_vecs_128(&hb[4]);
  for (int i = 0; i < 4; i++) {
    storeu_128(hb[i], &out[128 + (2 * i) * sizeof(uint32x4_t)]);
    storeu_128(hb[4 + i], &out[128 + (2 * i + 1) * sizeof(uint32x4_t)]);
  }
}

void blake3_compress_in_place_portable(uint32_t cv[8],
                                       const uint8_t block[BLAKE3_BLOCK_LEN],
                                       uint8_t block_len, uint64_t counter,
                                       uint8_t flags);

void blake3_compress_xof_portable(const uint32_t cv[8],
                                  const uint8_t block[BLAKE3_BLOCK_LEN],
                                  uint8_t block_len, uint64_t counter,
                                  uint8_t flags, uint8_t out[64]);

INLINE void hash_one_neon(const uint8_t *input, size_t blocks,
                          const uint32_t key[8], uint64_t counter,
                          uint8_t flags, uint8_t flags_start, uint8_t flags_end,
                          uint8_t out[BLAKE3_OUT_LEN]) {
  uint32_t cv[8];
  memcpy(cv, key, BLAKE3_KEY_LEN);
  uint8_t block_flags = flags | flags_start;
  while (blocks > 0) {
    if (blocks == 1) {
      block_flags |= flags_end;
    }
    blake3_compress_in_place_portable(cv, input, BLAKE3_BLOCK_LEN, counter,
                                      block_flags);
    input = &input[BLAKE3_BLOCK_LEN];
    blocks -= 1;
    block_flags = flags;
  }
  memcpy(out, cv, BLAKE3_OUT_LEN);
}

void blake3_hash_many_neon(const uint8_t *const *inputs, size_t num_inputs,
                           size_t blocks, const uint32_t key[8],
                           uint64_t counter, bool increment_counter,
                           uint8_t flags, uint8_t flags_start,
                           uint8_t flags_end, uint8_t *out) {
  if (num_inputs == 0 || blocks == 0) {
    return;
  }
  while (num_inputs >= 8) {
    blake3_hash8_neon(inputs, blocks, key, counter, increment_counter, flags,
                      flags_start, flags_end, out);
    if (increment_counter) {
      counter += 8;
    }
    inputs += 8;
    num_inputs -= 8;
    out += 8 * BLAKE3_OUT_LEN;
  }
  if (num_inputs >= 5) {
    const uint8_t *padded[8];
    uint8_t tmp[8 * BLAKE3_OUT_LEN];
    for (size_t i = 0; i < 8; i++) {
      padded[i] = i < num_inputs ? inputs[i] : inputs[0];
    }
    blake3_hash8_neon(padded, blocks, key, counter, increment_counter, flags,
                      flags_start, flags_end, tmp);
    memcpy(out, tmp, num_inputs * BLAKE3_OUT_LEN);
    return;
  }
  if (num_inputs == 4) {
    blake3_hash4_neon(inputs, blocks, key, counter, increment_counter, flags,
                      flags_start, flags_end, out);
    return;
  }
  if (num_inputs >= 2) {
    const uint8_t *padded[4];
    uint8_t tmp[4 * BLAKE3_OUT_LEN];
    for (size_t i = 0; i < 4; i++) {
      padded[i] = i < num_inputs ? inputs[i] : inputs[0];
    }
    blake3_hash4_neon(padded, blocks, key, counter, increment_counter, flags,
                      flags_start, flags_end, tmp);
    memcpy(out, tmp, num_inputs * BLAKE3_OUT_LEN);
    return;
  }
  if (num_inputs == 1) {
    hash_one_neon(inputs[0], blocks, key, counter, flags, flags_start,
                  flags_end, out);
  }
}

void blake3_xof_many_neon(const uint32_t cv[8],
                          const uint8_t block[BLAKE3_BLOCK_LEN],
                          uint8_t block_len, uint64_t counter, uint8_t flags,
                          uint8_t *out, size_t outblocks) {
  if (outblocks == 0) {
    return;
  }
  const uint8x16_t tbl = vld1q_u8(ROT8_TBL);
  uint32_t bw[16];
  memcpy(bw, block, BLAKE3_BLOCK_LEN);
  uint32x4_t m[16], cv_v[8];
  for (int i = 0; i < 16; i++) {
    m[i] = set1_128(bw[i]);
  }
  for (int i = 0; i < 8; i++) {
    cv_v[i] = set1_128(cv[i]);
  }
  uint32x4_t iv0 = set1_128(IV[0]);
  uint32x4_t iv1 = set1_128(IV[1]);
  uint32x4_t iv2 = set1_128(IV[2]);
  uint32x4_t iv3 = set1_128(IV[3]);
  uint32x4_t blen = set1_128(block_len);
  uint32x4_t fv = set1_128(flags);

  while (outblocks >= 8) {
    uint32x4_t cla, cha, clb, chb;
    load_counters4(counter, true, &cla, &cha);
    load_counters4(counter + 4, true, &clb, &chb);
    uint32x4_t va[16] = {
        cv_v[0], cv_v[1], cv_v[2], cv_v[3], cv_v[4], cv_v[5], cv_v[6], cv_v[7],
        iv0,     iv1,     iv2,     iv3,     cla,     cha,     blen,    fv,
    };
    uint32x4_t vb[16] = {
        cv_v[0], cv_v[1], cv_v[2], cv_v[3], cv_v[4], cv_v[5], cv_v[6], cv_v[7],
        iv0,     iv1,     iv2,     iv3,     clb,     chb,     blen,    fv,
    };
    B3_ROUND8(va, vb, m, m, 0, tbl);
    B3_ROUND8(va, vb, m, m, 1, tbl);
    B3_ROUND8(va, vb, m, m, 2, tbl);
    B3_ROUND8(va, vb, m, m, 3, tbl);
    B3_ROUND8(va, vb, m, m, 4, tbl);
    B3_ROUND8(va, vb, m, m, 5, tbl);
    B3_ROUND8(va, vb, m, m, 6, tbl);
    for (int i = 0; i < 8; i++) {
      va[i] = veorq_u32(va[i], va[i + 8]);
      va[i + 8] = veorq_u32(va[i + 8], cv_v[i]);
      vb[i] = veorq_u32(vb[i], vb[i + 8]);
      vb[i + 8] = veorq_u32(vb[i + 8], cv_v[i]);
    }
    transpose_vecs_128(&va[0]);
    transpose_vecs_128(&va[4]);
    transpose_vecs_128(&va[8]);
    transpose_vecs_128(&va[12]);
    for (int i = 0; i < 4; i++) {
      storeu_128(va[i], out + i * 64 + 0);
      storeu_128(va[4 + i], out + i * 64 + 16);
      storeu_128(va[8 + i], out + i * 64 + 32);
      storeu_128(va[12 + i], out + i * 64 + 48);
    }
    transpose_vecs_128(&vb[0]);
    transpose_vecs_128(&vb[4]);
    transpose_vecs_128(&vb[8]);
    transpose_vecs_128(&vb[12]);
    for (int i = 0; i < 4; i++) {
      storeu_128(vb[i], out + 256 + i * 64 + 0);
      storeu_128(vb[4 + i], out + 256 + i * 64 + 16);
      storeu_128(vb[8 + i], out + 256 + i * 64 + 32);
      storeu_128(vb[12 + i], out + 256 + i * 64 + 48);
    }
    counter += 8;
    out += 512;
    outblocks -= 8;
  }

  while (outblocks >= 4) {
    uint32x4_t cla, cha;
    load_counters4(counter, true, &cla, &cha);
    uint32x4_t va[16] = {
        cv_v[0], cv_v[1], cv_v[2], cv_v[3], cv_v[4], cv_v[5], cv_v[6], cv_v[7],
        iv0,     iv1,     iv2,     iv3,     cla,     cha,     blen,    fv,
    };
    B3_ROUND4(va, m, 0, tbl);
    B3_ROUND4(va, m, 1, tbl);
    B3_ROUND4(va, m, 2, tbl);
    B3_ROUND4(va, m, 3, tbl);
    B3_ROUND4(va, m, 4, tbl);
    B3_ROUND4(va, m, 5, tbl);
    B3_ROUND4(va, m, 6, tbl);
    for (int i = 0; i < 8; i++) {
      va[i] = veorq_u32(va[i], va[i + 8]);
      va[i + 8] = veorq_u32(va[i + 8], cv_v[i]);
    }
    transpose_vecs_128(&va[0]);
    transpose_vecs_128(&va[4]);
    transpose_vecs_128(&va[8]);
    transpose_vecs_128(&va[12]);
    for (int i = 0; i < 4; i++) {
      storeu_128(va[i], out + i * 64 + 0);
      storeu_128(va[4 + i], out + i * 64 + 16);
      storeu_128(va[8 + i], out + i * 64 + 32);
      storeu_128(va[12 + i], out + i * 64 + 48);
    }
    counter += 4;
    out += 256;
    outblocks -= 4;
  }

  while (outblocks > 0) {
    blake3_compress_xof_portable(cv, block, block_len, counter, flags, out);
    counter += 1;
    out += 64;
    outblocks -= 1;
  }
}
