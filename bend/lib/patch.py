#!/usr/bin/env python3
"""The two source patches libturboblake needs, each checked to apply.

  patch.py hook   <blake3.c>   the subtree hook in the official C library
  patch.py embed  <engine.c>   Bend's emitted C, made fit to run inside
                               another program: no process-wide signal
                               handlers (a host such as V8 or Go owns those),
                               and no runtime code at load (the constructors
                               run from b3e_boot, after engine.c's CPU check)
"""
import re
import sys

HOOK_DECL = (
    '#include "blake3_impl.h"\n',
    '#include "blake3_impl.h"\n'
    '#if defined(TURBOBLAKE)\n'
    '#include "turboblake.h"\n'
    '#endif\n',
)

HOOK_CALL = (
    '#if defined(BLAKE3_TESTING)\n'
    '  assert(input_len > BLAKE3_CHUNK_LEN);\n'
    '#endif\n'
    '\n'
    '  uint8_t cv_array[MAX_SIMD_DEGREE_OR_2 * BLAKE3_OUT_LEN];\n',
    '#if defined(BLAKE3_TESTING)\n'
    '  assert(input_len > BLAKE3_CHUNK_LEN);\n'
    '#endif\n'
    '\n'
    '#if defined(TURBOBLAKE)\n'
    '  // libturboblake: a big subtree goes to the Bend engine, all cores\n'
    '  if (turboblake_subtree(input, input_len, key, chunk_counter, flags, out)) {\n'
    '    return;\n'
    '  }\n'
    '#endif\n'
    '\n'
    '  uint8_t cv_array[MAX_SIMD_DEGREE_OR_2 * BLAKE3_OUT_LEN];\n',
)

IMPL_H = [
    ('#elif BLAKE3_USE_NEON == 1\n#define MAX_SIMD_DEGREE 4\n',
     '#elif BLAKE3_USE_NEON == 1\n#define MAX_SIMD_DEGREE 8\n'),
    ('void blake3_hash_many_neon(const uint8_t *const *inputs, size_t num_inputs,\n'
     '                           size_t blocks, const uint32_t key[8],\n'
     '                           uint64_t counter, bool increment_counter,\n'
     '                           uint8_t flags, uint8_t flags_start,\n'
     '                           uint8_t flags_end, uint8_t *out);\n'
     '#endif\n',
     'void blake3_hash_many_neon(const uint8_t *const *inputs, size_t num_inputs,\n'
     '                           size_t blocks, const uint32_t key[8],\n'
     '                           uint64_t counter, bool increment_counter,\n'
     '                           uint8_t flags, uint8_t flags_start,\n'
     '                           uint8_t flags_end, uint8_t *out);\n'
     'void blake3_xof_many_neon(const uint32_t cv[8],\n'
     '                          const uint8_t block[BLAKE3_BLOCK_LEN],\n'
     '                          uint8_t block_len, uint64_t counter, uint8_t flags,\n'
     '                          uint8_t *out, size_t outblocks);\n'
     '#endif\n'),
]

DISPATCH_C = [
    ('#include "blake3_impl.h"\n',
     '#include "blake3_impl.h"\n'
     '#if defined(TURBOBLAKE)\n'
     '#include "turboblake.h"\n'
     '#endif\n'),
    ('void blake3_xof_many(const uint32_t cv[8],\n'
     '                     const uint8_t block[BLAKE3_BLOCK_LEN],\n'
     '                     uint8_t block_len, uint64_t counter, uint8_t flags,\n'
     '                     uint8_t out[64], size_t outblocks) {\n'
     '  if (outblocks == 0) {\n'
     '    // The current assembly implementation always outputs at least 1 block.\n'
     '    return;\n'
     '  }\n'
     '#if defined(IS_X86)\n'
     '  const enum cpu_feature features = get_cpu_features();\n'
     '  MAYBE_UNUSED(features);\n'
     '#if !defined(_WIN32) && !defined(__CYGWIN__) && !defined(BLAKE3_NO_AVX512)\n'
     '  if (features & AVX512VL) {\n'
     '    blake3_xof_many_avx512(cv, block, block_len, counter, flags, out, outblocks);\n'
     '    return;\n'
     '  }\n'
     '#endif\n'
     '#endif\n'
     '  for(size_t i = 0; i < outblocks; ++i) {\n'
     '    blake3_compress_xof(cv, block, block_len, counter + i, flags, out + 64*i);\n'
     '  }\n'
     '}\n',
     'void blake3_xof_many_serial(const uint32_t cv[8],\n'
     '                            const uint8_t block[BLAKE3_BLOCK_LEN],\n'
     '                            uint8_t block_len, uint64_t counter, uint8_t flags,\n'
     '                            uint8_t out[64], size_t outblocks) {\n'
     '  if (outblocks == 0) {\n'
     '    return;\n'
     '  }\n'
     '#if defined(IS_X86)\n'
     '  const enum cpu_feature features = get_cpu_features();\n'
     '  MAYBE_UNUSED(features);\n'
     '#if !defined(_WIN32) && !defined(__CYGWIN__) && !defined(BLAKE3_NO_AVX512)\n'
     '  if (features & AVX512VL) {\n'
     '    blake3_xof_many_avx512(cv, block, block_len, counter, flags, out, outblocks);\n'
     '    return;\n'
     '  }\n'
     '#endif\n'
     '#endif\n'
     '#if BLAKE3_USE_NEON == 1\n'
     '  blake3_xof_many_neon(cv, block, block_len, counter, flags, out, outblocks);\n'
     '  return;\n'
     '#endif\n'
     '  for(size_t i = 0; i < outblocks; ++i) {\n'
     '    blake3_compress_xof(cv, block, block_len, counter + i, flags, out + 64*i);\n'
     '  }\n'
     '}\n'
     '\n'
     'void blake3_xof_many(const uint32_t cv[8],\n'
     '                     const uint8_t block[BLAKE3_BLOCK_LEN],\n'
     '                     uint8_t block_len, uint64_t counter, uint8_t flags,\n'
     '                     uint8_t out[64], size_t outblocks) {\n'
     '  if (outblocks == 0) {\n'
     '    return;\n'
     '  }\n'
     '#if defined(TURBOBLAKE)\n'
     '  turboblake_xof_many(cv, block, block_len, counter, flags, out, outblocks);\n'
     '#else\n'
     '  blake3_xof_many_serial(cv, block, block_len, counter, flags, out, outblocks);\n'
     '#endif\n'
     '}\n'),
    ('#if BLAKE3_USE_NEON == 1\n  return 4;\n#endif\n',
     '#if BLAKE3_USE_NEON == 1\n  return 8;\n#endif\n'),
]

EMBED = [
    # pool_stack: the SIGSEGV/SIGBUS trap that reports a stack overflow
    ('  sigaction(SIGSEGV, &sa, NULL);\n  sigaction(SIGBUS, &sa, NULL);\n',
     '#ifndef BEND_EMBED\n  sigaction(SIGSEGV, &sa, NULL);\n  sigaction(SIGBUS, &sa, NULL);\n#endif\n'),
    # io_loop: SIGPIPE ignored process-wide
    ('  io_stk = pool_stack();\n  signal(SIGPIPE, SIG_IGN);\n',
     '  io_stk = pool_stack();\n#ifndef BEND_EMBED\n  signal(SIGPIPE, SIG_IGN);\n#endif\n'),
    # corpus_at: inside the room engine.c reserved on macOS (b3e_reserve), a
    # map replaces the reservation (MAP_FIXED); a hint never lands there
    ('static bool corpus_at(void* at, u64 size) {\n',
     'static bool corpus_at(void* at, u64 size) {\n'
     '#if defined(BEND_EMBED) && defined(__APPLE__)\n'
     '  extern char* b3e_resv;\n'
     '  extern u64 b3e_resv_len;\n'
     '  if (b3e_resv != NULL && (char*)at >= b3e_resv && (char*)at + size <= b3e_resv + b3e_resv_len) {\n'
     '    return mmap(at, size, PROT_READ | PROT_WRITE,\n'
     '      MAP_PRIVATE | MAP_ANON | MAP_NORESERVE | MAP_FIXED, -1, 0) == at;\n'
     '  }\n'
     '#endif\n'),
    # corpus_map: on macOS, the heap goes in that room; elsewhere, a few TiB
    # below the first big input the engine sees (engine.c's b3e_hint), so the
    # 8 TiB a Term can name cover the host's memory and the engine reads it
    # where it lies; else, on Linux, 7 TiB below where mmap hands out memory
    # (malloc maps big buffers there); or at B3E_HEAP_AT, if the build fixes it
    ('static void* corpus_map(u64 size) {\n',
     'static void* corpus_map(u64 size) {\n'
     '#if defined(BEND_EMBED) && defined(__APPLE__)\n'
     '  extern char* b3e_resv;\n'
     '  if (b3e_resv != NULL && corpus_at(b3e_resv, size)) {\n'
     '    return b3e_resv;\n'
     '  }\n'
     '#endif\n'
     '#if defined(BEND_EMBED) && defined(B3E_HEAP_AT)\n'
     '  if (corpus_at((void*)(uintptr_t)(B3E_HEAP_AT), size)) {\n'
     '    return (void*)(uintptr_t)(B3E_HEAP_AT);\n'
     '  }\n'
     '#endif\n'
     '#if defined(BEND_EMBED)\n'
     '  extern uintptr_t b3e_hint;\n'
     '  u64 near = (u64)b3e_hint & ~((1ull << 30) - 1);\n'
     '  for (u32 d = 0; near != 0 && d < 6; d += 1) {\n'
     '    u64 back = (u64[]){ 4, 2, 6, 1, 3, 5 }[d] << 40;\n'
     '    if (near > back + (1ull << 40) && corpus_at((void*)(uintptr_t)(near - back), size)) {\n'
     '      return (void*)(uintptr_t)(near - back);\n'
     '    }\n'
     '  }\n'
     '#endif\n'
     '#if defined(BEND_EMBED) && defined(__linux__)\n'
     '  void* probe = mmap(NULL, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);\n'
     '  if (probe != MAP_FAILED) {\n'
     '    u64 top = (u64)(uintptr_t)probe & ~((1ull << 30) - 1);\n'
     '    munmap(probe, 4096);\n'
     '    if (top > (8ull << 40) && corpus_at((void*)(uintptr_t)(top - (7ull << 40)), size)) {\n'
     '      return (void*)(uintptr_t)(top - (7ull << 40));\n'
     '    }\n'
     '  }\n'
     '#endif\n'),
]


# The runtime's constructors (effect tables, a clock) are compiled for the
# engine's baseline CPU, so in a library they must not run at load: they
# become plain functions that b3e_ctors, which b3e_boot calls once the CPU
# check passes, runs in order. b3e_reserve (engine.c) stays a constructor:
# it is compiled for plain x86-64 and asks first.
CTOR = re.compile(r"static void __attribute__\(\(constructor\)\) (\w+)\(void\) \{\n")


def defer_ctors(path):
    s = open(path).read()
    names = CTOR.findall(s)
    if not names:
        sys.exit(f"patch.py: {path}: no constructors found")
    s = CTOR.sub(r"static void B3E_CTOR \1(void) {\n", s)
    head = ("#if defined(BEND_EMBED)\n#define B3E_CTOR  // run by b3e_ctors (patch.py)\n"
            "#else\n#define B3E_CTOR __attribute__((constructor))\n#endif\n")
    tail = ("\n#if defined(BEND_EMBED)\nstatic void b3e_ctors(void) {\n"
            + "".join(f"  {n}();\n" for n in names) + "}\n#endif\n")
    open(path, "w").write(head + s + tail)


def apply(path, pairs):
    s = open(path).read()
    for old, new in pairs:
        if s.count(old) != 1:
            sys.exit(f"patch.py: {path}: anchor not found once:\n{old}")
        s = s.replace(old, new)
    open(path, "w").write(s)


if __name__ == "__main__":
    what, path = sys.argv[1], sys.argv[2]
    apply(path, {"hook": [HOOK_DECL, HOOK_CALL], "embed": EMBED,
                 "impl_h": IMPL_H, "dispatch": DISPATCH_C}[what])
    if what == "embed":
        defer_ctors(path)
