# The ladder, step by step

There is one section here for each engine commit, oldest first, and
`walkthrough/build.py` turns them, the git history and the saved benchmark
results into the walkthrough page. The comment under each heading picks the
lines of that commit's diff that the page shows.

## scalar fp32 engine
<!-- show src/model.c "static void matmul" -->
The first commit runs Qwen3 in float32, one token at a time on one thread.
Every matrix-vector product is a plain double loop. The scalar engine has no
thread option, even in the eight-thread group below.

For float32 and bfloat16 weights, every greedy token must match Transformers.
On the reference sequence, the largest absolute logit error must be at most
0.002 for both decode and prefill. Quantized weights use different limits
starting at step 5.

## threads
<!-- show src/model.c "static void matmul_rows" -->
Nearly all the time goes into matrix-vector products, and since the rows of a
product don't depend on each other, a small thread pool now splits the rows
of every product, and the attention heads, across cores.

## neon fp32 dot
<!-- show src/model.c "vfmaq_f32(s0" -->
Each row is a dot product, and with a single running sum every multiply-add
waits for the one before it. Four 4-wide NEON accumulators keep sixteen sums
in flight while doing four multiply-adds per instruction.

## bf16 weights
<!-- show src/model.c "static float dot_bf16" -->
Qwen3 ships in bfloat16, and the engine widened it to float32 at load, so
every token streamed twice the bytes it needed. The weights now stay bf16 in
the mapped file and are widened in registers, which is a 16-bit shift because
a bf16 is the top half of a float32.

## int8 weights, sdot
<!-- show src/matmul.c "vdotq_s32" -->
Decoding reads every weight once per token, so the bytes per weight set the
speed. Weights become int8 in blocks of 32 with one scale per block (the
numbers of llama.cpp's Q8_0), activations are quantized the same way before
each product, and SDOT multiplies 16 byte pairs per instruction into int32
sums. The int8 check requires at least 90% agreement on the top token and
mean KL divergence at most 0.02. For the 4-bit weights in step 17 the limits
are 80% and 0.25. Decode and prefill must each pass on the reference sequence.

## spin-wait pool
<!-- show src/pool.c "== seen) cpu_relax()" -->
A forward pass hands the pool a few hundred small jobs per token, and waking
a sleeping thread through a condition variable costs more than many of the
jobs do, so idle workers now spin on an atomic counter instead of sleeping.

## batched prefill
<!-- show src/matmul.c "static void tile_2x4" -->
Prefill now sends up to 128 tokens through each layer together. The original
forward_batch comment says weights are read once per batch, but the SDOT
kernel below loads two rows of weights for four tokens at a time. A full
batch takes 32 such tiles per row pair. Later loads can hit the cache.

## i8mm prefill
<!-- show src/matmul.c "A 4x4 tile is four of them" -->
SMMLA, from the i8mm extension, multiplies a 2x8 int8 matrix by the transpose
of another, which is two rows times two tokens in one instruction and twice
the work of an SDOT. The batched product runs in tiles of 4 rows by 4 tokens,
with four SMMLAs per step.

## 4-row interleave
<!-- show src/matmul.c "(r % 4) * 8" -->
Weights are reordered at load so that each block of 32 columns holds 8 bytes
of row 0, then 8 of rows 1, 2 and 3, and so on. Decoding then streams one
array instead of four rows at once, and SMMLA finds the row pairs it
multiplies already side by side.

## fused qkv, gate/up
<!-- show src/model.c "wqkv" -->
q, k and v are three products of the same input, and so are gate and up.
Because they sit back to back in the file, each set loads as one taller matrix
and runs as one product, with one quantization of the input and one trip
through the pool instead of three or two.

## parallel norms, swiglu
<!-- show src/model.c "for_each_token" -->
Once the products got fast, the work still left on one thread started to show:
the norms, rotary embeddings, cache writes and SwiGLU. They now run on the
pool as well, split by token, or by element when there is only one token.

## rope table
<!-- show src/model.c "rope_cos" -->
Rotary embeddings called cosf and sinf for every pair of every head of every
token, so a table of both, filled once at load, now replaces the calls.

## 8x4 i8mm tiles
<!-- show src/matmul.c "acc[4][2]" -->
The SMMLA kernel grows to 8 rows by 4 tokens, so each input register it loads
feeds four SMMLAs instead of two, and the int32 sums for a whole block stay in
registers.

## avx2 kernels
<!-- show src/x86.c "_mm256_maddubs_epi16" -->
Until this commit x86 ran the plain C fallback. AVX2 has no int8 by int8 dot
product, so the kernel uses the usual trick: VPMADDUBSW multiplies unsigned
bytes by signed ones, so the weights hand their signs to the inputs as |w|
times (x times the sign of w), and VPMADDWD adds the int16 pairs into int32.
The kernels now sit in a table that is filled at startup from what the CPU
reports.

## vnni kernels
<!-- show src/x86.c "_mm256_dpbusd_avx_epi32" -->
VNNI's VPDPBUSD does the multiply, both additions and the accumulation in one
instruction. AVX-VNNI (Alder Lake, Zen 5) and AVX-512 VNNI (Ice Lake, Zen 4)
encode it differently, so the x86 kernels become one body compiled three
times, each with its own dot product inlined, and CI runs every version under
Intel's CPU emulator.

## runtime i8mm, macos
<!-- show src/neon.c "getauxval" -->
The NEON kernels were compiled in only when the compiler targeted dotprod and
i8mm, which tied each binary to the CPU it was built for: built on a Graviton4
it needed i8mm, which an M1 or a Graviton2 lacks, and built for plain arm64 it
never used SDOT. Each kernel now switches its extension on for itself, and the
engine asks the OS at startup which ones the CPU has, through getauxval on
Linux and sysctl on macOS.

## 4-bit weights
<!-- show src/neon.c "vshlq_n_s8" -->
With --q4, layer weights take 4 bits each in blocks of 32 with one scale (the
numbers of llama.cpp's Q4_0), two to a byte. They are packed so that one AND
or one shift turns a register of them into int8s sixteen times too large,
which the SDOT, SMMLA and AVX2 kernels multiply unchanged before dividing by
16 at the end, so decoding streams 4.5 bits per weight instead of 8.5.

## parallel load
<!-- show src/matmul.c "pool_run(quantize_groups" -->
Weights are quantized as the model loads, which ran on one thread and was
fine for 0.6B but slow for 4B. The pool now starts before loading, and each
thread quantizes its share of the row groups.

## hadamard rotation
<!-- show src/matmul.c "static void rotate(float *x)" -->
Qwen3-1.7B failed the int8 check with a mean KL of 0.026 against a limit of
0.02, so its hidden states after every layer were compared with those of
transformers. The error grew just as it did in a simulation that quantizes
the inputs of every product as well as the weights, and well beyond what
quantizing the weights alone costs, because a few inputs are thousands of
times larger than the rest of their block of 32 and the block's scale rounds
the other 31 towards zero. Every block of 32 weights and of inputs now goes
through the same 32x32 Hadamard matrix before it is quantized. Since the
matrix is orthogonal, each block's dot product stays the same while a large
value gets spread over the whole block, and the kernels don't change at all.
Mean KL on Qwen3-1.7B drops to 0.005, and the 4-bit weights stay as they
were, because in the same simulation rotating them made the model less
accurate.

## sdot prefill tiles
<!-- show src/neon.c "void sdot4(" -->
CPUs with SDOT but without i8mm, which includes Apple's M1 and AWS's
Graviton2, had no kernel for four tokens at once, so they ran prompts through
the one-token kernel and the M1 runner prefilled at a little over half the
speed of llama.cpp. A 4-token SDOT kernel now loads (and at 4 bits unpacks)
each register of weights once for all four tokens, and it adds the two lanes
of each row as integers before the scales come in. On the M1 runner that takes
prefill from 109 to 135 tokens/s on one thread, and from 85 to 131 with
--q4, while CPUs with i8mm keep using SMMLA.
