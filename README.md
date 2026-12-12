# abacus

abacus runs dense Qwen3 models on CPUs in about 1,400 lines of C. The [walkthrough](https://mottopanikeiku.github.io/abacus/) follows 20 engine commits from a scalar float32 loop to quantized kernels for arm64 and x86-64.

On a Graviton4 at eight threads, step 13 ran Qwen3-0.6B at **1,051 tokens/s for prefill** and **185 tokens/s for decode**. Against llama.cpp Q8_0 that was **1.56× prefill but only 1.04× decode**. [Check the ratios](#check-the-speed-ratios-without-a-model) with Python alone, or [run the engine](#run-it) on Linux.

![Graviton4 decode and prefill throughput across steps 1–13 at 1, 4 and 8 threads. Dashed lines show llama.cpp Q8_0.](results/ladder.svg)

## Run it

```sh
git clone https://github.com/mottopanikeiku/abacus && cd abacus
make
make model                                   # downloads Qwen3-0.6B (1.5 GB) and converts it, needs python3
./abacus model.bin -p "Why is the sky blue?"
```

`-t N` sets the thread count (all available CPUs by default), `--temp 0` makes decoding greedy and `--raw` skips the chat template. `--q4` uses four bits instead of eight for layer weights. It [fails the accuracy check on Qwen3-1.7B](#models).

## Speed

The [Graviton4 run](results/table.md) used Qwen3-0.6B on 16 Neoverse-V2 cores. Both engines ran on the first N cores. Prefill and decode are **separate 128-token tests**, not the time to answer a prompt. Rates below are median tokens/s over five interleaved repetitions at step 13. Ratios are medians of the five within-repetition ratios, not quotients of the rounded rates.

| Threads | abacus decode | llama.cpp Q8_0 | ratio | abacus prefill | llama.cpp Q8_0 | ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 45 | 47 | 0.96x | 165 | 97 | 1.70x |
| 4 | 127 | 120 | 1.05x | 582 | 385 | 1.51x |
| 8 | 185 | 177 | 1.04x | 1051 | 672 | 1.56x |

The chart and table group runs by requested thread count. Step 1 was always single-threaded. The [raw observations](results/raw.jsonl) also include 16 threads, where step 13 decode ranged from 1.97 to 277.59 tokens/s across five repetitions. Include `16` in the replay below to see that comparison.

**Step 20 on hosted runners.** Each row compares abacus with llama.cpp in the same job, repetition and thread count. Above 1× means more tokens/s for abacus. These are measurements on the listed runners, not estimates for all machines with those CPUs.

| Runner | CPU, kernels | Threads | Decode vs Q8_0 | Prefill vs Q8_0 | `--q4` decode vs Q4_0 | `--q4` prefill vs Q4_0 |
|---|---|---:|---:|---:|---:|---:|
| ubuntu-24.04-arm | Neoverse-N2, SMMLA | 4 | 1.16x | 1.25x | 1.40x | 1.03x |
| ubuntu-latest | AMD EPYC 9V74, AVX-512 VNNI | 4 | 0.99x | 1.10x | 0.93x | 0.82x |
| ubuntu-latest | AMD EPYC 7763, AVX2 | 4 | 0.93x | 1.07x | 0.97x | 0.95x |
| macos-14 | Apple M1 (virtual), SDOT | 3 | 0.99x | 0.64x | 0.81x | 0.59x |

The 4-bit decode advantage on Neoverse-N2 reverses on both EPYC runners and the virtual M1. See [results/runners/](results/runners) for the rates, intervals and individual jobs. The intervals resample repetitions, not hosts. Linux runs use CPU affinity; macOS runs do not.

## Models

`make model MODEL=Qwen3-1.7B` downloads and converts the model to `Qwen3-1.7B.bin`. `make check MODEL=Qwen3-1.7B` checks int8 against float32 Transformers logits (requires `uv`). The reference supplies the continuation, so a different token choice doesn't change later inputs. This measures agreement over 128 positions across four prompts, not answer quality. Both decode and prefill must reach 90% agreement and mean KL ≤ 0.02 for int8, or 80% and ≤ 0.25 for `--q4`.

| Model | int8: same top token | int8: mean KL | `--q4`: same top token | `--q4`: mean KL |
|---|---:|---:|---:|---:|
| Qwen3-0.6B | 98% | 0.002 | 84% | 0.21 |
| Qwen3-1.7B | 97% | 0.005 | 81% | 0.54, fails |
| Qwen3-4B | 100% | 0.001 | 89% | 0.18 |

These are the decode path's numbers on the Graviton4, and [results/models/](results/models) has the prefill path and every prompt as well. Qwen3-1.7B has passed in int8 only since the Hadamard rotation in commit 19, before which it agreed on 94.5% of tokens with a mean KL of 0.026, and in 4 bits it still misses its limit.

## Platforms

Build with a C compiler that supports `_Float16` (GCC 12+ or recent Clang on x86). `make ARCH=` omits native CPU flags. The engine selects kernels at startup; `./abacus model.bin --info` prints the selection.

- **arm64:** SDOT for single tokens, SMMLA (i8mm) for four-token tiles, or tiled SDOT without i8mm.
- **x86-64:** AVX2, AVX-VNNI or AVX-512 VNNI.
- Both architectures have a plain C fallback.

**Apple Silicon:** The macOS 14 measurements above are historical. On macOS 15 the tiny model passed, but the [real int8 check failed](https://github.com/mottopanikeiku/abacus/actions/runs/48915021383/job/150439728011). Check the exact build against the reference before using its results. CI pins the Qwen3-0.6B revision and reports hashes of the checkpoint, export and reference to distinguish different inputs from different computations.

## The ladder

These are the numbers from the commit messages. Steps 1–13 use the Graviton4’s eight-thread group (step 1 ran on one thread). Rates are median decode tokens/s unless marked prefill. Later measurements name the runner and use four threads unless noted.

1. [scalar fp32 engine: 2.7 tok/s](https://github.com/mottopanikeiku/abacus/commit/4b4c4f19ad62a130c8a08e3ed4b4af0e6da03fa6)
2. [threads: 2.7 -> 20 tok/s](https://github.com/mottopanikeiku/abacus/commit/d134f2310e20e630c40534b048a88fe2d086fc8c)
3. [neon fp32 dot: 20 -> 46 tok/s](https://github.com/mottopanikeiku/abacus/commit/55d0323cfacadc7d65d9cd3ce3d0e361a515e908)
4. [bf16 weights: 46 -> 68 tok/s](https://github.com/mottopanikeiku/abacus/commit/e078d48f2b74a7537bf22bdb10a114c2f36e4a1c)
5. [int8 weights, sdot: 68 -> 100 tok/s](https://github.com/mottopanikeiku/abacus/commit/8ec0e7bdd6d706a652a9cf45b98be4496fc83be2)
6. [spin-wait pool: 115 -> 208 prefill tok/s](https://github.com/mottopanikeiku/abacus/commit/b29302de63ef2e0ee8cd2fa6cb6eaa4483ec5d60)
7. [batched prefill: 208 -> 466 prefill tok/s](https://github.com/mottopanikeiku/abacus/commit/266bd929440a34712b006b1c3109d297bedb4cb2)
8. [i8mm prefill: 466 -> 584 prefill tok/s](https://github.com/mottopanikeiku/abacus/commit/f2555673404a7174b251d056f3d67d893d0fec67)
9. [4-row interleave: 584 -> 635 prefill tok/s](https://github.com/mottopanikeiku/abacus/commit/f3e7e391d0b984ce79ca0350f93ed4aa0c8a7d84)
10. [fused qkv, gate/up: 169 -> 173 tok/s](https://github.com/mottopanikeiku/abacus/commit/7f10e34cf039c1c90e776103007252b1bd045b61)
11. [parallel norms, swiglu: 636 -> 930 prefill tok/s](https://github.com/mottopanikeiku/abacus/commit/2e48ed27e936ded2941e1066ca68983151cec3bd)
12. [rope table: 180 -> 185 tok/s](https://github.com/mottopanikeiku/abacus/commit/e95a153f9eb5a1b92bfad1b4190f72ddc40c9a10)
13. [8x4 i8mm tiles: 938 -> 1051 prefill tok/s](https://github.com/mottopanikeiku/abacus/commit/d44797cbaf6dbfcc6d53ead731bdeb38b142d197)
14. [avx2 kernels: 3.0 -> 51 tok/s (epyc 9v74)](https://github.com/mottopanikeiku/abacus/commit/62a587b8e006f174f4c8cafa7833329ce1f15b76)
15. [vnni kernels: 208 -> 259 prefill tok/s (epyc 9v74)](https://github.com/mottopanikeiku/abacus/commit/9bf8f0374f3999ac0214d39dee8a8f9c0c2e21a9)
16. [runtime i8mm, macos: kernels chosen at startup, builds on macos](https://github.com/mottopanikeiku/abacus/commit/7ee9d008de42f9fef7c550a7c853f5559a552ddb)
17. [4-bit weights: --q4 decode 52 -> 76 tok/s (epyc 9v74)](https://github.com/mottopanikeiku/abacus/commit/2ddcd2e75bbc09cc2676156f0defef359ef9e3b0)
18. [parallel load: 1.7 -> 0.56 s load (neoverse-n2)](https://github.com/mottopanikeiku/abacus/commit/c273fbe35447f1bea3fe3b9c48855df044121c75)
19. [hadamard rotation: 1.7B KL 0.026 -> 0.005](https://github.com/mottopanikeiku/abacus/commit/380ecb9b6bad52f6328d8429372dd5f6a916a409)
20. [sdot prefill tiles: 109 -> 135 prefill tok/s (m1, 1 thread)](https://github.com/mottopanikeiku/abacus/commit/c7c47aaf12592de5adaa0e60564fc52564f767c0)

## How it works

| File | Lines | What |
|---|---:|---|
| [src/model.c](src/model.c) | 327 | load the model, run the transformer on a batch of tokens |
| [src/matmul.c](src/matmul.c) | 211 | quantization, the Hadamard rotation, splitting products over threads, the C kernel |
| [src/neon.c](src/neon.c) | 178 | SDOT and SMMLA kernels for arm64 |
| [src/x86.c](src/x86.c) | 135 | AVX2, AVX-VNNI and AVX-512 VNNI kernels |
| [src/main.c](src/main.c) | 189 | chat, benchmark and check modes |
| [src/tokenizer.c](src/tokenizer.c) | 183 | byte-level BPE with Qwen's pre-tokenizer rules |
| [src/abacus.h](src/abacus.h) | 108 | shared types |
| [src/pool.c](src/pool.c) | 64 | a spinning thread pool |

By default, abacus applies a 32×32 Hadamard rotation to each block of 32 weights before quantizing it to int8 at load time. It applies the same rotation to the inputs. The four-row interleave puts row pairs side by side for SMMLA. The block format and layout follow llama.cpp's Q8_0 and its repacked layouts; rotating before quantizing is the idea behind QuaRot and QuIP#.

Prefill sends up to 128 prompt tokens through each layer together. The optimized kernels reuse a register of weights across **four tokens** at a time. The next tile reloads those weights while they may still be in cache. The plain C fallback, leftover prompt tokens and decode all use one-token products.

## Reproduce

### Check the speed ratios without a model

From the repo root, Python 3.10+ can replay the saved runs without installing
packages, building either engine or overwriting the tables:

```sh
python3 bench/report.py --pairs results 1,4,8,16
python3 bench/report.py --pairs results/runners/neoverse-n2 4
python3 bench/report.py --pairs results/runners/epyc-9v74 4
python3 bench/report.py --pairs results/runners/epyc-7763 4
python3 bench/report.py --pairs results/runners/apple-m1 3
```

`--pairs` takes the latest step present for each weight format in the selected rows. `jobs` counts contributing jobs; `abacus_only` and `llama_only` count unmatched rows. On the EPYC 7763, for example, 40 Q8_0 observations yield **35 pairs from seven jobs** for step 20. A `null` ratio means no pair.

`abacus_check: verified` means a matching check recorded a pass **and** its prompt diagnostics meet the checker’s limits on both paths. For float32 and bfloat16, every greedy token must match and each maximum logit error must be ≤ 0.002. For quantized weights, the [agreement and KL limits](#models) apply to the means across prompts. Missing checks are `unchecked`; a matching failure or contradictory pass stops the report.

Replay checks the recorded numbers, not the original logits or tokenizer outputs. The four prompts have distinct lengths (25, 27, 23 and 219 tokens, in order). The historical checks used 32 positions per prompt and folded the tokenizer verdict into the pass flag. New checks must also record the source prompt fingerprints, continuation lengths and tokenizer verdict. The saved runs identify configurations by step, tree and flags, not by model or individual job. New runs also record the model name and collection ID. Keep each model and machine in its own results directory.

### Collect new measurements

```sh
uv run tools/reference.py models/Qwen3-0.6B ref    # transformers reference, once
uv run bench/run.py --threads 1,4,8 --reps 5 --out .cache/my-run
```

Run `make model` first and choose a new or empty `--out` directory. The runner checks each engine build before timing it, builds a pinned llama.cpp and converts the model to Q8_0 and Q4_0. It randomizes each repetition and builds the table and chart from `raw.jsonl`. The scalar step runs only when you request one thread. `--skip-check` skips the reference check and marks measurements `unchecked`.

For another model, set `--model-dir`, `--model` and `--ref` together, for example `--model-dir models/Qwen3-4B --model Qwen3-4B.bin --ref ref-Qwen3-4B`. The directory name must match the reference’s model name, and `config.json` must match the abacus file’s dimensions even with `--skip-check`. Matching names and shapes cannot prove identical weights. Use a fresh `--gguf-dir` if you replace a checkpoint under the same name.

abacus is MIT-licensed, and the model weights are Qwen's, under Apache-2.0.
