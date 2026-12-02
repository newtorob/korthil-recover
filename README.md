# korthil-recover

Open-source (MIT), zero-dependency SHA-256 recovery binary and empirical benchmark ledgers for [Korthil](https://korthil.com).

## Why This Repo Is MIT Open Source

Korthil follows an open-core model:

- **Zero lock-in recovery (this repository, MIT):** `korthil-recover` is a ~47 KB Linux / ~53 KB macOS C++20 binary linking strictly against OS runtime libraries (`libc++`/`libstdc++` and `libc` only). Any standalone or fine-tune lineage `.korthil` archive can be restored bit-for-bit back to its original Hugging Face `.safetensors` SHA-256 hash forever, even completely offline with `PATH=""`, without Korthil servers, accounts, or licenses.
- **Korthil GPU Engine (proprietary, early access at [korthil.com](https://korthil.com)):** Fused Apple Metal 3 and NVIDIA CUDA execution kernels (`SP-WIN3 v2`, `KV25 v3.1`), zero-ABI drop-in PyTorch CUDA integration (`libkorthil_cuda.so` + `compress_model_in_place`), GPU-parallel `CKV6 v2` KV prefix-cache codec, and multi-threaded `korthil-pack` standalone and fine-tune lineage encoders.

---

## Build and Verify Locally

Requires only standard Apple Clang (macOS) or GCC (Linux) with C++20 support. Zero third-party libraries or `pip` packages.

```bash
make test
```

`make test` builds the stripped release binary (`bin/korthil-recover`) and an ASan/UBSan sanitizer build (`bin/korthil-recover-sanitize`), verifies OS-only dynamic linkage (`otool -L` on macOS, `ldd` on Linux), and recovers both included test vectors under `PATH=""`:
- `test_vectors/standalone.korthil` (exercises `SP-WIN3 v2` 256/128/64/32 chunk tails, sparse escapes, and IEEE-754 edge bit patterns including `-0.0`, `Inf`, `-Inf`, `qNaN`, and subnormals)
- `test_vectors/lineage.korthil` (exercises `--base` fine-tune lineage recovery against `test_vectors/base.safetensors`)

### Usage on Real Checkpoints

```bash
# Restore a standalone BF16 checkpoint archive
PATH="" ./bin/korthil-recover recover model.korthil restored.safetensors
sha256sum restored.safetensors

# Restore a fine-tune lineage archive relative to its base checkpoint
PATH="" ./bin/korthil-recover recover --base base.safetensors finetune_lineage.korthil restored_ft.safetensors
sha256sum restored_ft.safetensors
```

---

## Measured Korthil Engine Benchmarks (`benchmarks/`)

Raw JSON outputs captured on NVIDIA H100 80GB HBM3 SXM5 (`sm_90`, `3,350 GB/s` bus), NVIDIA RTX 2080 Ti (Ubuntu 22.04 x86_64, `sm_75`, `616 GB/s` bus), and Apple M2 Pro (16 GiB unified memory, `200 GB/s` bus):

| Workload | Hardware | Size / Memory | Speed / Throughput | Proof | Ledger |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Llama-3-70B gate_up_proj`** (`57344x8192`, `SP-WIN3 v3` vs cuBLASLt) | **NVIDIA H100 80GB HBM3 (`sm_90`)** | **`939.5 -> 673.1 MB` (`-28.36%` HBM)** | **`3,473.3 GB/s` eff (`1.291x` vs cuBLASLt `2,690 GB/s`, above `3,350 GB/s` bus at `B=1..8`; `1.20x` at `B=16`, `1.10x` at `B=32`)** | `11/11` bit-exact unpack, `0` spills, **`cos=1.0`, `0.0` max diff** | `benchmarks/h100_tc_benchmark.json` |
| **`Llama-3-70B TP1` / `Qwen2.5-7B` / `Llama-3-8B`** (full layer blocks) | **NVIDIA H100 80GB HBM3 (`sm_90`)** | **`-28.36%` HBM** (`1,711 -> 1,226 MB` on 70B) | **`3,122.9 GB/s` (`1.19x` at `B=4`, `1.10x` at `B=16`, `1.01x` at `B=32` on 70B); `1.18x` on Qwen-7B (`B=1..16`); `1.06x` on Llama-8B (`B=1..8`)** | `HMMA.16816.F32.BF16` SASS, `0` spills, `cos>=0.999996` | `benchmarks/h100_tc_benchmark.json` |
| **`Amazon-FMR/Ergo-bf16`** (1.1T MoE, real Layer 0 + 256-expert Layer 30) | **NVIDIA H100 80GB HBM3 (`sm_90`)** | **`34.93 -> 25.70 GB` (`-26.45%`, `11.77 bpw`)**; Layer 0 **`-27.83%`** (projects **`-586 GB`** on `2.22 TB` 1.1T model) | Stacked 8 active MoE experts: **`3,170.3 GB/s` (`1.352x` vs cuBLASLt, beats cuBLAS `B=1..32`, `1.14x` at `B=32`)**; Layer 0: **`1.13x`** (`B=1..8`); `Ergo-dspark` `lm_head`: **`1.35x`** (`B=1..16`) | **`521/521` matrices bit-exact**, **`cos=1.0`, `0.0` max diff** | `benchmarks/h100_ergo_1p1t_benchmark.json` |
| **`Qwen/Qwen2.5-32B-Instruct`** (live 64-layer HF model + OOM-vs-Fits) | **NVIDIA H100 80GB HBM3 (`sm_90`)** | **`65.53 -> 49.19 GB` (`-16.34 GB` live HBM freed, `-26.03%` linears)** in `3.01s` | **`B=32 x 3,072` (`98,304` KV tokens): raw BF16 `CUDA OOM`, Korthil fits (`77.45 GB` peak, CUDA Graph) at `141.8 tok/s`**; `B=1..8` `0.96x to 0.98x` | **`449/449` bit-exact**, **`64/64` exact tokens** (`cos=0.999958`) | `benchmarks/h100_hf_qwen32b_benchmark.json` |
| **`Qwen2.5-7B` Fine-Tune Lineage** (4 shards, `Base -> Instruct`) | Ubuntu x86_64 CPU | **`15.23 -> 4.73 GB` (`-68.95%`, `4.97 bpw`)** | **`182.0 s` `lineage-dir` pack / `40.4 s` `recover-dir` (`0.38 GB/s`, `8.03x` vs 1 thread)** (`zstd --patch-from` errors >2 GB; `zstd -19` `3.06 GB` vs `1.22 GB` on shard 1) | **`4/4` shards SHA-256 exact** (also verified with `47 KB` `PATH="" korthil-recover --base`) | `benchmarks/lineage_qwen25_7b.json`, `benchmarks/lineage_qwen25_7b_mt.json` |
| **PyTorch CUDA `transformers` Drop-In** (`DeepSeek-R1-1.5B`) | RTX 2080 Ti CUDA (`PyTorch 2.12`) | **`3,556 -> 2,685 MB` (`-871 MB` VRAM, `-29.0%` linears)** | **`95.0 -> 100.7 tok/s` (`1.06x` stock `model.generate()`)** | `197/197` GPU bit-exact, **`64/64` exact tokens** (`0.0` max logit diff) | `benchmarks/pytorch_cuda_rtx2080ti.json` |
| **Live OOM vs. Fits Losslessly** (`Granite-3.2-2B-Instruct`, `4.59 GB` free) | RTX 2080 Ti CUDA (`PyTorch 2.12`) | **Raw `5.07 GB` -> `CUDA OOM`**; Korthil **`3.71 GB` (`-26.9%`)** | **`63.0 tok/s` live generation** (`5.62s` pack) | `280/280` layers GPU bit-exact unpack | `benchmarks/oom_vs_fits_granite2b_rtx2080ti.json` |
| `DeepSeek-R1-1.5B` Batched CUDA GEMM (`B=1, 2, 4, 8`) | RTX 2080 Ti CUDA (`sm_75`) | `3,554 -> 2,525 MB` (`-28.9%`) | **`630.1 GB/s` (`1.19x` at `B=1`)**, **`560.3 GB/s` (`1.05x` at `B=2`)**, `0.82x`/`0.97x` (`B=4,8`) | Bit-exact unpack, `cos=1.0` | `benchmarks/pytorch_cuda_rtx2080ti.json` |
| `Qwen3-0.6B` CUDA GEMV / Batched GEMM | RTX 2080 Ti CUDA (`sm_75`) | `1,503 -> 1,073 MB` (`-28.6%`) | **`584.5 GB/s` (`1.17x` single)**, **`506.5 GB/s` (`1.03x` at `B=2`)** | Bit-exact unpack, `cos=1.0` | `benchmarks/cuda_rtx2080ti_benchmarks.json` |
| `CKV6 v2` KV decode (`SmolLM2` 2K) | RTX 2080 Ti CUDA (`sm_75`) | `83.9 -> 50.3 MB` (`-40.1%`) | **`13.74 GB/s`** (`19,840` parallel rANS threads) | GPU SHA-256 exact | `benchmarks/cuda_rtx2080ti_benchmarks.json` |
| `DeepSeek-R1-1.5B` 4K / 16K / 32K | Apple M2 Pro Metal 3 | `-1.05 GB` (4K) / `-1.27 GB` (32K) | **`1.22x` at 4K (`200.5 GB/s`)**, **`1.10x` at 16K**, `0.98x` at 32K | `0` token diffs | `benchmarks/metal3_m2pro_gqa_sweep.json` |
| `Qwen3-0.6B` 4K / 16K / 32K | Apple M2 Pro Metal 3 | `-530 MB` (4K) / **`-1.38 GB` (32K)** | **`1.15x` (4K), `1.10x` (16K), `1.14x` (32K)** | `0` token diffs | `benchmarks/metal3_m2pro_gqa_sweep.json` |
| Prefix-cache resume (`2,048t` doc) | Apple M2 Pro Metal 3 | `83.9 -> 54.4 MB` (`-35.2%` vs Zstd `24.8%`) | **`11.2 ms` GPU restore (`41.4x` TTFT)** | SHA-256 exact, `0` diffs | `benchmarks/prefix_cache_demo_smollm2_2k.json` |
| Cross-OS recovery test | macOS ARM64 -> Linux x86_64 | `47 KB` Linux ELF (`libstdc++`, `libc`) | `PATH="" ./bin/korthil-recover` | Exact SHA-256 `e6bffe74...` | `benchmarks/cuda_rtx2080ti_benchmarks.json` |

---

## Commercial / Early Access

To evaluate the closed-source Korthil GPU engine (`korthil-pack`, Metal 3, CUDA, PyTorch `libkorthil_cuda.so`, and `CKV6 v2` prefix-cache codecs) for inference serving or enterprise checkpoint fleets, email **[hello@korthil.com](mailto:hello@korthil.com?subject=Korthil%20Engine%20Early%20Access)** or visit **[korthil.com](https://korthil.com)**.
