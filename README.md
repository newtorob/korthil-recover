# korthil-recover

Open-source (MIT), zero-dependency SHA-256 recovery binary and empirical benchmark ledgers for [Korthil](https://korthil.com).

## Why This Repo Is MIT Open Source

Korthil follows an open-core model:

- **Zero lock-in recovery (this repository, MIT):** `korthil-recover` is a ~47 KB Linux / ~53 KB macOS C++20 binary linking strictly against OS runtime libraries (`libc++`/`libstdc++` and `libc` only). Any standalone or fine-tune lineage `.korthil` archive can be restored bit-for-bit back to its original Hugging Face `.safetensors` SHA-256 hash forever, even completely offline with `PATH=""`, without Korthil servers, accounts, or licenses.
- **Korthil GPU Engine (proprietary, early access at [korthil.com](https://korthil.com)):** Fused Apple Metal 3 and NVIDIA CUDA execution kernels (`SP-WIN3 v2`, `KV25 v3.1`), drop-in PyTorch CUDA integration (`libkorthil_cuda.so`), GPU-parallel `CKV6 v2` KV prefix-cache codec, and multi-threaded `korthil-pack` standalone and fine-tune lineage encoders.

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

Raw JSON outputs captured on Apple M2 Pro (16 GiB unified memory, 200 GB/s bus) and NVIDIA RTX 2080 Ti (Ubuntu 22.04 x86_64, 11 GiB GDDR6, 616 GB/s bus):

| Workload | Hardware | Size / Memory | Speed / Throughput | Proof | Ledger |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `DeepSeek-R1-1.5B` GEMV | RTX 2080 Ti CUDA | `3,554 -> 2,525 MB` (`-28.9%`) | **`629.8 GB/s`** (`1.20x` raw) | Bit-exact unpack, `cos=1.0` | `benchmarks/cuda_rtx2080ti_benchmarks.json` |
| `Qwen3-0.6B` GEMV | RTX 2080 Ti CUDA | `1,503 -> 1,073 MB` (`-28.6%`) | **`584.5 GB/s`** (`1.17x` raw) | Bit-exact unpack, `cos=1.0` | `benchmarks/cuda_rtx2080ti_benchmarks.json` |
| `CKV6 v2` KV decode (2K) | RTX 2080 Ti CUDA | `83.9 -> 50.3 MB` (`-40.1%`) | **`13.74 GB/s`** (`19,840` threads) | GPU SHA-256 exact | `benchmarks/cuda_rtx2080ti_benchmarks.json` |
| `DeepSeek-R1-1.5B` 4K / 16K | Apple M2 Pro Metal 3 | `-1.05 GB` (4K) / `-1.27 GB` (32K) | **`1.22x` at 4K (`200.5 GB/s`)**, **`1.10x` at 16K** | `0` token diffs | `benchmarks/metal3_m2pro_gqa_sweep.json` |
| `Qwen3-0.6B` 4K / 16K / 32K | Apple M2 Pro Metal 3 | `-530 MB` (4K) / **`-1.38 GB` (32K)** | **`1.15x` (4K), `1.10x` (16K), `1.14x` (32K)** | `0` token diffs | `benchmarks/metal3_m2pro_gqa_sweep.json` |
| Prefix-cache resume (2K doc) | Apple M2 Pro Metal 3 | `83.9 -> 54.4 MB` (`-35.2%` vs Zstd `24.8%`) | **`11.2 ms` GPU restore (`41.4x` TTFT)** | SHA-256 exact, `0` diffs | `benchmarks/prefix_cache_demo_smollm2_2k.json` |
| Cross-OS recovery test | macOS ARM64 -> Linux x86_64 | `47 KB` Linux ELF (`libstdc++`, `libc`) | `PATH="" ./bin/korthil-recover` | Exact SHA-256 `e6bffe74...` | `benchmarks/cuda_rtx2080ti_benchmarks.json` |

---

## Commercial / Early Access

To evaluate the closed-source Korthil GPU engine (`korthil-pack`, Metal 3, CUDA, PyTorch `libkorthil_cuda.so`, and `CKV6 v2` prefix-cache codecs) for inference serving or enterprise checkpoint fleets, visit **[korthil.com](https://korthil.com)**.
