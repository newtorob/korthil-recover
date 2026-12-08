# korthil-recover

Open-source (MIT), zero-dependency SHA-256 recovery binary and empirical benchmark ledgers for [Korthil](https://korthil.com).

## Why This Repo Is MIT Open Source

Korthil follows an open-core model:

- **Zero lock-in recovery (this repository, MIT):** `korthil-recover` is a ~51 KB Linux / ~69 KB macOS C++20 binary linking strictly against OS runtime libraries (`libc++`/`libstdc++` and `libc` only, with built-in hardware SHA-NI and ARMv8 Crypto SHA-256). Any standalone, fine-tune lineage (`FRC v2`), or RLVR checkpoint (`ULP v3`) `.korthil` archive can be restored bit-for-bit back to its original Hugging Face `.safetensors` SHA-256 hash forever, even completely offline with `PATH=""`, without Korthil servers, accounts, or licenses.
- **Korthil GPU Engine (proprietary, early access at [korthil.com](https://korthil.com)):** Fused Hopper `WGMMA-SS` (`Korthil V4-SS`, `ESC16` + single-`PRMT`, `sm_90a`), `SP-WIN3 v3/v2`, GPU-direct full-parameter checkpoint hot-swapping (`Korthil ULP-GPU` dual-mode CUDA rANS), CUDA and Metal 3 active lossless paged KV-cache (`KV25 v3.1/v3.2`), zero-ABI drop-in PyTorch/vLLM CUDA integration (`libkorthil_cuda.so` + `compress_model_in_place` + `patch_model_kv25_attention`), GPU-parallel `CKV6 v2` KV prefix-cache codec, and multi-threaded `korthil-pack` standalone and fine-tune lineage encoders.

---

## Build and Verify Locally

Requires only standard Apple Clang (macOS) or GCC (Linux) with C++20 support. Zero third-party libraries or `pip` packages.

```bash
make test
```

`make test` builds the stripped release binary (`bin/korthil-recover`) and an ASan/UBSan sanitizer build (`bin/korthil-recover-sanitize`), verifies OS-only dynamic linkage (`otool -L` on macOS, `ldd` on Linux), and recovers all three included test vectors under `PATH=""`:
- `test_vectors/standalone.korthil` (exercises `SP-WIN3 v2` 256/128/64/32 chunk tails, sparse escapes, and IEEE-754 edge bit patterns including `-0.0`, `Inf`, `-Inf`, `qNaN`, and subnormals)
- `test_vectors/lineage.korthil` (exercises `--base` fine-tune lineage `FRC v2` recovery against `test_vectors/base.safetensors`)
- `test_vectors/lineage_ulp_v3.korthil` (exercises `--base` striped zero-run signed-ULP `ULP v3` recovery against `test_vectors/base.safetensors`)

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

Raw JSON outputs captured on NVIDIA H100 80GB HBM3 SXM5 (`sm_90a`, `3,350 GB/s` bus), NVIDIA A100-SXM4-80GB (`sm_80`), NVIDIA L40S / L4 (`sm_89`), NVIDIA RTX 2080 Ti (Ubuntu 22.04 x86_64, `sm_75`, `616 GB/s` bus), and Apple M2 Pro (16 GiB unified memory, `200 GB/s` bus):

| Workload | Hardware | Size / Memory | Speed / Throughput | Proof | Ledger |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Qwen/Qwen2.5-72B-Instruct`** (live unmodified **`vLLM 0.7.3` `TP=2`**, `--quantization korthil_bf16`) | **2x NVIDIA H100 80GB HBM3 (`sm_90a`)** | **`67.72 -> 48.42 GiB/GPU` (`-41.5 GB` total HBM freed)** | **Stock `0.90` crashes (`1,344` KV tok, `0.16x` 8K); Korthil `0.90` gets `127,760` KV tok (`15.60x` 8K, `4.68x` vs `0.95` stretch `27,296`)**, **`1.87x`** on `16x5.3K` (`117.1 vs 62.5 tok/s`), **`1.20x`** `B=1` (`33.7 tok/s`), **`1.16x`** `B=8` (`250.9 tok/s`), **`1.004x`** `B=32`, `0.93x` `B=64` | **`0` bit diffs across all 80 layers**, `2/3` chat prompts `64/64` exact | `benchmarks/h100_vllm_qwen72b_2xh100.json` |
| **`Qwen/Qwen3-14B` vs. `DFloat11`** (official `dfloat11==0.5.0` vs Korthil V4-SS) | **NVIDIA H100 80GB HBM3 (`sm_90a`)** | **Korthil `21.83 GB` (`-29.24%` linears)** vs **`DF11` `20.81 GB`** (Raw `29.54 GB`) | **Korthil Graph: `81.8 tok/s` `B=1` (`6.03x` vs `DF11` `13.6`, `1.23x` Raw, `1.18x` Fused)**; eager **`3.09x to 3.72x` vs `DF11`**; beats Raw/Fused `B=1..32` | **`161/161` bit-exact**, **`64/64` exact** (both); `DF11` CUDA Graph invalid (`cos 0.02..0.44`) | `benchmarks/h100_qwen3_14b_vs_dfloat11.json` |
| **Public Wheel Multi-GPU Matrix** (`pip install` 1 fatbin wheel, `70B gate_up` + HotSwap) | **A100-80GB (`sm_80`), L40S (`sm_89`), H100 (`sm_90a`)** | **`-28.75%` HBM** (A100/L40S), **`-29.97%` HBM** (H100) | **L40S:** **`952.7 GB/s`** (beats `864 GB/s` bus, **`1.26x to 1.53x` B=1..32**); **A100:** **`1,940.0 GB/s`** (**`1.13x to 1.19x` B=1..32**); **H100:** **`3,954.6 GB/s`** (**`1.12x to 1.38x` B=1..32**) | **`0/65,536` bit diffs** (Weights, KV25, ULP-GPU) on all 3 GPUs | `benchmarks/wheel_multi_gpu_matrix.json` |
| **12B FLUX.1-schnell BF16 DiT** (`shuttleai/shuttle-3.1-aesthetic`, `1024x1024`, 4-step) | **24 GB NVIDIA L4 (`sm_89`) & H100 (`sm_90a`)** | **L4:** Raw `23.78 GB` -> **`CUDA OOM`**, Korthil **`17.47 GB` (`20.19` peak)**; **H100:** **`-6.97 GB` (`-29.49%` linears)** | **24 GB L4:** fits & generates `1024x1024` pure BF16 in **`8.94 s`**; **H100:** **`1.129 s`** exact unpack vs `1.062 s` raw (`+6.3%`, `1.98 s` pack) | **`502/502` bit-exact**, **`0 / 3,145,728` pixel channel diffs (`PSNR = inf`)** | `benchmarks/flux1_schnell_bf16_benchmark.json` |
| **`Llama-3-70B gate_up_proj`** (`57344x8192`, `Korthil V4-SS` WGMMA vs cuBLASLt) | **NVIDIA H100 80GB HBM3 (`sm_90a`)** | **`939.5 -> 659.7 MB` (`-29.78%` HBM, `11.24 bpw`)** | **`4,061.3 GB/s` eff (`1.35x` B=1, `1.33x` B=2..4 vs `3,054 GB/s` cuBLASLt, >`3,350 GB/s` bus `B=1..16`; `1.23x` B=16, `1.07x` B=32, `0.96x` B=64)** | `11/11` + **`0/65,536` bit diffs**, `0` spills, `HGMMA` SASS, `cos=1.0` | `benchmarks/h100_v4_wgmma_benchmark.json` |
| **`Llama-3-70B TP1` / `TP4` / `8B` / `Qwen-7B`** (full layer blocks, `V4-SS`) | **NVIDIA H100 80GB HBM3 (`sm_90a`)** | **`-29.77%` HBM** (`1,711 -> 1,202 MB` on 70B) | **`3,774.2 GB/s` (`1.34x` B=4, `1.20x` B=16, `1.03x` B=32 on 70B TP1); `1.22x` on TP4; `1.19x` on Llama-8B & Qwen-7B (all win `B=1..16`)** | `HGMMA.64x{8,16,32,64}x16` SASS, `0` spills, `cos>=0.999996` | `benchmarks/h100_v4_wgmma_benchmark.json` |
| **`Amazon-FMR/Ergo-bf16`** (1.1T MoE, real Layer 0 + 256-expert Layer 30, `V4-SS`) | **NVIDIA H100 80GB HBM3 (`sm_90a`)** | **`34.93 -> 24.69 GB` (`-29.33%`, `11.31 bpw`)**; L0 **`-29.55%`**; `Ergo-dspark` **`-28.56%`** (`0` skipped); projects **`-649.9 GB`** off `2.22 TB` | Stacked 8 active MoE experts: **`3,821.6 GB/s` (`1.30x` vs `2,952 GB/s` cuBLASLt, >3.35 TB/s `B=1..16`, wins `B=1..32`)**; L0 Dense: **`3,698.1 GB/s` (`1.35x`)**; `dspark` `lm_head`: **`3,275 GB/s` (`1.28x`, `B=1..32`)** | **`521/521` + `38/38` matrices bit-exact**, **`cos=1.000000`** | `benchmarks/h100_ergo_1p1t_v4_benchmark.json` |
| **`Qwen/Qwen2.5-32B-Instruct`** (live 64-layer HF model, `V4-SS` + fused QKV/MLP) | **NVIDIA H100 80GB HBM3 (`sm_90a`)** | **`65.53 -> 47.24 GB` (`-18.29 GB` live HBM freed, `-29.17%` linears)** in `3.71s` | **CUDA-Graphed `B=1..32` beats BOTH stock HF (`1.24x` B=1 -> `1.04x` B=32) AND fused cuBLASLt (`1.21x` -> `1.04x`, `42.8` vs `35.4` tok/s B=1, `688.9` agg B=32)**; **`32x3,072` (`148.0 tok/s`) & `32x3,584` (`114,688` KV tok, `129.9 tok/s`) fit where raw BF16 crashes (`CUDA OOM`)** | **`257/257` bit-exact**, **`64/64` eager + `16/16` graphed exact tokens** (`1.28x` eager) | `benchmarks/h100_hf_qwen32b_v4_benchmark.json` |
| **`Qwen/Qwen2.5-32B-Instruct`** (live 64-layer **`V4-SS` + CUDA Active `KV25 v3.2`**) | **NVIDIA H100 80GB HBM3 (`sm_90a`)** | **`-18.3 GB` weights + `-10.62 GB` active KV (`-28.49%` to `-28.70%` cold KV, `-28.9 GB` total lossless)** | **Breaks BOTH raw BF16 (`32x3,072`) and `V4-SS`-only (`32x4,096`) OOM walls:** **`32x3,072`** (`68.04 GB`, **`620.5 agg tok/s`**); **`32x4,096` (`131,072` KV tok, `74.18 GB`, `511.0 agg tok/s`)**; **`32x4,608` (`147,456` KV tok, `77.25 GB`, `502.1 agg tok/s`)**; **`1x32,768`** (`56.46 GB`, `25.2 tok/s`) | **`64/64` exact greedy tokens** (`1K` parity, `cos=0.999941`), **`0/65,536` bit diffs**, **`0` Layer-0 KV diffs** | `benchmarks/h100_kv25_qwen32b_benchmark.json` |
| **GPU-Direct 7B Hot-Swapping** (`OLMo-2-7B` RLVR & `Qwen2.5-7B` Base->Instruct, `ULP-GPU`) | **NVIDIA H100 80GB PCIe Gen5 (`54.9 GB/s`)** | **RLVR:** `14.60 GB -> 461.8 MB` (**`-96.84%`**, `31.6x`, `0.506 bpw`); **Qwen:** `15.23 -> 5.69 GB` (**`-62.67%`**, `2.68x`, `5.97 bpw`) | **Mode A:** **`52.10 ms` RLVR (`5.10x` Gen5, `280.2 GB/s` eff)** & **`105.19 ms` Base->Instruct (`2.66x`, `99.2%` PCIe wire rate, `281.6 GB/s` GPU decode hidden)**; **Mode B (`V4-SS` repack):** `803.5 / 823.6 ms` | **`0 / 7,615,616,512` bit diffs**, **`0/65,536` exhaustive**, **`64/64` exact tokens** (Mode A both + OLMo Mode B) | `benchmarks/h100_hotswap_7b_benchmark.json` |
| **`Llama-3-70B` / `Ergo-1.1T` / `Qwen-32B` (Prior `SP-WIN3 v3` Baseline)** | **NVIDIA H100 80GB HBM3 (`sm_90`)** | `-28.36%` (70B) / `-26.45%` (Ergo L30) / `-16.34 GB` (32B) | `3,473.3 GB/s` (`1.29x` 70B) / `3,170.3 GB/s` (`1.35x` Ergo) / `32x3K` fits (`141.8 tok/s`) | `HMMA.16816` SASS, `0` spills, `0.0` max diff | `benchmarks/h100_tc_benchmark.json`, `benchmarks/h100_ergo_1p1t_benchmark.json`, `benchmarks/h100_hf_qwen32b_benchmark.json` |
| **`OLMo-2-1124-7B-Instruct` RLVR Steps** (`step_300->360`, `60->120`, `60->360`, 3 shards, `ULP v3`) | Ubuntu x86_64 (`i7-13700K` 24t, SHA-NI) | **`14.60 GB -> 406.7 MB` (`-97.21%`, `0.446 bpw`, `35.89x`)** late; **`875.9 MB` (`-94.00%`, `0.960 bpw`)** early; **`1,128 MB` (`-92.27%`, `1.237 bpw`)** 300-step | **`6.48s` pack (`2.25 GB/s`, `4.5x` faster & `53.0%` smaller than `XOR+zstd-3` `864.4 MB / 29.25s`; `28.1x` smaller than `zstd-3` `11.43 GB`)** | **`3/3` shards SHA-256 exact** + `51 KB` `PATH="" korthil-recover` exact | `benchmarks/lineage_rlvr_olmo2_v3.json` |
| **`OLMo-2-0425-1B-Instruct` RLVR Steps** (`step_200->400`, `step_2400->2600`, `ULP v3`) | Ubuntu x86_64 (`i7-13700K` 24t, SHA-NI) | **`2.97 GB -> 167.7 MB` (`-94.35%`, `0.903 bpw`, `17.71x`)** early; **`187.7 MB` (`-93.68%`, `1.011 bpw`)** late | **`1.33 to 1.48s` pack (`2.01 to 2.23 GB/s`)**; **`52.3%` smaller & `2.9x` faster than `XOR+zstd-3`** (`351.3 MB`), **`37.4%` smaller & `45x` faster than `XOR+zstd-19`** (`268.0 MB / 67.1s`) | **SHA-256 exact** + `51 KB` `PATH="" korthil-recover` exact | `benchmarks/lineage_rlvr_olmo2_v3.json` |
| **`Qwen2.5-7B` Fine-Tune Lineage** (4 shards, `Base -> Instruct`) | Ubuntu x86_64 CPU | **`15.23 -> 4.73 GB` (`-68.95%`, `4.97 bpw`)** | **`3.22x` lossless (`37.5%` smaller than `XOR+zstd-3` `7.57 GB`)**; `40.4s` 24-thr restore (`v2` ledger) | **`4/4` shards SHA-256 exact** + `51 KB` `PATH="" korthil-recover --base` exact | `benchmarks/lineage_qwen25_7b.json`, `benchmarks/lineage_qwen25_7b_mt.json`, `benchmarks/lineage_rlvr_olmo2_v3.json` |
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

## Self-Serve Evaluation Wheel & Commercial Pilots

Test the compiled multi-arch Korthil CUDA wheel (`sm_75` through `sm_90a`, zero source code exposed, evaluation license) on your own NVIDIA GPU in 60 seconds:

```bash
pip install --extra-index-url https://korthil.com/simple korthil
korthil doctor && korthil bench
```

For 30-day design partner pilots or commercial production licenses (70B/72B `TP=2` vLLM, 1T MoE, RLVR weight-sync, `CKV6 v2`), email **[hello@korthil.com](mailto:hello@korthil.com?subject=Korthil%2030-Day%20Design%20Partner%20Pilot)** or visit **[korthil.com](https://korthil.com)**.
