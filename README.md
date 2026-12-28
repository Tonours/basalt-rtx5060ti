<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt" width="480"></picture></p>

> [!IMPORTANT]
> **This repository (`Tonours/basalt-rtx5060ti`) is a fork of [jesdga95/basalt](https://github.com/jesdga95/basalt)** (MIT License, Copyright © Jesús Gulfo and contributors).
>
> All core engine architecture, Blackwell kernels, model formats, and upstream documentation originate from **[jesdga95/basalt](https://github.com/jesdga95/basalt)** ([basaltllm.com](https://basaltllm.com)). This fork maintains tuned source branches, Linux OS tuning, reproducible configs, and verified A/B benchmarks for running flagship dense and hybrid-MoE models on a **single 16 GB NVIDIA RTX 5060 Ti (Blackwell `sm_120a`) + AMD Ryzen 7 5700X (Zen 3) + 64 GB DDR4** workstation.

---

## At a Glance — Benchmarked Models & Branches

All measurements below were captured on the **same single-GPU RTX 5060 Ti 16 GB (180 W)** desktop rig with `basalt-bench --seed 42` and verified against parity test suites.

| Model | Type & Residency | Fork Branch | Pack / Quant | `pp16384` | `pp32768` | `pp65536` | `tg conv` | `tg prose` | `tg struct` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| **Muse Glimmer 1.5 30B** | Dense (100% VRAM, `~14.0 GiB`) | [`glimmer-opt-v16`](https://github.com/Tonours/basalt-rtx5060ti/tree/glimmer-opt-v16) | `STQ-3.00-Attn3.50-Dft2.50` (`nvfp4` KV `262K × 2`) | **4,993 t/s** | **4,797 t/s** | **4,405 t/s** | **151.1 t/s** *(325 t/s live coding)* | **118.0 t/s** | **712.0 t/s** |
| **Mistral 5 Nano 95B-A7B** | MoE (GPU + RAM hybrid, `0%` SSD) | [`nano-opt21`](https://github.com/Tonours/basalt-rtx5060ti/tree/nano-opt21) | `MXFP4-MtpSTQ250` (`nvfp4` KV `262K × 1`) | **4,297 t/s** | **6,134 t/s** *(6,505 w/ `mr=2`)* | **6,065 t/s** | **107.9 t/s** *(116 t/s live coding)* | **119.0 t/s** | **443.6 t/s** |
| **Qwen4-35B-A3B** | MoE (GPU + RAM hybrid, `0%` SSD) | [`main`](https://github.com/Tonours/basalt-rtx5060ti/tree/main) (`f616ea7a65`) | `NVFP4` + DFlash2 (`nvfp4` KV `262K`) | **11,877 t/s** | **12,546 t/s** | **12,429 t/s** | **323.5 t/s** | **212.9 t/s** | **790.9 t/s** |

Ready-to-use configs, expert profiles, systemd units, OS tuning files, and Docker build scripts live in **[`recipes/rtx-5060ti-16gb/`](recipes/rtx-5060ti-16gb/README.md)**.

---

## Reference PC & OS Configuration

Every benchmark in this repository was measured on the following single-GPU desktop workstation:

| Component | Exact Specification | Tuning / Notes |
|---|---|---|
| **GPU** | NVIDIA GeForce **RTX 5060 Ti 16 GB** (`GB206`, Blackwell `sm_120a`, 36 SMs, 448 GB/s GDDR7) | **180 W** power limit, PCIe 4.0 x8, **`+350 MHz` core / `+6000 MHz` GDDR7** (ECC-verified clean) |
| **CPU** | AMD **Ryzen 7 5700X** (8C / 16T, Zen 3, AVX2 + FMA, no AVX-512) | `performance` governor; binaries compiled with `-march=znver3 -mtune=znver3` |
| **Motherboard** | ASUS **ROG STRIX B550-I GAMING** (Mini-ITX, single PCIe 4.0 x16 slot) | PCIe ASPM forced to `performance` (prevents Gen1 downclocking between turns) |
| **System RAM** | **64 GB DDR4** (~62 GiB usable) | Holds the 47.1 GiB RAM expert tier for Mistral 5 Nano and 39.9 GiB for Qwen4 (`0%` SSD spill) |
| **Storage & FS** | WD Blue SN550 1 TB NVMe (`WDC WDS100T2B0C-00PXH0`) on **Btrfs** | `chattr +C` (NOCOW / no zstd compression) on model & cache directories; `read_ahead_kb=1024` |
| **OS & Kernel** | **Omarchy Linux** (Arch-based), kernel **`7.3.8-4-omarchy`** | `nvidia-persistenced` enabled, THP `defrag=defer+madvise` |
| **Driver & CUDA** | NVIDIA Driver **`620.85.02`**, CUDA Toolkit **`13.4.92`** (`basalt-builder:cu13.4`) | Zero-copy pinned host transfers, CUDA graphs enabled |

### Persistent OS Optimizations Included in `recipes/rtx-5060ti-16gb/os/`

- **PCIe ASPM & THP** ([`99-basalt-os-opt.conf`](recipes/rtx-5060ti-16gb/os/99-basalt-os-opt.conf) → `/etc/tmpfiles.d/99-basalt-os-opt.conf`): forces `pcie_aspm=performance` and `transparent_hugepage/defrag=defer+madvise`.
- **NVMe Read-Ahead** ([`99-nvme-readahead.rules`](recipes/rtx-5060ti-16gb/os/99-nvme-readahead.rules) → `/etc/udev/rules.d/99-nvme-readahead.rules`): raises `nvme*` `read_ahead_kb` from `128` to `1024` for faster cold model & disk conversation-cache loads.
- **Btrfs NOCOW**: `chattr +C ~/basalt/models ~/.cache/basalt` removes copy-on-write fragmentation and zstd CPU overhead on multi-gigabyte sequential weight reads.
- **NVIDIA Persistence Daemon**: `sudo systemctl enable --now nvidia-persistenced` keeps the GPU initialized between restarts.
- **Systemd Service Priority**: `CPUWeight=300`, `IOWeight=300`, `LimitMEMLOCK=infinity` ([`basalt-glimmer.service`](recipes/rtx-5060ti-16gb/systemd/basalt-glimmer.service), [`basalt-nano.service`](recipes/rtx-5060ti-16gb/systemd/basalt-nano.service)).
- **Huge-page allocator (`GLIBC_TUNABLES=glibc.malloc.hugetlb=1`)**: enabled **ONLY for Muse Glimmer 1.5** (`~2.6 GiB` active `AnonHugePages`). **Explicitly disabled for Mistral 5 Nano** — on a 43+ GiB RAM expert allocation it triggers severe kernel THP compaction stalls (`69 s` load vs `23 s` without it).

---

## Detailed Benchmarks by Model

All synthetic numbers come from `basalt-bench --seed 42` at 180 W on the reference rig above.

### 1. Muse Glimmer 1.5 30B (Dense, 100% VRAM) — Branch [`glimmer-opt-v16`](https://github.com/Tonours/basalt-rtx5060ti/tree/glimmer-opt-v16)

- **Pack**: `Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50-Dft2.50.basalt` (`13.86 GiB` on disk, `11.5 GiB` weights loaded, `~14.0 GiB` total VRAM with `262K × 2` `nvfp4` KV + STQ-2.50 DFlash2 drafter + dynamic vision).
- **Key branch optimizations**: `sm_120a` + `-march=znver3`; **48-key / 4-stage / 12-warp FP16 SWA prefill** on all 39 local layers; **W4A4 (`mxf4nvf4`)** STQ prompt path; NVFP4-key attention; row-split STQ products; 1-bit verify head; STQ-2.50 DFlash2 factored head; sorted 64-candidate split sampler (`#4323`); winning draft-tree retention (`fb960fa5e`); superseded park eviction (`#5072`); tool-calling fixes (`e324fdc3f`, `a3dbee2c2`).
- **Parity verified**: `museglimmer_attn_parity`, `sampler_parity`, `spec_tests` — **PASS**.

#### Synthetic (`basalt-bench --seed 42`)

| Engine & Pack | KV / Slots | `pp16384` | `pp32768` | `pp65536` | `tg conv` | `tg prose` | `tg struct` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`glimmer-opt-v16` + Stock `STQ-3.00-Attn3.50-Dft2.50`** *(prod)* | `nvfp4`, `262K × 2` | **4,993 t/s** | **4,797 t/s** | **4,405 t/s** | **151.1 t/s** (`18.9%`) | **118.0 t/s** (`13.4%`) | **712.0 t/s** |
| `glimmer-opt-v14` + Stock `STQ-3.00-Attn3.50-Dft2.50` | `nvfp4`, `262K × 2` | 4,976 t/s | 4,779 t/s | 4,390 t/s | 151.9 t/s | 114.5 t/s | 712.9 t/s |
| `glimmer-opt-v14` + Unbound `STQ-3.00-Attn3.50-Dft2.50` | `nvfp4`, `262K × 2` | 4,955 t/s | 4,755 t/s | 4,373 t/s | 143.3 t/s (`17.8%`) | 102.2 t/s (`10.8%`) | 709.9 t/s |
| Nest-LLM `1e0c0b6` + `STQ-3.50-Attn4.00` (official `nvfp25_mix`) | `int8`, `262K × 1` | 2,033 t/s | 1,921 t/s | 1,719 t/s | 108.1 t/s (`21.0%`) | 78.9 t/s (`13.6%`) | 507.3 t/s |
| Nest-LLM `1e0c0b6` + `STQ-3.50-Attn4.00` (`TREE_NODES=32`) | `nvfp4`, `262K × 1` | 1,979 t/s | 1,873 t/s | 1,680 t/s | 78.9 t/s (`10.8%`) | 54.6 t/s (`6.5%`) | 414.6 t/s |

> **Why `glimmer-opt-v16` is 2.46× faster in prefill and +40–50% faster in decode than Nest-LLM on the RTX 5060 Ti**: `glimmer-opt-v16` executes STQ prefill on Blackwell FP4 Tensor Cores (**W4A4 `mxf4nvf4`**) with 48-key FP16 SWA attention, whereas Nest-LLM runs STQ prefill in MXFP8 (half the Tensor Core throughput) and reads +17% more weight bytes per token at 3.50 bpw.

#### Real-World Agentic Coding Telemetry (Live HTTP Server)

Measured across end-to-end 3D WebGL + fullstack TypeScript/SQLite coding benchmarks (`262K × 2`, `thinking-loop-tokens: 32`):

| Build & Reasoning Mode | Agent Turns / Generated Tokens | Weighted Avg `tg` | Median `tg` (≥30 tok) | Peak `tg` | DFlash2 `acc` / `dl` | KV Cache Hit | Thinking Loops / Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unbound `v14` (`thinking=low`) | 167 req / 57,470 tok | 290.3 t/s | 269.9 t/s | 573.6 t/s | 51.4% (`dl=8.2`) | 93.6% | 0 / 0 |
| **Stock `v16` (`thinking=low`)** | 224 req / 63,872 tok | **325.5 t/s** *(+12.1%)* | **313.0 t/s** *(+16.0%)* | **633.5 t/s** | **58.7% (`dl=9.2`)** | 95.7% | **0 / 0** |
| **Stock `v16` (`thinking=xhigh`)** | 436 req / 319,045 tok | **243.6 t/s** | **279.5 t/s** | 589.4 t/s | 51.1% (`dl=8.3`) | **96.8%** | **0 / 0** |

---

### 2. Mistral 5 Nano 95B-A7B (MoE, GPU + RAM Hybrid) — Branch [`nano-opt21`](https://github.com/Tonours/basalt-rtx5060ti/tree/nano-opt21)

- **Pack**: `Mistral-5-Nano-Preview-MXFP4-MtpSTQ250.basalt` (`51.4 GiB` loaded: `4.3 GiB` VRAM / 2,639 GPU experts + `47.1 GiB` RAM / 12,209 RAM experts, `0%` SSD spill) + [`profiles/mtp-weighted.prof`](recipes/rtx-5060ti-16gb/profiles/mtp-weighted.prof).
- **Key branch optimizations**: `sm_120a` + `-march=znver3`; per-layer mixed **STQ-PAIR1 2.50 bpw MTP** + 16-lane AVX2 PAIR1 CPU kernel; **97 MiB 1-bit Hadamard verify head**; `sparse_down` unlocked; short prompt folding; **PDL gate-norm output projection overlap (`32c94d56b`)**; sorted 64-candidate split sampler (`76a4ed014`); in-place batch logits & sync elimination (`3a69860b3`); 16-warp packed MXFP8 + `float4` `gdp_conv_prep_segs` (`2c766dbe8`).
- **Parity verified**: `sampler_parity`, `mmvq_mx_parity`, `mistral5_kernels_parity` — **PASS**.

#### Synthetic (`basalt-bench --seed 42`)

| Engine, Pack & Flags | `pp16384` | `pp32768` | `pp65536` | `tg conv` | `tg prose` | `tg struct` |
|---|---:|---:|---:|---:|---:|---:|
| `nano-opt19` prod baseline *(avg of 3 runs: `mr=2, s=4, r=256`)* | 4,209 t/s | 6,451 t/s | 5,396 t/s | 100.1 t/s | 113.6 t/s | 354.9 t/s |
| `nano-opt21` code-only *(identical flags: `mr=2, s=4, r=256`)* | 4,289 t/s | **6,505 t/s** | 5,445 t/s | 106.2 t/s *(+6.1%)* | 119.7 t/s *(+5.4%)* | 383.2 t/s *(+8.0%)* |
| `nano-opt21` 2-slot tuned (`mr=2, s=6, r=128`) | **4,301 t/s** | 6,499 t/s | 5,447 t/s | **108.7 t/s** *(+8.6%)* | **120.3 t/s** *(+5.9%)* | 389.8 t/s *(+9.8%)* |
| **`nano-opt21` deployed (`mr=1, s=6, r=128`)** *(prod)* | 4,297 t/s | 6,134 t/s | **6,065 t/s** *(+12.4%)* | 107.9 t/s *(+7.8%)* | 119.0 t/s *(+4.8%)* | **443.6 t/s** *(+25.0%)* |
| *Ref: Nest-LLM `Zipf3-v2 27.5 GiB` (`s=6, r=192`)* | *2,662 t/s* | *2,746 t/s* | *2,726 t/s* | *119.1 t/s* | *122.3 t/s* | *391.0 t/s* |
| *Ref: Nest-LLM Stock `EXL3 3.12 bpw` (`NVFP3=all, s=6, r=192`)* | *2,185 t/s* | *2,182 t/s* | *2,170 t/s* | *137.8 t/s* | *135.1 t/s* | *443.0 t/s* |

- **Live HTTP verification (`nano-opt21`)**: cold load **`26.3 s`** (`cuda0=4.3 GiB`, `ram=47.1 GiB`, `0%` SSD/PCIe spill), Python coding prompt at **`115.8 t/s`** (`acc=75%`, `dl=3.1`, `hit=65.2%`, `ttft=0.3 s`).
- **Trade-off vs EXL3**: Basalt `MXFP4-MtpSTQ250` (`nano-opt21`) achieves **2× to 2.5× faster prefill** (`4,300–6,500 t/s` vs `2,185 t/s`) by running MXFP4 natively on Blackwell FP4 Tensor Cores, while matching EXL3 on structured generation (`443.6 t/s`).

---

### 3. Qwen4-35B-A3B (MoE, GPU + RAM Hybrid) — Branch [`main`](https://github.com/Tonours/basalt-rtx5060ti/tree/main) (`f616ea7a65`)

- **Pack**: `Qwen4-35B-A3B-NVFP4.basalt` (`39.9 GiB` loaded in `15 s`, engine ready in `23 s`, `262K` `nvfp4` KV cache, DFlash2 `spec=16`, AVX2 CPU experts on Ryzen 7 5700X).

#### Synthetic (`basalt-bench --seed 42`, 180 W)

| Test | Throughput | Accept % | Draft Len |
|---|---:|---:|---:|
| `pp16384` | **11,877 t/s** *(10,555 wall)* | — | — |
| `pp32768` | **12,546 t/s** *(11,703 wall)* | — | — |
| `pp65536` | **12,429 t/s** *(11,942 wall)* | — | — |
| `tg conv` | **323.5 t/s** | 70.6% | 3.60 |
| `tg prose` | **212.9 t/s** | 48.8% | 2.13 |
| `tg struct` | **790.9 t/s** | 99.4% | 14.95 |
| `tg grammar` | **257.1 t/s** | 69.0% | 2.77 |

---

## What Worked vs What Regressed on RTX 5060 Ti 16 GB + Zen 3

- **Worked**:
  - Compiling with `-DCMAKE_CUDA_ARCHITECTURES=120a` and `-march=znver3 -mtune=znver3`, plus upstream `mistral5` kernel backports (`+6–8%` on identical Nano flags).
  - `--max-running 1 --spec 6 --vram-reserve-mib 128` on Mistral 5 Nano (unlocks `kSoloRows` wide verify window + gives extra VRAM to hot experts → **`+25.0%` `tg struct`**, **`+12.4%` `pp65536`**).
  - `GLIBC_TUNABLES=glibc.malloc.hugetlb=1` on Glimmer (`~2.6 GiB` `AnonHugePages`), `pcie_aspm=performance`, Btrfs `chattr +C`, NVMe `read_ahead_kb=1024`.
- **Regressed (avoid)**:
  - `GLIBC_TUNABLES=glibc.malloc.hugetlb=1` on Mistral 5 Nano (`43+ GiB` RAM triggers severe kernel THP compaction stalls: `69 s` load vs `23 s`).
  - `--pool-workers 14` or `16` on Ryzen 7 5700X (SMT L1/L2 cache thrashing drops `tg` by `-10%` to `-18%`; default `8` physical cores is fastest).
  - `--draft-vocab 16384` on Mistral 5 Nano (`-3.6%` on `tg struct`).

---

## Quick Start

### 1. Build from Source (Blackwell `sm_120a` + Zen 3)

Requires CUDA 13+, CMake 3.24+, Ninja, and GCC 13+ (or use [`recipes/rtx-5060ti-16gb/scripts/build-docker.sh`](recipes/rtx-5060ti-16gb/scripts/build-docker.sh) with `basalt-builder:cu13.4`). Replace `znver3` with `native` on other CPUs.

```bash
# Muse Glimmer 1.5 30B (glimmer-opt-v16)
git clone -b glimmer-opt-v16 https://github.com/Tonours/basalt-rtx5060ti.git basalt-glimmer-v16
cd basalt-glimmer-v16
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASALT_BUILD_BENCH=ON \
  -DBASALT_MODELS=museglimmer -DCMAKE_CUDA_ARCHITECTURES=120a \
  -DCMAKE_CXX_FLAGS="-O3 -DNDEBUG -march=znver3 -mtune=znver3"
cmake --build build -j 14 --target basalt basalt-bench

# Mistral 5 Nano 95B-A7B (nano-opt21)
git clone -b nano-opt21 https://github.com/Tonours/basalt-rtx5060ti.git basalt-nano-opt21
cd basalt-nano-opt21
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASALT_BUILD_BENCH=ON \
  -DBASALT_MODELS=mistral5 -DCMAKE_CUDA_ARCHITECTURES=120a \
  -DCMAKE_CXX_FLAGS="-O3 -DNDEBUG -march=znver3 -mtune=znver3"
cmake --build build -j 14 --target basalt basalt-bench

# Qwen4-35B-A3B & all upstream models (main)
git clone https://github.com/Tonours/basalt-rtx5060ti.git basalt-main
cd basalt-main
cmake --workflow --preset release
```

### 2. Apply Recipes, Systemd Units & OS Tuning

```bash
# OS tuning (requires sudo)
sudo cp recipes/rtx-5060ti-16gb/os/99-basalt-os-opt.conf /etc/tmpfiles.d/
sudo cp recipes/rtx-5060ti-16gb/os/99-nvme-readahead.rules /etc/udev/rules.d/
sudo systemd-tmpfiles --create /etc/tmpfiles.d/99-basalt-os-opt.conf
sudo udevadm control --reload-rules && sudo udevadm trigger --subsystem-match=block
sudo systemctl enable --now nvidia-persistenced

# Btrfs NOCOW (skip on ext4/xfs)
mkdir -p ~/basalt/models ~/basalt/profiles ~/.cache/basalt
chattr +C ~/basalt/models ~/.cache/basalt

# Install sanitized configs, Nano expert profile, and systemd user services
cp recipes/rtx-5060ti-16gb/configs/*.json ~/basalt/
cp recipes/rtx-5060ti-16gb/profiles/mtp-weighted.prof ~/basalt/profiles/
mkdir -p ~/.config/systemd/user
cp recipes/rtx-5060ti-16gb/systemd/*.service ~/.config/systemd/user/
systemctl --user daemon-reload
```

### 3. Model Weights (Hosted on Hugging Face)

Multi-gigabyte `.basalt` model packs are not stored in GitHub:
- **Muse Glimmer 1.5 30B STQ**: [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) / [`florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt`](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt)
- **Mistral 5 Nano 95B-A7B**: [`jesdga/Mistral-5-Nano-Basalt`](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt)
- **Qwen4-35B-A3B**: [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt)

---

## Upstream Basalt Documentation

Because this repository is a fork of **[jesdga95/basalt](https://github.com/jesdga95/basalt)**, the full upstream documentation is preserved under [`docs/`](docs/):

- [Installation Guide](docs/install.md) · [Building from Source](docs/building.md) · [Supported Platforms](docs/platforms.md) · [Arm64 / DGX Spark](docs/arm64.md)
- [Running & Serving](docs/running.md) · [OpenAI & Anthropic APIs](docs/api.md) · [Memory Sizing & Metrics](docs/metrics.md) · [Multi-GPU Placement](docs/configuration/gpus.md)
- [Model Guides](docs/models/) · [Basalt File Format](docs/model-file.md)

---

## Upstream Credits & License

- **Upstream Project**: **[jesdga95/basalt](https://github.com/jesdga95/basalt)** — created and maintained by **Jesús Gulfo** and contributors ([basaltllm.com](https://basaltllm.com) · [Discord](https://discord.gg/HMakYWw9G6)).
- If you find Basalt useful, consider supporting the upstream author: [GitHub Sponsors](https://github.com/sponsors/jesdga95) · [Ko-fi](https://ko-fi.com/jesdga) · [PayPal](https://paypal.me/jesdga).
- **License**: Released under the **[MIT License](LICENSE)**, matching upstream.
