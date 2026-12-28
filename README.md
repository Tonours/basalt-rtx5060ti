<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png">
    <img src="assets/basalt-lockup-light.png" alt="Basalt" width="460">
  </picture>
</p>

<p align="center">
  <strong>Tuned Basalt fork for a single RTX 5060 Ti 16 GB (Blackwell <code>sm_120a</code>) + Ryzen 7 5700X (Zen 3) + 64 GB RAM</strong><br>
  <a href="https://github.com/jesdga95/basalt">Upstream: jesdga95/basalt</a> ·
  <a href="recipes/rtx-5060ti-16gb/README.md">Recipes & Configs</a> ·
  <a href="LICENSE">MIT License</a>
</p>

> [!IMPORTANT]
> **This repo (`Tonours/basalt-rtx5060ti`) is a fork of [jesdga95/basalt](https://github.com/jesdga95/basalt)** (MIT License, Copyright (c) Jesús Gulfo and contributors).
>
> The inference engine, Blackwell kernels, `.basalt` pack format, and docs in [`docs/`](docs/) all come from upstream. This fork only adds tuned branches, Linux OS setup, ready-to-use configs, and reproducible A/B benchmarks for a single 16 GB RTX 5060 Ti desktop.

---

## Pick Your Model

All three models run on the same 16 GB GPU (180 W, zero SSD spill). Pick the branch that matches your workload:

| Model | Memory Split | Branch | Prefill (`pp16K-64K`) | Decode (`conv` / `struct`) | Pick this for |
|---|---|---|---|---|---|
| **Muse Glimmer 1.5 30B** | **100% VRAM** (`~14.0 GiB`) | [`glimmer-opt-v16`](https://github.com/Tonours/basalt-rtx5060ti/tree/glimmer-opt-v16) | `4,405 - 4,993 t/s` | `151 / 712 t/s` *(325 t/s live coding)* | Daily local coding agent (`low` or `xhigh` thinking + vision) |
| **Mistral 5 Nano 95B-A7B** | **GPU + RAM** (`4.3 + 47.1 GiB`) | [`nano-opt21`](https://github.com/Tonours/basalt-rtx5060ti/tree/nano-opt21) | `4,297 - 6,065 t/s` | `108 / 444 t/s` *(116 t/s live coding)* | Larger 95B MoE on 64 GB RAM |
| **Qwen4-35B-A3B** | **GPU + RAM** (`39.9 GiB` total) | [`main`](https://github.com/Tonours/basalt-rtx5060ti/tree/main) (`f616ea7a65`) | `11,877 - 12,546 t/s` | `324 / 791 t/s` | Highest raw hybrid MoE speed |

```text
+-------------------------------------------------------------------+
|  Single RTX 5060 Ti (16 GB VRAM)  +  64 GB DDR4 RAM  +  0% SSD    |
+-------------------------------------------------------------------+
|                                                                   |
|  Muse Glimmer 1.5 30B   [  14.0 GiB VRAM (weights + 262Kx2 KV) ]  |
|                         100% on GPU, no CPU offload               |
|                                                                   |
|  Mistral 5 Nano 95B     [ 4.3 GiB VRAM ] + [ 47.1 GiB RAM      ]  |
|                         2,639 GPU experts  12,209 CPU experts     |
|                                                                   |
|  Qwen4-35B-A3B          [ GPU hot tier ] + [ RAM AVX2 experts  ]  |
|                         39.9 GiB loaded in 15 s (ready in 23 s)   |
+-------------------------------------------------------------------+
```

All sanitized configs, the Nano expert profile, systemd user units, OS files, and the Docker build script live in [`recipes/rtx-5060ti-16gb/`](recipes/rtx-5060ti-16gb/README.md).

---

## Reference PC & OS Setup

Every number below was measured on this exact machine at a **180 W** GPU power limit:

| Part | Spec | Setup |
|---|---|---|
| **GPU** | NVIDIA RTX 5060 Ti 16 GB (`GB206`, `sm_120a`, 36 SMs, 448 GB/s GDDR7) | 180 W cap, PCIe 4.0 x8, `+350 MHz` core / `+6000 MHz` GDDR7 (ECC clean) |
| **CPU** | AMD Ryzen 7 5700X (8C / 16T, Zen 3, AVX2 + FMA, no AVX-512) | `performance` governor, built with `-march=znver3 -mtune=znver3` |
| **Board** | ASUS ROG STRIX B550-I GAMING (Mini-ITX) | `pcie_aspm=performance` (keeps link at Gen4 x8) |
| **RAM** | 64 GB DDR4 (`~62 GiB` usable) | Holds the 47.1 GiB Nano RAM tier without touching disk |
| **SSD / FS** | WD Blue SN550 1 TB NVMe (`WDC WDS100T2B0C-00PXH0`) on Btrfs | `chattr +C` (NOCOW) on model & cache dirs, `read_ahead_kb=1024` |
| **OS** | Omarchy Linux (Arch-based), kernel `7.3.8-4-omarchy` | `nvidia-persistenced` active, THP `defrag=defer+madvise` |
| **CUDA** | NVIDIA driver `620.85.02`, CUDA Toolkit `13.4.92` | `basalt-builder:cu13.4`, CUDA graphs on |

### OS Tuning That Actually Matters

Files are ready in [`recipes/rtx-5060ti-16gb/os/`](recipes/rtx-5060ti-16gb/os/):

- **PCIe & THP** (`99-basalt-os-opt.conf`): sets `pcie_aspm=performance` so the PCIe link never drops to Gen1 between turns, and `transparent_hugepage/defrag=defer+madvise`.
- **NVMe read-ahead** (`99-nvme-readahead.rules`): raises `nvme*` `read_ahead_kb` from `128` to `1024` for faster cold loads and disk cache hits.
- **Btrfs NOCOW**: `chattr +C ~/basalt/models ~/.cache/basalt` kills copy-on-write fragmentation and zstd CPU cost on huge sequential weight reads.
- **Persistence & priority**: `nvidia-persistenced` enabled, systemd units set `CPUWeight=300`, `IOWeight=300`, `LimitMEMLOCK=infinity`.
- **Huge-page malloc (`GLIBC_TUNABLES=glibc.malloc.hugetlb=1`)**:
  - **ON** for Glimmer (`~2.6 GiB` `AnonHugePages`).
  - **OFF** for Nano. On 43+ GiB of RAM experts, it triggers a kernel THP compaction stall (`69 s` load instead of `23 s`).

---

## Benchmarks (`basalt-bench --seed 42`, 180 W)

### 1. Muse Glimmer 1.5 30B (`glimmer-opt-v16`)

`glimmer-opt-v16` runs **2.46x faster in prefill** and **+40 to +50% faster in decode** than Nest-LLM on the 5060 Ti. The reason is simple: STQ prefill runs on Blackwell FP4 Tensor Cores (`W4A4 mxf4nvf4`) with 48-key FP16 SWA attention, instead of MXFP8 at 3.50 bpw.

Pack: `Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50-Dft2.50.basalt` (`13.86 GiB` on disk, `11.5 GiB` loaded, `~14.0 GiB` VRAM with `262K x 2` `nvfp4` KV + DFlash2 + dynamic vision).

#### Synthetic (`basalt-bench`)

| Engine & Pack | KV / Slots | `pp16384` | `pp32768` | `pp65536` | `tg conv` | `tg prose` | `tg struct` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`glimmer-opt-v16` Stock `STQ-3.00`** *(prod)* | `nvfp4`, `262K x 2` | **4,993** | **4,797** | **4,405** | **151.1** (`18.9%`) | **118.0** (`13.4%`) | **712.0** |
| `glimmer-opt-v14` Stock `STQ-3.00` | `nvfp4`, `262K x 2` | 4,976 | 4,779 | 4,390 | 151.9 | 114.5 | 712.9 |
| `glimmer-opt-v14` Unbound `STQ-3.00` | `nvfp4`, `262K x 2` | 4,955 | 4,755 | 4,373 | 143.3 (`17.8%`) | 102.2 (`10.8%`) | 709.9 |
| Nest-LLM `1e0c0b6` `STQ-3.50` (`nvfp25_mix`) | `int8`, `262K x 1` | 2,033 | 1,921 | 1,719 | 108.1 (`21.0%`) | 78.9 (`13.6%`) | 507.3 |
| Nest-LLM `1e0c0b6` `STQ-3.50` (`TREE_NODES=32`) | `nvfp4`, `262K x 1` | 1,979 | 1,873 | 1,680 | 78.9 (`10.8%`) | 54.6 (`6.5%`) | 414.6 |

*(All throughput numbers in `t/s`.)*

#### Live Coding Agent Telemetry (HTTP Server)

Measured on full 3D WebGL + fullstack TypeScript/SQLite coding runs (`262K x 2`, `thinking-loop-tokens: 32`):

| Build & Thinking Mode | Turns / Tokens | Avg `tg` | Median `tg` | Peak `tg` | DFlash2 `acc` / `dl` | KV Hit | Loops / Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Stock `v16` (`xhigh`)** *(prod)* | 436 / 319,045 | **243.6 t/s** | **279.5 t/s** | 589.4 t/s | 51.1% (`8.3`) | **96.8%** | **0 / 0** |
| **Stock `v16` (`low`)** | 224 / 63,872 | **325.5 t/s** | **313.0 t/s** | **633.5 t/s** | **58.7% (`9.2`)** | 95.7% | **0 / 0** |
| Unbound `v14` (`low`) | 167 / 57,470 | 290.3 t/s | 269.9 t/s | 573.6 t/s | 51.4% (`8.2`) | 93.6% | 0 / 0 |

<details>
<summary>What is inside <code>glimmer-opt-v16</code> (kernels & parity)</summary>

- `sm_120a` + `-march=znver3`
- 48-key / 4-stage / 12-warp FP16 SWA prefill on all 39 local layers
- W4A4 (`mxf4nvf4`) STQ prompt path, NVFP4-key attention, row-split STQ products
- 1-bit verify head + STQ-2.50 DFlash2 drafter with factored head
- Sorted 64-candidate split sampler (`#4323`), winning draft-tree retention (`fb960fa5e`), superseded park eviction (`#5072`), tool-calling fixes (`e324fdc3f`, `a3dbee2c2`)
- Parity suites: `museglimmer_attn_parity`, `sampler_parity`, `spec_tests` all **PASS**

</details>

---

### 2. Mistral 5 Nano 95B-A7B (`nano-opt21`)

Compared to `nano-opt19`, `nano-opt21` adds **+6 to +8%** on identical flags from kernel work alone. Switching the production config to `mr=1, s=6, r=128` pushes `pp65536` by **+12.4%** and `tg struct` by **+25.0%** (`443.6 t/s`).

Against Nest-LLM EXL3 (`3.12 bpw`), Basalt `MXFP4` gives you **2x to 2.5x faster prefill** (`4,300 - 6,500 t/s` vs `2,185 t/s`) on native Blackwell FP4 Tensor Cores, and matches EXL3 on structured generation (`443.6 t/s`).

Pack: `Mistral-5-Nano-Preview-MXFP4-MtpSTQ250.basalt` (`51.4 GiB`, `fp8` KV `262K x 1`) + [`profiles/mtp-weighted.prof`](recipes/rtx-5060ti-16gb/profiles/mtp-weighted.prof).

#### Synthetic (`basalt-bench`)

| Engine & Flags | `pp16384` | `pp32768` | `pp65536` | `tg conv` | `tg prose` | `tg struct` |
|---|---:|---:|---:|---:|---:|---:|
| **`nano-opt21` (`mr=1, s=6, r=128`)** *(prod)* | 4,297 | 6,134 | **6,065** (`+12.4%`) | 107.9 (`+7.8%`) | 119.0 (`+4.8%`) | **443.6** (`+25.0%`) |
| `nano-opt21` 2-slot (`mr=2, s=6, r=128`) | **4,301** | 6,499 | 5,447 | **108.7** (`+8.6%`) | **120.3** (`+5.9%`) | 389.8 (`+9.8%`) |
| `nano-opt21` code-only *(same flags: `mr=2, s=4, r=256`)* | 4,289 | **6,505** | 5,445 | 106.2 (`+6.1%`) | 119.7 (`+5.4%`) | 383.2 (`+8.0%`) |
| `nano-opt19` baseline *(avg of 3: `mr=2, s=4, r=256`)* | 4,209 | 6,451 | 5,396 | 100.1 | 113.6 | 354.9 |
| *Ref: Nest-LLM `Zipf3-v2 27.5 GiB` (`s=6, r=192`)* | *2,662* | *2,746* | *2,726* | *119.1* | *122.3* | *391.0* |
| *Ref: Nest-LLM Stock `EXL3 3.12 bpw` (`NVFP3=all`)* | *2,185* | *2,182* | *2,170* | *137.8* | *135.1* | *443.0* |

- **Live HTTP check (`nano-opt21`)**: cold load `26.3 s` (`cuda0=4.3 GiB`, `ram=47.1 GiB`, `0%` spill), Python coding prompt at **`115.8 t/s`** (`acc=75%`, `dl=3.1`, `hit=65.2%`, `ttft=0.3 s`).

<details>
<summary>What is inside <code>nano-opt21</code> (kernels & parity)</summary>

- `sm_120a` + `-march=znver3`
- Per-layer mixed STQ-PAIR1 2.50 bpw MTP + 16-lane AVX2 PAIR1 CPU kernel
- 97 MiB 1-bit Hadamard verify head, `sparse_down` enabled, short prompt folding
- PDL gate-norm output projection overlap (`32c94d56b`), sorted 64-cand split sampler (`76a4ed014`), in-place batch logits & sync removal (`3a69860b3`), 16-warp packed MXFP8 + `float4` `gdp_conv_prep_segs` (`2c766dbe8`)
- Parity suites: `sampler_parity`, `mmvq_mx_parity`, `mistral5_kernels_parity` all **PASS**

</details>

---

### 3. Qwen4-35B-A3B (`main`, commit `f616ea7a65`)

Pack: `Qwen4-35B-A3B-NVFP4.basalt` (`39.9 GiB` loaded in `15 s`, ready in `23 s`, `262K` `nvfp4` KV, DFlash2 `spec=16`, AVX2 CPU experts).

| Test | Throughput | Accept % | Draft Len |
|---|---:|---:|---:|
| `pp16384` | **11,877 t/s** *(10,555 wall)* | - | - |
| `pp32768` | **12,546 t/s** *(11,703 wall)* | - | - |
| `pp65536` | **12,429 t/s** *(11,942 wall)* | - | - |
| `tg conv` | **323.5 t/s** | 70.6% | 3.60 |
| `tg prose` | **212.9 t/s** | 48.8% | 2.13 |
| `tg struct` | **790.9 t/s** | 99.4% | 14.95 |
| `tg grammar` | **257.1 t/s** | 69.0% | 2.77 |

---

## What Worked vs What Broke

**Keep these:**
- `-DCMAKE_CUDA_ARCHITECTURES=120a` + `-march=znver3 -mtune=znver3` (or `-march=native` on other CPUs).
- `--max-running 1 --spec 6 --vram-reserve-mib 128` on Nano (hits the wider `kSoloRows` verify path and gives extra VRAM to hot experts: `+25%` `tg struct`, `+12.4%` `pp65536`).
- `pcie_aspm=performance`, Btrfs `chattr +C`, NVMe `read_ahead_kb=1024`, and `hugetlb=1` on Glimmer only.

**Skip these (tested, regressed):**
- `GLIBC_TUNABLES=glibc.malloc.hugetlb=1` on Nano. Stalls load time from `23 s` to `69 s`.
- `--pool-workers 14` or `16` on an 8-core Ryzen 7 5700X. SMT thrashes L1/L2 and drops decode by **-10% to -18%**. Leave it at the default `8` physical cores.
- `--draft-vocab 16384` on Nano (**-3.6%** on `tg struct`).

---

## Quick Start

### Step 1: Build the branch you want

Needs CUDA 13+, CMake 3.24+, Ninja, and GCC 13+ (or use [`recipes/rtx-5060ti-16gb/scripts/build-docker.sh`](recipes/rtx-5060ti-16gb/scripts/build-docker.sh)). Swap `znver3` for `native` if you are not on Zen 3.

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

### Step 2: Apply OS tuning & configs

```bash
sudo cp recipes/rtx-5060ti-16gb/os/99-basalt-os-opt.conf /etc/tmpfiles.d/
sudo cp recipes/rtx-5060ti-16gb/os/99-nvme-readahead.rules /etc/udev/rules.d/
sudo systemd-tmpfiles --create /etc/tmpfiles.d/99-basalt-os-opt.conf
sudo udevadm control --reload-rules && sudo udevadm trigger --subsystem-match=block
sudo systemctl enable --now nvidia-persistenced

# Btrfs only (skip on ext4 / xfs)
mkdir -p ~/basalt/models ~/basalt/profiles ~/.cache/basalt
chattr +C ~/basalt/models ~/.cache/basalt

# Configs, Nano expert profile, systemd user units
cp recipes/rtx-5060ti-16gb/configs/*.json ~/basalt/
cp recipes/rtx-5060ti-16gb/profiles/mtp-weighted.prof ~/basalt/profiles/
mkdir -p ~/.config/systemd/user
cp recipes/rtx-5060ti-16gb/systemd/*.service ~/.config/systemd/user/
systemctl --user daemon-reload
```

### Step 3: Download the weights (Hugging Face)

GitHub does not store `.basalt` weights. Grab the packs directly:

- **Muse Glimmer 1.5 30B STQ**: [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) / [`florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt`](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt)
- **Mistral 5 Nano 95B-A7B**: [`jesdga/Mistral-5-Nano-Basalt`](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt)
- **Qwen4-35B-A3B**: [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt)

---

## Upstream Docs & Credits

Full upstream Basalt docs stay intact under [`docs/`](docs/):
[Install](docs/install.md) · [Build](docs/building.md) · [Platforms](docs/platforms.md) · [Running](docs/running.md) · [OpenAI & Anthropic API](docs/api.md) · [Memory Sizing](docs/metrics.md) · [Multi-GPU](docs/configuration/gpus.md) · [Model Guides](docs/models/)

- **Upstream project**: [jesdga95/basalt](https://github.com/jesdga95/basalt) by **Jesús Gulfo** and contributors ([basaltllm.com](https://basaltllm.com) · [Discord](https://discord.gg/HMakYWw9G6))
- **Support upstream**: [GitHub Sponsors](https://github.com/sponsors/jesdga95) · [Ko-fi](https://ko-fi.com/jesdga) · [PayPal](https://paypal.me/jesdga)
- **License**: [MIT](LICENSE)
