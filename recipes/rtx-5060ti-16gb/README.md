# RTX 5060 Ti 16 GB (Blackwell `sm_120a`) + Zen 3 — Basalt Recipes & Benchmarks

Optimized source branches, runtime configs, OS tuning, and reproducible A/B benchmarks for running **Muse Glimmer 1.5 30B (dense, 100% VRAM)** and **Mistral 5 Nano 95B-A7B (MoE, GPU+RAM hybrid)** on a single **16 GB NVIDIA RTX 5060 Ti** built on [jesdga95/basalt](https://github.com/jesdga95/basalt) (MIT License).

---

## 1. Reference Hardware & OS Configuration

| Component | Exact Specification | Notes |
|---|---|---|
| **GPU** | NVIDIA GeForce **RTX 5060 Ti 16 GB** (`GB206`, `sm_120a`, 36 SMs, 448 GB/s GDDR7) | 180 W power limit, PCIe 4.0 x8, `+350 MHz` core / `+6000 MHz` mem (ECC-verified clean) |
| **CPU** | AMD **Ryzen 7 5700X** (8C / 16T, Zen 3, AVX2 + FMA, no AVX-512) | Governor: `performance`, compiled with `-march=znver3 -mtune=znver3` |
| **Motherboard** | ASUS **ROG STRIX B550-I GAMING** (Mini-ITX, single PCIe 4.0 x16 slot) | PCIe ASPM forced to `performance` (keeps link at Gen4 x8) |
| **System RAM** | **64 GB DDR4** (~62 GiB usable) | Holds 47.1 GiB RAM expert tier for Mistral 5 Nano (`0%` SSD spill) |
| **Storage** | WD Blue SN550 1 TB NVMe (`nvme0n1`) on **Btrfs** | `chattr +C` (NOCOW / no zstd compression) on model & conversation cache dirs; `read_ahead_kb=1024` |
| **OS & Kernel** | **Omarchy Linux** (Arch-based), kernel `7.3.8-4-omarchy` | `nvidia-persistenced` enabled, THP `defrag=defer+madvise` |
| **CUDA / Driver** | NVIDIA Driver **`620.85.02`**, CUDA Toolkit **`13.4.92`** (`basalt-builder:cu13.4`) | Zero-copy pinned host transfers, CUDA graphs enabled |

### OS Tuning Applied (Persistent Across Reboots)

- **PCIe & THP** ([`os/99-basalt-os-opt.conf`](os/99-basalt-os-opt.conf) → `/etc/tmpfiles.d/99-basalt-os-opt.conf`):
  - `pcie_aspm=performance` (prevents PCIe link downclocking to Gen1 between turns)
  - `transparent_hugepage/defrag=defer+madvise`
- **NVMe Read-Ahead** ([`os/99-nvme-readahead.rules`](os/99-nvme-readahead.rules) → `/etc/udev/rules.d/99-nvme-readahead.rules`):
  - Sets `nvme*` `read_ahead_kb=1024` (from default `128`) for faster cold weight & disk conversation-cache loads.
- **Btrfs NOCOW** on weights and conversation caches:
  - `chattr +C ~/basalt/models ~/.cache/basalt` (avoids copy-on-write fragmentation and zstd CPU overhead on multi-gigabyte sequential model/cache I/O).
- **NVIDIA Persistence Daemon**:
  - `sudo systemctl enable --now nvidia-persistenced` (`Persistence-M: Enabled`).
- **Systemd Service Priority**:
  - `CPUWeight=300`, `IOWeight=300`, `LimitMEMLOCK=infinity`.
  - **`GLIBC_TUNABLES=glibc.malloc.hugetlb=1`** is enabled **ONLY for Muse Glimmer 1.5** (`~2.6 GiB` active `AnonHugePages`). **Do NOT enable `hugetlb=1` for Mistral 5 Nano** — on a 43+ GiB RAM expert allocation it triggers severe kernel THP compaction stalls (`69 s` load vs `23 s` without it).

---

## 2. Optimized Branches in This Fork

| Branch | Target Model | Base + Key Customizations | Parity Suites Verified |
|---|---|---|---|
| **[`glimmer-opt-v16`](../../tree/glimmer-opt-v16)** | **Muse Glimmer 1.5 30B** (`STQ-3.00bpw-Attn3.50-Dft2.50`) | `sm_120a` + `-march=znver3`; **48-key / 4-stage / 12-warp FP16 SWA prefill** on all 39 local layers; **W4A4 (`mxf4nvf4`)** STQ prompt path; NVFP4-key attention; row-split STQ products; 1-bit verify head; STQ-2.50 DFlash2 drafter with factored head; sorted 64-candidate split sampler (`#4323`); winning draft-tree retention (`fb960fa5e`); superseded park eviction (`#5072`); tool-calling fixes (`e324fdc3f`, `a3dbee2c2`). | `museglimmer_attn_parity`, `sampler_parity`, `spec_tests` — **PASS** |
| **[`nano-opt21`](../../tree/nano-opt21)** | **Mistral 5 Nano 95B-A7B** (`MXFP4-MtpSTQ250`) | `sm_120a` + `-march=znver3`; per-layer mixed **STQ-PAIR1 2.50 bpw MTP** + 16-lane AVX2 PAIR1 CPU kernel; **97 MiB 1-bit Hadamard verify head**; `sparse_down` unlocked; short prompt folding; **PDL gate-norm output projection overlap (`32c94d56b`)**; sorted 64-cand split sampler (`76a4ed014`); in-place batch logits & sync elimination (`3a69860b3`); 16-warp packed MXFP8 + `float4` `gdp_conv_prep_segs` (`2c766dbe8`). | `sampler_parity`, `mmvq_mx_parity`, `mistral5_kernels_parity` — **PASS** |

---

## 3. Benchmarks (Single RTX 5060 Ti 16 GB, 180 W, `--seed 42`)

### 3.1 Muse Glimmer 1.5 30B — Synthetic (`basalt-bench`)

| Engine & Pack | KV / Slots | `pp16384` | `pp32768` | `pp65536` | `tg conv` | `tg prose` | `tg struct` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`glimmer-opt-v16` + Stock `STQ-3.00-Attn3.50-Dft2.50`** *(prod)* | `nvfp4`, `262K × 2` | **4,993 t/s** | **4,797 t/s** | **4,405 t/s** | **151.1 t/s** (`18.9%`) | **118.0 t/s** (`13.4%`) | **712.0 t/s** |
| `glimmer-opt-v14` + Stock `STQ-3.00-Attn3.50-Dft2.50` | `nvfp4`, `262K × 2` | 4,976 t/s | 4,779 t/s | 4,390 t/s | 151.9 t/s | 114.5 t/s | 712.9 t/s |
| `glimmer-opt-v14` + Unbound `STQ-3.00-Attn3.50-Dft2.50` | `nvfp4`, `262K × 2` | 4,955 t/s | 4,755 t/s | 4,373 t/s | 143.3 t/s (`17.8%`) | 102.2 t/s (`10.8%`) | 709.9 t/s |
| Nest-LLM `1e0c0b6` + `STQ-3.50-Attn4.00` (official `nvfp25_mix`) | `int8`, `262K × 1` | 2,033 t/s | 1,921 t/s | 1,719 t/s | 108.1 t/s (`21.0%`) | 78.9 t/s (`13.6%`) | 507.3 t/s |
| Nest-LLM `1e0c0b6` + `STQ-3.50-Attn4.00` (`TREE_NODES=32`) | `nvfp4`, `262K × 1` | 1,979 t/s | 1,873 t/s | 1,680 t/s | 78.9 t/s (`10.8%`) | 54.6 t/s (`6.5%`) | 414.6 t/s |

> **Why `glimmer-opt-v16` is 2.46× faster in prefill and +40–50% faster in decode than Nest-LLM on the RTX 5060 Ti:** `glimmer-opt-v16` executes STQ prefill on Blackwell FP4 Tensor Cores (**W4A4 `mxf4nvf4`**) + 48-key FP16 SWA attention, whereas Nest-LLM runs STQ prefill in MXFP8 (`stq_prompt_mxfp8.cu`, half the Tensor Core throughput) and reads +17% more weight bytes per token at 3.50 bpw.

### 3.2 Muse Glimmer 1.5 30B — Real-World Agentic Coding Telemetry (Live HTTP Server on `:8097`)

Measured across full end-to-end 3D WebGL + fullstack TypeScript/SQLite coding runs via Pi (`262K × 2`, `thinking-loop-tokens: 32`):

| Build & Reasoning Mode | Pi Turns / Generated Tokens | Weighted Avg `tg` | Median `tg` (≥30 tok) | Peak `tg` | DFlash2 `acc` / `dl` | KV Cache Hit | Thinking Loops / Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Stock `v16` (`thinking=xhigh`)** *(prod)* | 436 req / 319,045 tok | **243.6 t/s** | **279.5 t/s** | 589.4 t/s | 51.1% (`dl=8.3`) | **96.8%** | **0 / 0** |
| **Stock `v16` (`thinking=low`)** | 224 req / 63,872 tok | **325.5 t/s** *(+12.1%)* | **313.0 t/s** *(+16.0%)* | **633.5 t/s** | **58.7% (`dl=9.2`)** | 95.7% | **0 / 0** |
| Unbound `v14` (`thinking=low`) | 167 req / 57,470 tok | 290.3 t/s | 269.9 t/s | 573.6 t/s | 51.4% (`dl=8.2`) | 93.6% | 0 / 0 |

---

### 3.3 Mistral 5 Nano 95B-A7B — Synthetic (`basalt-bench`)

All Basalt runs use `Mistral-5-Nano-Preview-MXFP4-MtpSTQ250.basalt` (51.4 GiB loaded, 2,639 GPU experts + 12,209 RAM experts, `0%` SSD spill) + [`profiles/mtp-weighted.prof`](profiles/mtp-weighted.prof).

| Engine, Pack & Flags | `pp16384` | `pp32768` | `pp65536` | `tg conv` | `tg prose` | `tg struct` |
|---|---:|---:|---:|---:|---:|---:|
| **`nano-opt21` deployed (`mr=1, s=6, r=128`)** *(prod)* | 4,297 t/s | 6,134 t/s | **6,065 t/s** *(+12.4%)* | 107.9 t/s *(+7.8%)* | 119.0 t/s *(+4.8%)* | **443.6 t/s** *(+25.0%)* |
| `nano-opt21` 2-slot tuned (`mr=2, s=6, r=128`) | **4,301 t/s** | 6,499 t/s | 5,447 t/s | **108.7 t/s** *(+8.6%)* | **120.3 t/s** *(+5.9%)* | 389.8 t/s *(+9.8%)* |
| `nano-opt21` code-only *(identical flags: `mr=2, s=4, r=256`)* | 4,289 t/s | **6,505 t/s** | 5,445 t/s | 106.2 t/s *(+6.1%)* | 119.7 t/s *(+5.4%)* | 383.2 t/s *(+8.0%)* |
| `nano-opt19` prod baseline *(avg of 3 runs: `mr=2, s=4, r=256`)* | 4,209 t/s | 6,451 t/s | 5,396 t/s | 100.1 t/s | 113.6 t/s | 354.9 t/s |
| *Ref: Nest-LLM `Zipf3-v2 27.5 GiB` (`s=6, r=192`)* | *2,662 t/s* | *2,746 t/s* | *2,726 t/s* | *119.1 t/s* | *122.3 t/s* | *391.0 t/s* |
| *Ref: Nest-LLM Stock `EXL3 3.12 bpw` (`NVFP3=all, s=6, r=192`)* | *2,185 t/s* | *2,182 t/s* | *2,170 t/s* | *137.8 t/s* | *135.1 t/s* | *443.0 t/s* |

- **Live HTTP verification (`nano-opt21` on `:8099`)**: cold load `26.3 s` (`cuda0=4.3 GiB`, `ram=47.1 GiB`, `0%` SSD/PCIe spill), Python coding prompt at **`115.8 t/s`** (`acc=75%`, `dl=3.1`, `hit=65.2%`, `ttft=0.3 s`).
- **Key trade-off vs EXL3**: Basalt `MXFP4-MtpSTQ250` (`nano-opt21`) delivers **2× to 2.5× faster prefill** (`4,300–6,500 t/s` vs `2,185 t/s`) because MXFP4 runs natively on Blackwell FP4 Tensor Cores, while matching EXL3 on `tg struct` (`443.6 t/s`).

### What Worked vs What Regressed on RTX 5060 Ti + Zen 3

- **Worked**:
  - `-march=znver3 -mtune=znver3` + upstream `mistral5` kernel backports (`+6–8%` on identical flags).
  - `--max-running 1 --spec 6 --vram-reserve-mib 128` on Nano (unlocks `kSoloRows` wide verify window + frees VRAM for hot experts → **`+25%` `struct`**, **`+12.4%` `pp65536`**).
  - `GLIBC_TUNABLES=glibc.malloc.hugetlb=1` on Glimmer (`2.6 GiB` `AnonHugePages`), `pcie_aspm=performance`, Btrfs `chattr +C`, NVMe `read_ahead_kb=1024`.
- **Regressed (avoid)**:
  - `GLIBC_TUNABLES=glibc.malloc.hugetlb=1` on Nano (`43+ GiB` RAM triggers severe kernel THP compaction stalls: `69 s` load vs `23 s`).
  - `--pool-workers 14` or `16` on Ryzen 7 5700X (SMT L1/L2 cache thrashing drops `tg` by `-10%` to `-18%`; default `8` physical cores is fastest on `nano-opt21`).
  - `--draft-vocab 16384` on Nano (`-3.6%` on `tg struct`).

---

## 4. Quick Start & Reproduction

### Build from Source (CUDA 13.4 Docker Builder)

```bash
# 1. Muse Glimmer 1.5 30B (glimmer-opt-v16)
git clone -b glimmer-opt-v16 https://github.com/Tonours/basalt-rtx5060ti.git basalt-glimmer-v16
cd basalt-glimmer-v16
# (Run build-docker.sh from main or pass the same CMake flags)
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASALT_BUILD_BENCH=ON \
  -DBASALT_MODELS=museglimmer -DCMAKE_CUDA_ARCHITECTURES=120a \
  -DCMAKE_CXX_FLAGS="-O3 -DNDEBUG -march=znver3 -mtune=znver3"
cmake --build build -j 14 --target basalt basalt-bench

# 2. Mistral 5 Nano 95B-A7B (nano-opt21)
git clone -b nano-opt21 https://github.com/Tonours/basalt-rtx5060ti.git basalt-nano-opt21
cd basalt-nano-opt21
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASALT_BUILD_BENCH=ON \
  -DBASALT_MODELS=mistral5 -DCMAKE_CUDA_ARCHITECTURES=120a \
  -DCMAKE_CXX_FLAGS="-O3 -DNDEBUG -march=znver3 -mtune=znver3"
cmake --build build -j 14 --target basalt basalt-bench
```

*(See [`scripts/build-docker.sh`](scripts/build-docker.sh) for the containerized `basalt-builder:cu13.4` invocation.)*

### Model Weights (Not Hosted on GitHub)

GitHub does not host multi-gigabyte weight files. Download or convert the packs separately:
- **Muse Glimmer 1.5 30B STQ**: based on [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) / [`florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt`](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt) (`STQ-3.00bpw-Attn3.50` + STQ-2.50 DFlash2 drafter).
- **Mistral 5 Nano 95B-A7B**: based on [`jesdga/Mistral-5-Nano-Basalt`](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) (`MXFP4` + STQ-PAIR1 2.50 bpw MTP layer).

### Install Configs, Systemd Units & OS Tuning

```bash
# OS tuning (requires sudo)
sudo cp recipes/rtx-5060ti-16gb/os/99-basalt-os-opt.conf /etc/tmpfiles.d/
sudo cp recipes/rtx-5060ti-16gb/os/99-nvme-readahead.rules /etc/udev/rules.d/
sudo systemd-tmpfiles --create /etc/tmpfiles.d/99-basalt-os-opt.conf
sudo udevadm control --reload-rules && sudo udevadm trigger --subsystem-match=block
sudo systemctl enable --now nvidia-persistenced

# Btrfs NOCOW (skip if using ext4/xfs)
mkdir -p ~/basalt/models ~/basalt/profiles ~/.cache/basalt
chattr +C ~/basalt/models ~/.cache/basalt

# Copy configs, expert profile & systemd user units
cp recipes/rtx-5060ti-16gb/configs/*.json ~/basalt/
cp recipes/rtx-5060ti-16gb/profiles/mtp-weighted.prof ~/basalt/profiles/
mkdir -p ~/.config/systemd/user
cp recipes/rtx-5060ti-16gb/systemd/*.service ~/.config/systemd/user/
systemctl --user daemon-reload
```

---

## Credits & License

- **Upstream Engine:** [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo and contributors (MIT License).
- All recipes, scripts, and fork patches in this repository are released under the same **MIT License**.
