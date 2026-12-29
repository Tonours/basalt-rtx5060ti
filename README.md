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
> The inference engine, Blackwell kernels, `.basalt` pack format, and docs in [`docs/`](docs/) all come from upstream. This fork only adds tuned branches, Linux OS setup, ready-to-use configs, and paired ABBA benchmarks for a single 16 GB RTX 5060 Ti desktop.

---

## Pick Your Model

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-rtx5060ti-dark.svg">
    <img src="assets/benchmarks-rtx5060ti-light.svg" alt="Basalt v0.12.0 RTX 5060 Ti 16 GB Benchmarks: Qwen4-35B, Muse Glimmer 1.5, Mistral 5 Nano" width="100%">
  </picture>
</p>

All three models run on the same 16 GB GPU (180 W, zero SSD spill). Pick the branch that matches your workload:

| Model | Memory Split | Prod Branch | Prefill (`pp16K-64K`) | Decode (`conv` / `struct`) | Pick this for |
|---|---|---|---|---|---|
| **Muse Glimmer 1.5 30B** | **100% VRAM** (`~13.8 GiB`, `2,145 MiB` free) | [`glimmer-opt-v18`](https://github.com/Tonours/basalt-rtx5060ti/tree/glimmer-opt-v18) *(v0.12.0)* | `4,394 - 4,981 t/s` | `150 / 709 t/s` *(325 t/s live coding)* | Daily local coding agent (`low` or `xhigh` thinking + vision) |
| **Mistral 5 Nano 95B-A7B** | **GPU + RAM** (`9.2 GiB` VRAM experts + `45.6 GiB` RAM) | [`nano-opt23`](https://github.com/Tonours/basalt-rtx5060ti/tree/nano-opt23) *(v0.12.0)* | `4,284 - 6,603 t/s` | `103-107 / 419-439 t/s` *(116 t/s live coding)* | Larger 95B MoE on 64 GB RAM |
| **Qwen4-35B-A3B** | **GPU + RAM** (`10.9 GiB` VRAM / `6,602` experts + RAM) | [`qwen4-opt10`](https://github.com/Tonours/basalt-rtx5060ti/tree/qwen4-opt10) *(v0.12.0)* | `12,284 - 12,666 t/s` | `281 / 868 t/s` (`9.7 / 18.1 ms/w`) | Highest raw hybrid MoE speed |

```text
+-------------------------------------------------------------------+
|  Single RTX 5060 Ti (16 GB VRAM)  +  64 GB DDR4 RAM  +  0% SSD    |
+-------------------------------------------------------------------+
|                                                                   |
|  Muse Glimmer 1.5 30B   [  14.0 GiB VRAM (weights + 262Kx2 KV) ]  |
|                         100% on GPU, no CPU offload               |
|                                                                   |
|  Mistral 5 Nano 95B     [ 4.3G dense + 9.2G GPU exp ] + [ 46G RAM]|
|                         3,045 GPU experts, 14,848 total in RAM    |
|                                                                   |
|  Qwen4-35B-A3B          [ 10.9G GPU exp (6,602/10,240) ] + [ RAM ]|
|                         262Kx2 NVFP4 KV, DFlash2 solo CUDA graph  |
+-------------------------------------------------------------------+
```

All sanitized configs, the Nano expert profile, systemd user units, OS files, and the Docker build script live in [`recipes/rtx-5060ti-16gb/`](recipes/rtx-5060ti-16gb/README.md).

---

## Reference PC & OS Setup

Every number below was measured on this exact machine at a **180 W** GPU power limit:

| Part | Spec | Setup |
|---|---|---|
| **GPU** | NVIDIA RTX 5060 Ti 16 GB (`GB206`, `sm_120a`, 36 SMs, 448 GB/s base / ~538 GB/s OC) | 180 W cap, PCIe 4.0 x8, `+350 MHz` core / `+6000 MHz` GDDR7 (ECC clean) |
| **CPU** | AMD Ryzen 7 5700X (8C / 16T, Zen 3, AVX2 + FMA, no AVX-512, 32 MiB L3) | `performance` governor, built with `BASALT_HOST_TUNE=znver3` / `-march=znver3` |
| **Board** | ASUS ROG STRIX B550-I GAMING (Mini-ITX) | `pcie_aspm=performance` (keeps link at Gen4 x8) |
| **RAM** | 64 GB DDR4 (`~62 GiB` usable) | Holds the full RAM expert tiers for Nano and Qwen4 without touching disk |
| **SSD / FS** | WD Blue SN550 1 TB NVMe (`WDC WDS100T2B0C-00PXH0`) on Btrfs | `chattr +C` (NOCOW) on model & cache dirs, `read_ahead_kb=1024` |
| **OS** | Omarchy Linux (Arch-based), kernel `7.3.8-4-omarchy` | `nvidia-persistenced` active, THP `defrag=defer+madvise` |
| **CUDA** | NVIDIA driver `620.85.02`, CUDA Toolkit `13.4.92` | `basalt-builder:cu13.4`, CUDA graphs on |

### OS Tuning That Actually Matters

Files are ready in [`recipes/rtx-5060ti-16gb/os/`](recipes/rtx-5060ti-16gb/os/):

- **PCIe & THP** (`99-basalt-os-opt.conf`): sets `pcie_aspm=performance` so the PCIe link never drops to Gen1 between turns, and `transparent_hugepage/defrag=defer+madvise`.
- **NVMe read-ahead** (`99-nvme-readahead.rules`): raises `nvme*` `read_ahead_kb` from `128` to `1024` for faster cold loads and disk cache hits.
- **Btrfs NOCOW**: `chattr +C ~/basalt/models ~/.cache/basalt` kills copy-on-write fragmentation and zstd CPU cost on huge sequential weight reads.
- **Persistence & priority**: `nvidia-persistenced` enabled; systemd units set `CPUWeight=300`, `IOWeight=300`, `LimitMEMLOCK=infinity`.
- **Huge-page malloc (`GLIBC_TUNABLES=glibc.malloc.hugetlb=1`)**:
  - **ON** for Glimmer (`~2.6 GiB` `AnonHugePages`, 100% VRAM).
  - **OFF (`UnsetEnvironment=GLIBC_TUNABLES`)** for both Mistral 5 Nano and Qwen4. On 40+ GiB RAM loads, it triggers severe kernel THP compaction stalls (`69 s` load instead of `23 s`) and can trip `systemd-oomd` (`>60%` PSI under `app.slice`).

---

## Benchmarks (`basalt-bench --seed 42`, 180 W)

Production row is listed first in every table.

### 1. Muse Glimmer 1.5 30B (`glimmer-opt-v18`, based on `v0.12.0`)

`glimmer-opt-v18` (`7479c5c56`, 3 commits on top of upstream `v0.12.0` `f3f0a0d9d`) keeps full `v17` prefill speed, pushes `tg conv` by **+0.80%** (`150.4 t/s`), frees **+234 MiB extra VRAM** (`2,145 MiB` free), and expands the KV pool to the full **`524,288` positions (`2 x 262,144`)** (up from `461,834`), with 11/11 parity tests PASS and 0 diff across 256 greedy tokens.

Pack: `Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50-Dft2.50.basalt` (`13.86 GiB` disk, `~13.8 GiB` VRAM, `2,145 MiB` free with full `262K x 2` `nvfp4` KV + DFlash2 + dynamic vision).

#### Synthetic (`basalt-bench`, paired heat-soaked ABBA for `v18` vs `v17`)

| Engine & Pack | KV / Slots | `pp16384` | `pp32768` | `pp65536` | `tg conv` | `tg prose` | `tg struct` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`glimmer-opt-v18` (`v0.12.0` + STQ-3.00)** *(prod)* | `nvfp4`, `262K x 2` (`524K`) | **4,981.0** | **4,783.0** | **4,393.5** | **150.4** *(+0.80%)* | **117.1** | **709.2** |
| `glimmer-opt-v17` Stock `STQ-3.00` *(same ABBA)* | `nvfp4`, `262K x 2` (`462K`) | 4,981.5 | 4,784.0 | 4,395.0 | 149.2 | 117.2 | 711.5 |
| `glimmer-opt-v16` Stock `STQ-3.00` *(prior BAAB)* | `nvfp4`, `262K x 2` | 4,941.0 | 4,749.0 | 4,364.5 | 148.4 | 116.6 | 702.3 |
| `glimmer-opt-v14` Unbound `STQ-3.00` | `nvfp4`, `262K x 2` | 4,955.0 | 4,755.0 | 4,373.0 | 143.3 | 102.2 | 709.9 |
| Nest-LLM `1e0c0b6` `STQ-3.50` (`nvfp25_mix`) | `int8`, `262K x 1` | 2,033.0 | 1,921.0 | 1,719.0 | 108.1 | 78.9 | 507.3 |
| Nest-LLM `1e0c0b6` `STQ-3.50` (`TREE_NODES=32`) | `nvfp4`, `262K x 1` | 1,979.0 | 1,873.0 | 1,680.0 | 78.9 | 54.6 | 414.6 |

*(All throughput numbers in `t/s`. Paired warmed-up ABBA cancels RTX 5060 Ti fan hysteresis.)*

#### Live Coding Agent Telemetry (HTTP Server)

Measured on full 3D WebGL + fullstack TypeScript/SQLite coding runs (`262K x 2`, `thinking-loop-tokens: 32`):

| Build & Thinking Mode | Turns / Tokens | Avg `tg` | Median `tg` | Peak `tg` | DFlash2 `acc` / `dl` | KV Hit | Loops / Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Stock `v16` (`xhigh`)** *(prod mode)* | 436 / 319,045 | **243.6 t/s** | **279.5 t/s** | 589.4 t/s | 51.1% (`8.3`) | **96.8%** | **0 / 0** |
| **Stock `v16` (`low`)** | 224 / 63,872 | **325.5 t/s** | **313.0 t/s** | **633.5 t/s** | **58.7% (`9.2`)** | 95.7% | **0 / 0** |
| Unbound `v14` (`low`) | 167 / 57,470 | 290.3 t/s | 269.9 t/s | 573.6 t/s | 51.4% (`8.2`) | 93.6% | 0 / 0 |

<details>
<summary>What is inside <code>glimmer-opt-v18</code> (<code>7479c5c56</code>, 3 commits on <code>v0.12.0</code>, 11/11 parity PASS)</summary>

- Rebased cleanly onto upstream **Basalt `v0.12.0`** (`f3f0a0d9d`) in 3 commits (`cdcb21212`, `6d75f626f`, `7479c5c56`), keeping `stq_.u_gu` separate from `mlp_` (`stq_.spare`, avoiding `c73c7bd7a` aliasing) and `kChunk=2304` (36-SM GB206 L2 fit).
- Preserves all `v17` wins: 12-warp `attn_prompt_fp4` (`REG:160, STACK:0`), single-read STQ prompt scales, `L2::128B` + `evict_first` on T16/T32 decode weights, contiguous `head_screen.exact` scales, solo `draft_commit` CUDA graph + cached RoPE `inv_freq`, and fixed CUDA stream priorities.
- Full 639-kernel `namespace cutlass` `ptxas` sweep audited: dropped (zero net win on already `__launch_bounds__`-tuned `sm_120a` kernels).

</details>

---

### 2. Mistral 5 Nano 95B-A7B (`nano-opt23`, based on `v0.12.0`)

`nano-opt23` (`175c5d010`, 5 clean commits on top of upstream `v0.12.0` `f3f0a0d9d`) keeps the single-pass 4-chunk `pp65536` (`kPassChunks = 4`), mixed STQ-PAIR1 2.50 bpw MTP, 1-bit Hadamard verify head, and `sparse_down`. Upstream `v0.12.0`'s prefill loan & TC GDP scan pushes **`pp32768` by +5.9% (`6,233.5 -> 6,602.5 t/s`)** and `pp65536` to `6,276.5 t/s`, with 11/11 Nano parity tests PASS and 128/128 bit-exact greedy match on `struct`.

Pack: `Mistral-5-Nano-Preview-MXFP4-MtpSTQ250.basalt` (`51.4 GiB`, `fp8` KV `262K x 1`, `3,045` GPU experts, `0%` SSD spill) + [`profiles/mtp-weighted.prof`](recipes/rtx-5060ti-16gb/profiles/mtp-weighted.prof).

#### Synthetic (`basalt-bench`, paired ABBA for `opt23` vs `opt22`)

| Engine & Flags | `pp16384` | `pp32768` | `pp65536` | `tg conv` | `tg prose` | `tg struct` |
|---|---:|---:|---:|---:|---:|---:|
| **`nano-opt23` (`v0.12.0`, `mr=1, s=6, r=128, w=8`)** *(prod)* | 4,284.0 | **6,602.5** *(+5.9%)* | **6,276.5** | 102.5 *(107 clean)* | 109.5 *(120 clean)* | 419.0 *(439 clean)* |
| `nano-opt22` (`mr=1, s=6, r=128, w=8`) *(same ABBA)* | **4,331.5** | 6,233.5 | 6,267.5 | **111.0** | **121.0** | **427.0** |
| `nano-opt21` (`mr=1, s=6, r=128, w=8`) *(prior ABBA)* | 4,306.5 | 6,127.5 | 6,064.0 | 111.0 | 118.5 | 416.0 |
| `nano-opt19` baseline *(avg of 3: `mr=2, s=4, r=256`)* | 4,209.0 | 6,451.0 | 5,396.0 | 100.1 | 113.6 | 354.9 |
| *Ref: Nest-LLM `Zipf3-v2 27.5 GiB` (`s=6, r=192`)* | *2,662.0* | *2,746.0* | *2,726.0* | *119.1* | *122.3* | *391.0* |
| *Ref: Nest-LLM Stock `EXL3 3.12 bpw` (`NVFP3=all`)* | *2,185.0* | *2,182.0* | *2,170.0* | *137.8* | *135.1* | *443.0* |

*(In `nano-opt23`, upstream `v0.12.0` `10f5bbd33` removes sampled lookahead bias (`conv` acceptance rose `51.5% -> 55.3%`, `struct` draft len rose `15.26 -> 15.98`). Clean warmup run `diag_b0` matched `opt22`'s `non_cpu/win` (`6.87 ms` vs `6.95 ms`) at `107 / 120 / 439 t/s`; ABBA run `B2` saw a transient host-side jitter burst.)*

<details>
<summary>What is inside <code>nano-opt23</code> (<code>175c5d010</code>, 5 commits on <code>v0.12.0</code>, 11/11 parity PASS)</summary>

- Rebased cleanly onto upstream **Basalt `v0.12.0`** (`f3f0a0d9d`) in 5 commits (`0757ebcf1`, `54a56c746`, `648f016aa`, `45e84e1b4`, `175c5d010`).
- Ports gateless STQ-PAIR1/Hybrid experts + 16-lane AVX2 PAIR1 + PAIR1-to-MXFP8 dequant, per-layer mixed STQ-PAIR1 MTP + `sparse_down`, 97 MiB 1-bit Hadamard verify head, and `kPassChunks = 4` (single-pass 4-chunk `pp65536`).
- Inherits all `v0.12.0` `mistral5` prefill/loan/TC-GDP improvements (`+5.9%` on `pp32768`), `0d43b463c` fence, and `serve/`/`web/` fixes.

</details>

---

### 3. Qwen4-35B-A3B (`qwen4-opt10`)

`qwen4-opt10` (`fdec916c2`, based on `v0.12.0+` `f3f0a0d9d` + `BASALT_HOST_TUNE=znver3`) eliminates **90% of AVX2 YMM stack spills** in `nvfp4_avx2_rows.inc` (`kMaxT=4` + biased `+12` `vpmaddubsw`) and wipes out **240-464 B CUDA stack spills** across `kv_post_seg_kernel` and all 30 GDN `rec_block` layers (`STACK:0`). With `vram-reserve-mib: 384` and `max-running: 2`, it holds **6,602 VRAM experts** (`+173` over prod) while keeping the solo DFlash2 CUDA graph active (81 nodes, 78 PDL) and passing **51/51** CPU + GPU parity tests.

#### Synthetic (`basalt-bench`, cold paired ABBA with frozen expert profile & zero disk cache)

| Benchmark | **`qwen4-opt10` (`fdec916c2`)** *(prod)* | `f616ea7a65` baseline *(same ABBA)* | Delta |
|---|---:|---:|---:|
| **`pp16384`** (engine / wall) | **12,284.3 / 10,862.3 t/s** | 11,831.2 / 10,519.2 t/s | **+3.83% / +3.26%** |
| **`pp32768`** (engine / wall) | 12,665.5 / 11,803.5 t/s | 12,675.2 / 11,812.7 t/s | -0.08% / -0.08% |
| **`pp65536`** (engine / wall) | **12,524.3** / 12,020.9 t/s | 12,512.7 / 12,022.4 t/s | +0.09% / -0.01% |
| **`tg struct`** | **868.2 t/s** (`18.14 ms/w`) | 791.8 t/s (`20.02 ms/w`) | **+9.66% t/s · -9.40% ms/w** |
| **`tg prose`** | **226.0 t/s** (`9.34 ms/w`) | 213.6 t/s (`9.41 ms/w`) | **+5.81% t/s · -0.74% ms/w** |
| **`tg conv`** | 280.8 t/s (**`9.70 ms/w`**) | 283.3 t/s (`10.10 ms/w`) | -0.88% t/s · **-3.99% ms/w** |
| **`tg grammar`** | 277.8 t/s (**`10.85 ms/w`**) | 294.5 t/s (`11.50 ms/w`) | -5.66% t/s · **-5.63% ms/w** |

*(Every decode fixture runs faster per window on `qwen4-opt10`: **-0.74% to -9.40% ms/w**. `conv`/`grammar` raw t/s differences come from upstream v0.12.0's draft-acceptance change while per-window execution is 4-5.6% faster.)*

<details>
<summary>What is inside <code>qwen4-opt10</code> (<code>fdec916c2</code>, 51/51 parity PASS)</summary>

- Based on upstream `f3f0a0d9d` (`v0.12.0+`, including `ccda73a01` solo DFlash2 graph 128 MiB floor, `305cce563` `L2::128B`, `714ed48fb` `sm_120` decode opts) built with `BASALT_HOST_TUNE=znver3`.
- **`e431cbe5d`**: Plain-AVX2 (`!VNNI`) `nvfp4_avx2_rows.inc` `kMaxT=4` + biased `+12` `vpmaddubsw` dots (cuts YMM stack ops by `-90%`, `+6.7%` to `+17.3%` in `avx_bench`, 0-ULP bit-exact).
- **`fdec916c2`**: `kv_post_seg_kernel` `STACK:336 -> 0` (`REG:72 -> 48`), `gdn_window.cuh` `rec_kernel<16,8>` `REG:204 STACK:240 -> REG:168 STACK:0`, `rec_seg_kernel<16,8>` `STACK:240 -> 0`, `rec_pair_kernel<16,20,*>` `STACK:288/320 -> 0`, `rec_tree32_kernel<8>` `REG:255 STACK:464 -> REG:128 STACK:0`.
- Config wins: `--max-running 2 --vram-reserve-mib 384 --adapt-swaps 96 --adapt-every 4 --prefill auto:16384` (keeps `spec=16` intact and adds `+173` VRAM experts over prod).

</details>

---

## vs Basalt Community (395 Official Runs)

Compared against all official submissions in upstream [`docs/community/runs/`](docs/community/runs/) (`v0.12.0`):

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/community-rtx5060ti-dark.svg">
    <img src="assets/community-rtx5060ti-light.svg" alt="This fork vs Basalt v0.12.0 community benchmarks across 395 official runs" width="100%">
  </picture>
</p>

- **Qwen4-35B-A3B (`qwen4-opt10`)**: **#1 / 40** across all 5 metrics among single RTX 5060 Ti runs (`+11%` `pp16K`, `+13.6%` `pp64K`, `+8.5%` `conv`, `+7.8%` `prose`, `+66%` `struct` vs the fastest community 5060 Ti), faster than dual 2x RTX 5060 Ti in prefill and `struct`, and **#11 / 132** across all 16 GB desktop GPUs in `struct`.
- **Muse Glimmer 1.5 30B (`glimmer-opt-v18`)**: **#1 / 11** across all 16 GB desktop GPUs (`5060 Ti` / `5070 Ti` / `5080`) in prefill (**+36% faster than the top RTX 5080** thanks to the W4A4 FP4 STQ prompt path), and **#2 / 11** in `struct` (`709.2 t/s`). In `conv`/`prose`, 5070 Ti and 5080 stay ahead due to 2x wider GDDR7 bandwidth.
- **Mistral 5 Nano 95B (`nano-opt23`)**: **#1 / 9** single RTX 5060 Ti in `pp64K` (**+12.1%** via single-pass `kPassChunks=4`), and **#1 on PCIe 4.0 / DDR4**. The only two faster 5060 Ti rigs in `pp16K` and decode run PCIe 5.0 x8 (28.8 GB/s) + DDR5 (`Ryzen 9 9900X` and `Core Ultra 9 285K`), roughly 2x our B550 PCIe 4.0 / DDR4 bandwidth.

> **Apples-to-apples note**: Official `basalt-bench --community` rows use the stock upstream engine and `kv=int8` preset (and upstream MXFP8 STQ for Glimmer). This fork combines `kv=nvfp4`, W4A4 STQ prefill, 0-spill patches, and `kPassChunks=4`, so fork numbers stay in this repo rather than being submitted as stock community PRs.

---

## What Worked vs What Broke

**Keep these:**
- `-DCMAKE_CUDA_ARCHITECTURES=120a` + `-DBASALT_HOST_TUNE=znver3` (or `-march=native` on other CPUs).
- Eliminating real register/stack spills directly in source (`nvfp4_avx2_rows.inc`, `kv_post_seg_kernel`, `gdn_window.cuh`) beat compiler-heuristic tricks every time.
- Single-pass `kPassChunks=4` + `#4203` prefill kernels on Nano (`+3.25%` `pp65536`), and `max-running=2` + `vram-reserve-mib=384` on Qwen4 (`+173` GPU experts while preserving `spec=16`).
- `pcie_aspm=performance`, Btrfs `chattr +C`, NVMe `read_ahead_kb=1024`, and `hugetlb=1` on **Glimmer only**.

**Skip these (tested, regressed or neutral):**
- `GLIBC_TUNABLES=glibc.malloc.hugetlb=1` on Nano or Qwen4. Causes heavy kernel THP compaction stalls (`69 s` load vs `23 s`) and can trip `systemd-oomd` under `app.slice`.
- Selective `namespace cutlass` `ptxas` symbol trick: audited across **all 3 models** (639 Glimmer instantiations + audited Nano & Qwen4 cliff kernels). On CUDA 13.4 `sm_120a`, Basalt's kernels are already `__launch_bounds__`-tuned; `+cutlass` either exploded spills or measured `~0.0%` once fan hysteresis was balanced.
- `--max-running 1` on Qwen4 (clamps `spec` from `16` down to `8` whenever experts spill to RAM).
- `--pool-workers 14` or `16` on an 8-core Ryzen 7 5700X (SMT thrashes L1/L2, `-10%` to `-18%`), and hard-pinning 8 workers to cores `0..7` on Nano (fights host/CUDA driver threads).
- `kChunk=3072` or `1024/1536`-row W4A4 strips on Glimmer (overflows GB206's 32 MiB L2).

---

## Quick Start

### Step 1: Build the branch you want

Needs CUDA 13+, CMake 3.24+, Ninja, and GCC 13+ (or use [`recipes/rtx-5060ti-16gb/scripts/build-docker.sh`](recipes/rtx-5060ti-16gb/scripts/build-docker.sh)). Swap `znver3` for `native` if you are not on Zen 3.

```bash
# Muse Glimmer 1.5 30B (glimmer-opt-v18, based on v0.12.0)
git clone -b glimmer-opt-v18 https://github.com/Tonours/basalt-rtx5060ti.git basalt-glimmer-v18
cd basalt-glimmer-v18
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASALT_BUILD_BENCH=ON \
  -DBASALT_MODELS=museglimmer -DCMAKE_CUDA_ARCHITECTURES=120a \
  -DCMAKE_CXX_FLAGS="-O3 -DNDEBUG -march=znver3 -mtune=znver3"
cmake --build build -j 10 --target basalt basalt-bench

# Mistral 5 Nano 95B-A7B (nano-opt23, based on v0.12.0)
git clone -b nano-opt23 https://github.com/Tonours/basalt-rtx5060ti.git basalt-nano-opt23
cd basalt-nano-opt23
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASALT_BUILD_BENCH=ON \
  -DBASALT_MODELS=mistral5 -DCMAKE_CUDA_ARCHITECTURES=120a \
  -DCMAKE_CXX_FLAGS="-O3 -DNDEBUG -march=znver3 -mtune=znver3"
cmake --build build -j 10 --target basalt basalt-bench

# Qwen4-35B-A3B (qwen4-opt10, based on v0.12.0)
git clone -b qwen4-opt10 https://github.com/Tonours/basalt-rtx5060ti.git basalt-qwen4-opt10
cd basalt-qwen4-opt10
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASALT_BUILD_BENCH=ON \
  -DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=120a -DBASALT_HOST_TUNE=znver3
cmake --build build -j 10 --target basalt basalt-bench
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
