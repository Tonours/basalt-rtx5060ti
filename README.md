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
    <img src="assets/benchmarks-rtx5060ti-light.svg" alt="Basalt RTX 5060 Ti 16 GB Final Benchmarks (10WH): Qwen4-35B, Muse Glimmer 1.5, Mistral 5 Nano" width="100%">
  </picture>
</p>

All three models run on the same 16 GB GPU (180 W, zero SSD spill). Pick the branch that matches your workload:

| Model | Memory Split | Prod Branch | Prefill (`pp16K-64K`) | Solo Decode (`conv` / `struct`) | Concurrent (`4x` / `2x`) | Pick this for |
|---|---|---|---|---|---|---|
| **Muse Glimmer 1.5 30B** | **100% VRAM** (`~14.0 GiB`, `1,879 MiB` free at `mr=3`) | [`glimmer-opt-v22`](https://github.com/Tonours/basalt-rtx5060ti/tree/glimmer-opt-v22) *(`d7cbd8344` + 10WH)* | `4,582 - 5,213 t/s` | `162.4 / 711.9 t/s` *(244-325 t/s live coding)* | **`356.0 / 802.5 t/s`** (`4x`, `-55%` TTFT) | Daily local coding agent (`low` or `xhigh` thinking + vision, `mr=3`) |
| **Qwen4-35B-A3B** | **GPU + RAM** (`10.9 GiB` VRAM / `6,602` experts + RAM) | [`qwen4-opt14`](https://github.com/Tonours/basalt-rtx5060ti/tree/qwen4-opt14) *(`d7cbd8344` + 10WH)* | `12,836 - 12,945 t/s` | `321.3 / 884.4 t/s` *(grammar `329.7`)* | **`593.2 t/s`** (`4x`, `15.4 ms/w`) | Highest raw hybrid MoE speed & multi-session throughput |
| **Mistral 5 Nano 95B-A7B** | **GPU + RAM** (`9.3 GiB` VRAM / `3,159` experts + `45.6 GiB` RAM) | [`nano-opt28`](https://github.com/Tonours/basalt-rtx5060ti/tree/nano-opt28) *(`d7cbd8344` + 10WH)* | `4,142 - 6,057 t/s` *(6,622 peak)* | `107.8 / 409.9 t/s` | **`134.7 t/s`** (`2x`, `-15%` TTFT) | Larger 95B MoE on 64 GB RAM (also tested in `IQ3_XXS`) |

```text
+-------------------------------------------------------------------+
|  Single RTX 5060 Ti (16 GB VRAM)  +  64 GB DDR4 RAM  +  0% SSD    |
+-------------------------------------------------------------------+
|                                                                   |
|  Muse Glimmer 1.5 30B   [  14.0 GiB VRAM (weights + 262Kx2 KV) ]  |
|                         100% on GPU, MXFP8 SWA + RG=16 + 4x batch |
|                                                                   |
|  Qwen4-35B-A3B          [ 10.9G GPU exp (6,602/10,240) ] + [ RAM ]|
|                         262Kx4 NVFP4 KV, async loan, batch GDN/QSA|
|                                                                   |
|  Mistral 5 Nano 95B     [ 4.3G dense + 9.3G GPU exp ] + [ 46G RAM]|
|                         2,987 + 172 MTP GPU experts, 0.00s permute|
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

### 1. Muse Glimmer 1.5 30B (`glimmer-opt-v22`, `d7cbd8344` + 10WH)

`glimmer-opt-v22` (`f9a44b4ff`, rebased onto upstream `d7cbd8344` + PRs `#2`, `#4`, `#5`, `#8`) integrates **direct cross-slot positional KV copy (`#3449`)** (**-55% `4x` TTFT `0.53 s -> 0.24 s`**, **+122% shared-prefix prefill `2,719–3,582 t/s`**), **parked-conversation restore room wait (`27a0f6a67`/`d7cbd8344`)**, and **`DraftSlab` STQ drafter packing (`-32 MiB` real VRAM**, `14,023 MiB` used / `1,879 MiB` free at `max-running: 3`), on top of **MXFP8 E4M3 SWA prefill** (`39/52` layers), **`RG=16` decode attention**, and **`mr=3..4` packed STQ drafts**. Passes 6/6 CPU+GPU parity/state tests and the official 20,894-row BF16 quality gate (`ΔKLD = +0.00071`).

Pack: `Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50-Dft2.50.basalt` (`13.86 GiB` disk, `14,023 MiB` VRAM, `1,879 MiB` free with `max-running: 3` × `262K` `nvfp4` KV + DFlash2 + dynamic vision).

#### Synthetic (`basalt-bench --kv nvfp4 --seed 42`, 180 W)

| Engine & Pack | KV / Slots | `pp16384` | `pp65536` | `pp131072` | `tg conv` | `tg prose` | `tg struct` | `4x conc` (`conv` / `struct`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`glimmer-opt-v22` (`d7cbd8344` + 10WH)** *(prod)* | `nvfp4`, `mr=3..4` | **5,213** | **4,582** | **3,903** | **162.4** | **121.4** | **711.9** | **356.0 / 802.5** *(-55% TTFT)* |
| `glimmer-opt-v21` (`663fdfac4` + 10WH) | `nvfp4`, `mr=4` | 5,209 | 4,585 | 3,910 | 161.7 | 120.6 | 704.2 | 355.2 / 783.1 |
| `glimmer-opt-v19` Stock `STQ-3.00` *(pre-10WH)* | `nvfp4`, `mr=4` | 4,996 | 4,409 | 3,778 | 152.5 | 118.2 | 709.0 | 340.6 / — |
| `glimmer-opt-v18` (`v0.12.0` + STQ-3.00) | `nvfp4`, `262K x 2` | 4,981 | 4,394 | — | 150.4 | 117.1 | 709.2 | — |
| Nest-LLM `1e0c0b6` `STQ-3.50` (`nvfp25_mix`) | `int8`, `262K x 1` | 2,033 | 1,719 | — | 108.1 | 78.9 | 507.3 | — |

*(All throughput numbers in `t/s`. Cold engine ready in `2 s` in bench / `6.9 s` full HTTP server startup.)*

#### Live Coding Agent Telemetry (HTTP Server)

Measured on full 3D WebGL + fullstack TypeScript/SQLite coding runs (`262K x 2`, `thinking-loop-tokens: 32`):

| Build & Thinking Mode | Turns / Tokens | Avg `tg` | Median `tg` | Peak `tg` | DFlash2 `acc` / `dl` | KV Hit | Loops / Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Stock `v16` (`xhigh`)** *(prod mode)* | 436 / 319,045 | **243.6 t/s** | **279.5 t/s** | 589.4 t/s | 51.1% (`8.3`) | **96.8%** | **0 / 0** |
| **Stock `v16` (`low`)** | 224 / 63,872 | **325.5 t/s** | **313.0 t/s** | **633.5 t/s** | **58.7% (`9.2`)** | 95.7% | **0 / 0** |
| Unbound `v14` (`low`) | 167 / 57,470 | 290.3 t/s | 269.9 t/s | 573.6 t/s | 51.4% (`8.2`) | 93.6% | 0 / 0 |

<details>
<summary>What is inside <code>glimmer-opt-v21</code> (PRs #2, #4, #5, #8, BF16 quality gate PASS)</summary>

- **PR #8 (`attn_prompt_fp8_swa.cu` + `RG=16`)**: MXFP8 E4M3 sliding-window attention prefill across 39/52 layers + `RG=16` decode attention. Validated against the official `ref_glimmer15_bf16_assistant.safetensors` reference (`21` conversations / `20,894` rows): `kld_mean 0.073120 -> 0.073830` (`+0.00071 < 0.11× SE`), `top1 91.93% -> 91.81%`, `ppl_q 1.2721 -> 1.2724`.
- **PR #4 (Batch `vhead` + packed STQ drafts)**: Batch `vhead` screening, `mr=3..4` packed STQ drafts (cuts `4x` batch windows from `477 -> 402`), event cross-stream sync, `kBeside=202048`.
- **PRs #2 & #5 (Core/Serve)**: **6.3x** faster server cold start (skip `getfqdn('0.0.0.0')`), **188x** faster dropped-client recovery (`339.3 ms -> 1.8 ms`), **6.0x** faster RAM park (`THP`), **910x** faster `Assembler.snapshot()`, **1.55x** parallel disk checkpoint writes.
- Preserves all `v18` wins: 12-warp `attn_prompt_fp4` (`REG:160, STACK:0`), single-read STQ prompt scales, `L2::128B` + `evict_first` on T16/T32 decode weights, solo `draft_commit` CUDA graph, and `kChunk=2304` (GB206 L2 fit).

</details>

---

### 2. Qwen4-35B-A3B (`qwen4-opt14`, `d7cbd8344` + 10WH)

`qwen4-opt14` (`06ff26e8f`, rebased onto upstream `d7cbd8344` + PRs `#2`, `#3`, `#5`, `#7`, `#9`) combines upstream's **single-GPU dm routing / plan / xh16 / shared-gate fusion (`e390f8860`)**, **DFlash 2 spare-row verification on NVFP4 KV (`b3e85a126`)**, and zero-copy borrowed-slot lend/sleep/wake (`eb703d591`) with our full 10WH stack (**30-layer batch GDN fusion**, **10-layer batch QSA**, **32-col screened `i8p_vhead`**, **async `loan_return_`**, bucketed batch verify graphs, 0-spill AVX2/CUDA). Every solo metric hits an all-time high (**`pp16384 12,945`**, **`tg conv 321.3`**, **`tg struct 884.4`**, **`tg grammar 329.7 +18%`**), and `4x` concurrent drops from `18.50 -> 15.44 ms/window` (**-16.5% per window**).

#### Synthetic (`basalt-bench --max-running 2 --vram-reserve-mib 384 --adapt-swaps 96 --adapt-every 4 --kv nvfp4 --ple-io ram --spec 16 --exp df2_draw_temp=0 --seed 42`, 180 W)

| Engine & Branch | `pp16384` | `pp65536` | `pp131072` | `tg conv` | `tg prose` | `tg struct` | `tg grammar` | `4x conc` (`ms/w`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`qwen4-opt14` (`d7cbd8344` + 10WH)** *(prod)* | **12,945** *(+3.0%)* | **12,836** | **12,619** | **321.3** *(+6.6%)* | **241.9** | **884.4** *(+1.2%)* | **329.7** *(+18.0%)* | **593.2** *(**15.4 ms/w**, -16.5%)* |
| `qwen4-opt13` (`663fdfac4` + 10WH) | 12,571 | 12,839 | 12,571 | 301.5 | 241.1 | 873.8 | 279.5 | 630.1 *(18.5 ms/w)* |
| `qwen4-opt11` *(pre-10WH, `663fdfac4`)* | 11,273 | 12,413 | 12,346 | 298.6 | 238.9 | 871.9 | 279.0 | 598.6 |
| `qwen4-opt10` (`v0.12.0`, `fdec916c2`) | 12,284 | 12,524 | — | 280.8 | 226.0 | 868.2 | 277.8 | — |

<details>
<summary>What is inside <code>qwen4-opt13</code> (PRs #2, #3, #5, #9, 55/55 parity PASS)</summary>

- **PR #3 (Async loan return + batch verify graphs)**: Overlaps `loan_return_` with idle slots on `mr>1` (`pp16384 +11.5%`, `pp65536 +3.4%`), dynamic batch DFlash2 `B`, bucketed batch verify graphs (`32 -> 14`, `28 -> 12 MiB`), 1-row grammar rescore, fast H2D probe.
- **PR #9 (Batch GDN + QSA + 32-col `i8p_vhead`)**: Fuses 30 GDN layers (`180 -> 90` launches), fuses 10 QSA layers (`kv_pair + qhalf`), screens `i8p_vhead` (`32`-col), pushing `4x` concurrent decode to **`630.1 t/s`** (`+5.3%` decode / **`+8.9%` end-to-end `590.2 t/s`**).
- **PRs #2 & #5 (Core/Serve + Loader)**: Parallel GPU+RAM load (`-1 s` boot), 6.3x server startup, 188x cancel recovery, 6.0x THP park.
- Preserves `qwen4-opt10` wins: plain-AVX2 `nvfp4_avx2_rows.inc` (`-90%` YMM stack spills), `STACK:0` on `kv_post_seg_kernel` and `gdn_window.cuh`, `BASALT_HOST_TUNE=znver3`.

</details>

---

### 3. Mistral 5 Nano 95B-A7B (`nano-opt28`, `d7cbd8344` + 10WH)

`nano-opt28` (`74922f92d`, rebased onto upstream `d7cbd8344` + PRs `#1`, `#2`, `#5`, `#6`, `#7`) brings upstream's **lone-slot 16-row wide copies on `mr>=2` (`8d458785a`)**, host-KV stage loan sizing (`7b156b7cd`), route-tally reuse (`486ff4b9d`), and Mistral 5 think-phase/newline fixes on top of our 10WH stack (`kPassChunks=4`, `+172` partial-layer MTP `DecodeCopies`, `0.00 s` AVX2 streaming `W_down` permute, `ExpertTier::finish_reads` bounds guard). Boosts **`pp16384` to `4,142 t/s` (+13.4%)**, **`tg conv` to `107.8 t/s` (+2.8%)**, **`tg struct` to `409.9 t/s` (+6.4%)**, and cuts `2x` TTFT by `-15%` (`0.845 s`).

Pack: `Mistral-5-Nano-Preview-MXFP4-MtpSTQ250.basalt` (`51.4 GiB`, `fp8` KV `262K x 1-2`, `2,987 + 172` GPU experts, `0%` SSD spill) + [`profiles/mtp-weighted.prof`](recipes/rtx-5060ti-16gb/profiles/mtp-weighted.prof).

#### Synthetic (`basalt-bench --vram-reserve-mib 128 --ram-reserve-mib 512 --kv fp8 --spec 6 --pool-workers 8 --seed 42`, 180 W)

| Engine & Pack / Flags | `pp16384` | `pp65536` | `tg conv` | `tg prose` | `tg struct` | `2x conc` (`mr=2`) | Ready |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`nano-opt28` (`MXFP4`, `d7cbd8344` + 10WH)** *(prod)* | **4,142** *(+13.4%)* | **6,057** | **107.8** *(+2.8%)* | **112.3** | **409.9** *(+6.4%)* | **134.7** *(-15% TTFT)* | **27-28 s** |
| `nano-opt27` (`663fdfac4` + 10WH) | 3,652 *(4,000 peak)* | 6,199 *(6,622 peak)* | 104.9 *(113.1 warm)* | 119.3 | 385.2 | 138.4 | 26-28 s |
| `nano-opt25` *(pre-10WH, `663fdfac4`)* | 3,755 | 6,214 | 84.6 | 86.0 | 339.5 | 126.4 | 31 s |
| *Alt pack: `nano-opt27` + `GSQ-RCO IQ3_XXS` (`40.9 GiB`, PR `#5496`)* | ***4,776*** *(+27%)* | *5,240* | ***112.5*** *(`nvfp4`)* | *109.5* | *399.9* | ***140.0*** | ***19 s*** |
| *Ref: Nest-LLM `Zipf3-v2 27.5 GiB` (`s=6, r=192`)* | *2,662* | *2,726* | *119.1* | *122.3* | *391.0* | — | — |

> **MXFP4 vs `IQ3_XXS` (`PR #5496`) trade-off on Zen 3 AVX2**: Repacking Nano to `GSQ-RCO IQ3_XXS` shrinks RAM usage by **-14.1 GiB** (`31.4 GiB` RAM, `19 s` boot), adds `+1,392` VRAM experts (`82-86%` hit rate), and boosts `pp16384` by **+27%** (`4,776 t/s`), `tg conv` to `112.5 t/s`, and `2x` conc to `140.0 t/s`. However, on Zen 3 AVX2 without AVX-512, `IQ3_XXS` CPU dequant caps at `24.2 GB/s` vs `53.1-54.8 GB/s` for MXFP4, so **MXFP4 stays default** for highest `pp65536` (`6.2-6.6K t/s`) and highest precision, while `IQ3_XXS` is a great option if you want `31 GiB` RAM headroom.

<details>
<summary>What is inside <code>nano-opt27</code> (PRs #1, #2, #5, #6, #7, bit-exact parity PASS)</summary>

- **PR #1 (`mr>=2` VRAM + lazy reclaim + FP8 decode fix)**: Reverts `step_narrow_kernel` `-20%` FP8 decode regression, adds `+522` VRAM experts in `mr>=2`, lazy `all-RAM` `ExpertTier::reclaim()`, fast `probe_h2d_gbps`.
- **PR #6 (Partial-layer `DecodeCopies` + zero-spill AVX2)**: Drops `kDecodeCopiesGuard` (`512 -> 192 MiB`) to fit `+172` extra MTP VRAM experts, bit-exact AVX2 `sparse_down` (`0` YMM spills), parallel AVX2 `tanh` (`<=2 ULP`), `gdp_tc` step-down.
- **PR #7 (Zero-stall cold load)**: Bit-exact AVX2 `mxfp4_permute_down_colmajor` (`4.57x` L3-hot, streaming NT DRAM) overlapped per-layer with `Loader` (**`W_down` post-load stall `1.91 s -> 0.00 s` >100x**) + GPU/RAM parallel read overlap (`-3 s` cold boot).
- **PRs #2 & #5 (Core/Serve)**: Incremental Mistral5 `save_reusing_cells()`, 6.0x THP park, 6.3x server startup, 188x cancel recovery, 910x `Assembler.snapshot()`.

</details>

---

## 10WH (10x Win Hunt) Merged PRs

All 9 PRs below were benchmarked, parity-verified, hardened to **`Risk: Low`**, and merged into the production branches on this fork:

| PR | Scope | Key Win | Risk |
|---|---|---|---|
| [#2](https://github.com/Tonours/basalt-rtx5060ti/pull/2) | Serve startup & cancel | **6.3x** cold server start (`25.4s -> 4.0s`), **188x** dropped-conn recovery (`339ms -> 1.8ms`), THP `CheckpointPool` | Low |
| [#5](https://github.com/Tonours/basalt-rtx5060ti/pull/5) | Core park, disk & serve | **910x** `Assembler.snapshot()`, **9.1x** `ToolMarkupHold.push()`, **6.0x** RAM park THP, **1.55x** parallel disk save | Low |
| [#7](https://github.com/Tonours/basalt-rtx5060ti/pull/7) | Nano cold load | **>100x** `W_down` post-load permute stall (`1.91s -> 0.00s`), AVX2 streaming NT permute, parallel GPU+RAM load (`-3s`) | Low |
| [#1](https://github.com/Tonours/basalt-rtx5060ti/pull/1) | Nano `mr>=2` & FP8 fix | **+24% / +39%** `conv`/`prose` FP8 decode fix, `+522` `mr>=2` VRAM experts, lazy `all-RAM` reclaim | Low |
| [#6](https://github.com/Tonours/basalt-rtx5060ti/pull/6) | Nano `DecodeCopies` & AVX2 | `+172` partial-layer MTP VRAM experts, `0`-spill bit-exact AVX2 `sparse_down` + parallel AVX2 `tanh` | Low |
| [#3](https://github.com/Tonours/basalt-rtx5060ti/pull/3) | Qwen4 loan & batch graphs | **+11.5%** `pp16384` (`async loan_return_`), dynamic batch DFlash2 `B`, bucketed batch verify graphs (`32 -> 14`) | Low |
| [#9](https://github.com/Tonours/basalt-rtx5060ti/pull/9) | Qwen4 batch GDN/QSA/head | **+5.3%** `4x` conc decode (**+8.9%** e2e `590.2 t/s`), 30-layer GDN fusion (`180 -> 90` launches), 32-col `i8p_vhead` | Low |
| [#4](https://github.com/Tonours/basalt-rtx5060ti/pull/4) | Glimmer batch `vhead` & KV | **+4.3%** `4x` conc decode (`355.2 t/s`), `-12.8%` batch windows (`477 -> 402`), packed `mr=3..4` STQ drafts | Low |
| [#8](https://github.com/Tonours/basalt-rtx5060ti/pull/8) | Glimmer MXFP8 SWA & `RG=16` | **+4.3% / +6.0%** `pp16384` / `tg conv` (`5,209` / `161.7 t/s`), BF16 quality gate PASS (`ΔKLD +0.00071`) | Low |

---

## vs Basalt Community (793 Official Runs)

Compared against all **793 official submissions** in upstream [`docs/community/runs/`](docs/community/runs/) (`origin/main` `d7cbd8344`, 415 runs across these 3 models):

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/community-rtx5060ti-dark.svg">
    <img src="assets/community-rtx5060ti-light.svg" alt="This fork vs Basalt community benchmarks across 793 official runs" width="100%">
  </picture>
</p>

- **Qwen4-35B-A3B (`qwen4-opt14`)**: **#1 / 42** across all 5 metrics among single RTX 5060 Ti runs (`12,945` `pp16K`, `12,836` `pp64K`, `321.3` `conv`, `241.9` `prose`, `884.4` `struct` — beating the fastest other community 5060 Ti by `+17%` in `pp16K` and `+69%` in `struct`), faster than the **2x RTX 5060 Ti median** on all 5 metrics, and **#10 / 139** across all 16 GB desktop GPUs in `struct` (`#3 / 56` vs RTX 5070 Ti, above the RTX 5080 median).
- **Muse Glimmer 1.5 30B (`glimmer-opt-v22`)**: **#1 / 13** across all 16 GB desktop GPUs (`5070 Ti` / `5080`) in prefill (`5,213` `pp16K` / `4,582` `pp64K`, **+23% faster than the top RTX 5080** via W4A4 FP4 STQ + MXFP8 SWA prefill), **#4 / 13** in `struct` (`711.9 t/s`, above the 16 GB median), and `802.5 t/s` at `4x` concurrency (`-55%` TTFT via `#3449`).
- **Mistral 5 Nano 95B (`nano-opt28`)**: **#1 / 10** single RTX 5060 Ti in `pp64K` (`6,057 t/s`, beating even PCIe 5.0 x8 5060 Ti rigs via single-pass `kPassChunks=4`), and **#1 on PCIe 4.0 / DDR4** (`107.8` `conv`, `112.3` `prose`, `409.9` `struct`). The only 3 faster 5060 Ti rigs in `pp16K` and decode run PCIe 5.0 x8 (28.8 GB/s) + DDR5 (61–90 GB/s), roughly 2x our B550 PCIe 4.0 / DDR4 bandwidth.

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
# Muse Glimmer 1.5 30B (glimmer-opt-v22, d7cbd8344 + 10WH)
git clone -b glimmer-opt-v22 https://github.com/Tonours/basalt-rtx5060ti.git basalt-glimmer-v22
cd basalt-glimmer-v22
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASALT_BUILD_BENCH=ON \
  -DBASALT_MODELS=museglimmer -DCMAKE_CUDA_ARCHITECTURES=120a \
  -DCMAKE_CXX_FLAGS="-O3 -DNDEBUG -march=znver3 -mtune=znver3"
cmake --build build -j 10 --target basalt basalt-bench

# Qwen4-35B-A3B (qwen4-opt14, d7cbd8344 + 10WH)
git clone -b qwen4-opt14 https://github.com/Tonours/basalt-rtx5060ti.git basalt-qwen4-opt14
cd basalt-qwen4-opt14
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASALT_BUILD_BENCH=ON \
  -DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=120a -DBASALT_HOST_TUNE=znver3
cmake --build build -j 10 --target basalt basalt-bench

# Mistral 5 Nano 95B-A7B (nano-opt28, d7cbd8344 + 10WH)
git clone -b nano-opt28 https://github.com/Tonours/basalt-rtx5060ti.git basalt-nano-opt28
cd basalt-nano-opt28
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASALT_BUILD_BENCH=ON \
  -DBASALT_MODELS=mistral5 -DCMAKE_CUDA_ARCHITECTURES=120a \
  -DCMAKE_CXX_FLAGS="-O3 -DNDEBUG -march=znver3 -mtune=znver3"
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
