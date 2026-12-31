# RTX 5060 Ti 16 GB (Blackwell `sm_120a`) + Zen 3 — Basalt Recipes & Benchmarks

Sanitized configs, systemd units, OS tuning, and paired ABBA benchmarks for **Muse Glimmer 1.5 30B**, **Mistral 5 Nano 95B-A7B**, and **Qwen4-35B-A3B** on a single **NVIDIA RTX 5060 Ti 16 GB** built on [jesdga95/basalt](https://github.com/jesdga95/basalt) (MIT License).

---

## 1. Files in This Directory

- `configs/basalt_glimmer_config.json`: Muse Glimmer 1.5 30B (`262K x 2`, `nvfp4` KV, `spec: 16`, `vram-reserve-mib: 256`, dynamic vision).
- `configs/basalt_nano_config.json`: Mistral 5 Nano 95B-A7B (`262K x 1`, `fp8` KV, `spec: 6`, `max-running: 1`, `vram-reserve-mib: 128`, `ram-reserve-mib: 512`).
- `configs/basalt_qwen4_config.json`: Qwen4-35B-A3B (`262K x 2`, `nvfp4` KV, `spec: 16`, `max-running: 2`, `vram-reserve-mib: 384`, `adapt-swaps: 96`, `prefill: auto:16384`, `ple-io: ram`, dynamic vision).
- `profiles/mtp-weighted.prof`: Expert residency profile for Mistral 5 Nano.
- `systemd/basalt-glimmer.service`, `systemd/basalt-nano.service`, `systemd/basalt-qwen4.service`: Portable `%h` user units (`CPUWeight=300`, `IOWeight=300`, `LimitMEMLOCK=infinity`; `hugetlb=1` ON for Glimmer only, `UnsetEnvironment=GLIBC_TUNABLES` on Nano and Qwen4).
- `os/99-basalt-os-opt.conf`, `os/99-nvme-readahead.rules`: Persistent `pcie_aspm=performance`, THP `defer+madvise`, and NVMe `read_ahead_kb=1024`.
- `scripts/build-docker.sh`: Reproducible CUDA 13.4 Docker build helper (`basalt-builder:cu13.4`).

---

## 2. Optimized Branches in This Fork

All three branches are rebased onto upstream `jesdga95/basalt` `d7cbd8344` (+124 post-10WH commits) plus all 9 merged `10WH (10x Win Hunt)` PRs (`Risk: Low`):

| Branch | Target Model | Key Verified Changes | Verification |
|---|---|---|---|
| **[`glimmer-opt-v22`](../../tree/glimmer-opt-v22)** (`f9a44b4ff`) | **Muse Glimmer 1.5 30B** | Upstream `d7cbd8344` (`#3449` direct cross-slot KV copy `-55%` TTFT, parked-restore room wait) + `DraftSlab` (`-32 MiB` VRAM) + 10WH PRs `#2/#4/#5/#8` (MXFP8 SWA prefill, `RG=16`, W4A4 STQ, `mr=3..4` packed drafts) | **6/6 tests + BF16 KLD gate PASS** |
| **[`qwen4-opt14`](../../tree/qwen4-opt14)** (`06ff26e8f`) | **Qwen4-35B-A3B** | Upstream `d7cbd8344` (`e390f8860` fused single-GPU router/shared gate, `b3e85a126` NVFP4 DFlash 2 spare-row verify, `eb703d591`) + 10WH PRs `#2/#3/#5/#7/#9` (batch GDN/QSA fusion `-16.5% ms/w`, 32-col `i8p_vhead`, 0-spill AVX2/CUDA, `BASALT_HOST_TUNE=znver3`) | **3/3 parity PASS** |
| **[`nano-opt28`](../../tree/nano-opt28)** (`74922f92d`) | **Mistral 5 Nano 95B-A7B** | Upstream `d7cbd8344` (`8d458785a` lone-slot 16-row copies on `mr>=2`, `7b156b7cd`) + 10WH PRs `#1/#2/#5/#6/#7` (`kPassChunks=4`, `DecodeCopies` +172 MTP, AVX2 streaming `W_down` `0.00 s` stall, `finish_reads` guard) | **5/5 unit/parity PASS** |

---

## 3. Final Benchmarks Summary (`basalt-bench --seed 42`, 180 W)

See the [root README](../../README.md) for the complete hardware table, live coding telemetry, community rankings (793 official runs), and installation steps.

- **Muse Glimmer 1.5 (`glimmer-opt-v22`, `max-running: 3`)**: `pp16384` `5,213`, `pp65536` `4,582`, `pp131072` `3,903`, solo `conv` `162.4` / `prose` `121.4` / `struct` `711.9`, `4x` conc `conv 356.0` / `prose 288.6` / **`struct 802.5 t/s`**, `14,023 MiB` VRAM (`1,879 MiB` free).
- **Qwen4-35B-A3B (`qwen4-opt14`)**: `pp16384` **`12,945`**, `pp65536` `12,836`, `pp131072` `12,619`, solo `conv` **`321.3`** / `prose` `241.9` / `struct` **`884.4`** / `grammar` **`329.7`**, `4x` conc **`15.44 ms/w`** (`-16.5%`).
- **Mistral 5 Nano (`nano-opt28`, `0%` SSD)**: `pp16384` **`4,142`** (`+13.4%`), `pp65536` `6,057`, solo `conv` **`107.8`** / `prose` `112.3` / `struct` **`409.9`**, `2x` conc `134.7 t/s` (`TTFT 0.845 s`, `-15%`).
