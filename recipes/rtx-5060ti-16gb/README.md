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

| Branch | Target Model | Key Verified Changes | Parity Suites |
|---|---|---|---|
| **[`glimmer-opt-v18`](../../tree/glimmer-opt-v18)** (`7479c5c56`) | **Muse Glimmer 1.5 30B** | **Basalt `v0.12.0`** (`f3f0a0d9d`) + 3 clean commits: full `v17` STQ-W4A4 stack, 12-warp `attn_prompt_fp4`, `L2::128B+evict_first`, `head_screen.exact`, solo `draft_commit` graph, `+234 MiB` free VRAM & full `524K` KV | **11/11 PASS** |
| **[`nano-opt23`](../../tree/nano-opt23)** (`175c5d010`) | **Mistral 5 Nano 95B-A7B** | **Basalt `v0.12.0`** (`f3f0a0d9d`) + 5 clean commits: STQ-PAIR1 MTP + 16-lane AVX2 PAIR1, 1-bit Hadamard verify head, `sparse_down`, `kPassChunks=4` single-pass 64K, `v0.12.0` prefill/TC-GDP (`+5.9%` `pp32768`) | **11/11 PASS** |
| **[`qwen4-opt10`](../../tree/qwen4-opt10)** (`fdec916c2`) | **Qwen4-35B-A3B** | **Basalt `v0.12.0`** (`f3f0a0d9d`) + 2 clean commits: `BASALT_HOST_TUNE=znver3` + plain-AVX2 `nvfp4_avx2_rows.inc` `kMaxT=4` biased `+12` (`-90%` YMM spills) + `STACK:0` on `kv_post_seg_kernel` and 30 GDN `rec_block` layers + `max-running=2`, `vram-reserve-mib=384` (`6,602` GPU experts) | **51/51 PASS** |

---

## 3. Paired ABBA Results Summary (`basalt-bench --seed 42`, 180 W)

See the [root README](../../README.md) for the complete hardware table, live coding telemetry, Nest-LLM references, and installation steps.

- **Muse Glimmer 1.5 (`glimmer-opt-v18` vs `v17`, warmed-up ABBA)**: `pp16384` `4,981.0`, `pp32768` `4,783.0`, `pp65536` `4,393.5`, `conv` `150.4` (`+0.80%`), `prose` `117.1`, `struct` `709.2`, **`+234 MiB` free VRAM (`2,145 MiB`)**, full `524,288` KV positions.
- **Mistral 5 Nano (`nano-opt23` vs `opt22`, paired ABBA)**: `pp16384` `4,284.0`, `pp32768` `6,602.5` (**`+5.9%`**), `pp65536` `6,276.5`, `conv` `102.5` (`107` clean), `prose` `109.5` (`120` clean), `struct` `419.0` (`439` clean, `dl 15.98`).
- **Qwen4-35B-A3B (`qwen4-opt10` vs `f616ea7a65`, cold paired ABBA)**: `pp16384` `12,284.3` eng / `10,862.3` wall (`+3.83% / +3.26%`), `pp32768` `12,665.5`, `pp65536` `12,524.3`, `struct` `868.2` (`+9.66%` / `-9.40% ms/w`), `prose` `226.0` (`+5.81%`), `conv` `9.70 ms/w` (`-3.99% ms/w`), `grammar` `10.85 ms/w` (`-5.63% ms/w`).
