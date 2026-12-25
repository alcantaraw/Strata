# 2x RTX 3060 (sm_86) — NemoChonk-Nano-95B-A7B Benchmark Ledger

Empirical tuning ledger collected on `videoserver` (2x RTX 3060 12 GB, CUDA 13.5, `sm_86`).

## Hardware & Setup

- **GPUs:** 2x NVIDIA RTX 3060 12 GB (`sm_86`, 28 SMs each, 2 MiB L2)
  - GPU 1 (`06:00.0`): PCIe 4.0 x16 (peer device)
  - GPU 0 (`04:00.0`): PCIe 3.0 x4 (host/primary)
- **Host:** 16 CPU threads, 46 GiB DDR4, measured pinned H2D link `26.5 GB/s`
- **Model:** `NemoChonk-Nano-95B-A7B-Compact.strata` + `NemoChonk-Nano-95B-A7B-DMTP5.strata`
  - Pool layout: GPU1 10.11 GiB (4,054 experts) + GPU0 POOL 5.20 GiB (2,721 hot + 128 scratch, elastic VMM) + pinned RAM 16.00 GiB + pageable RAM 4.61 GiB
- **Base flags:** `--serve --peer-device 1 --peer-pool --ctx 131072 --ram-gib 16`
- **Workloads (`temp=0`):**
  - `short`: 45 prompt / 256 new, `reasoning_effort=high` (Python LRU cache)
  - `long`: 3,816 prompt / 128 new, `reasoning_effort=low` (summarize 140 Python funcs)
  - `edit`: 1,503 prompt / 192 new, `reasoning_effort=low` (refactor repetitive handlers)
  - `series`: 100 prompt / 192 new, `reasoning_effort=low` (20-item numbered JSON/Python list)

## Baseline Progression (Stock `0.1.94` → Production Stack)

| Stage | Short (`tok/s`) | Long (`tok/s`) | Edit (`tok/s`) | Series (`tok/s`) |
|---|---:|---:|---:|---:|
| Stock `0.1.94` 1x 3060 | — | 49.70 (pp 150.4) | — | — |
| Stock `0.1.94` 2x 3060 P2P | — | 54.34 (pp 304.6) | — | — |
| `NCX_CACHE_BIAS=0.06` + `NCX_SPEC_CPU=1` (R1) | 64.44 | 74.89 | 99.81 | — |
| `+ NCX_MTP_HOT_EXPERTS=256` + `NCX_CPU_EXPERTS=16` (R4) | 74.24 | 81.69–84.83 | 115.18–116.80 | 112.63 |
| **Final PRD (`+ NCX_W1R=4 NCX_W2P=2`, R5)** | **75.83** | **84.14–85.78** | **117.77–119.57** | **110.80–113.50** |

## Round 0 — `NCX_CACHE_BIAS` Router Tie-Break Sweep

| Bias | Short (`tok/s`) | Short agree | Long (`tok/s`) | Long agree |
|---:|---:|---:|---:|---:|
| `0.00` | 54.28–55.17 | 100% | 53.49–54.33 | 100.0% |
| `0.01` | 54.83 | 22.3% | 56.09 | 75.8% |
| `0.02` | 55.10 | 22.7% | 59.06 | 100.0% |
| `0.04` | 57.38 | 21.1% | 63.40 | 100.0% |
| `0.05` | 58.86 | 22.7% | 65.79 | 100.0% |
| **`0.06`** | **60.56** | 13.7% | **67.64** | **100.0%** |
| `0.07` | 61.20 | 13.7% | 66.64 | 34.4% |
| `0.08` | 63.85 | 14.5% | 67.33 | 34.4% |

## Round 1 — Zero-Rebuild Knobs (with `NCX_CACHE_BIAS=0.06`)

| Config | Short (`tok/s`) | Long (`tok/s`) | Edit (`tok/s`) | Agreement vs base (long / edit) |
|---|---:|---:|---:|---|
| `base` | 59.15 | 63.90 | 92.27 | — |
| **`spec_cpu` (`NCX_SPEC_CPU=1`)** | **64.44 (+8.9%)** | **74.89 (+17.2%)** | **99.81 (+8.2%)** | **100.0% / 100.0%** |
| `spec_tail` (`NCX_SPEC_TAIL=1`) | 58.40 (-1.3%) | 66.27 (+3.7%) | 89.88 (-2.6%) | 100.0% / 100.0% |
| `pf_on` (`NCX_PF=1`) | 58.97 (-0.3%) | 64.30 (+0.6%) | 92.01 (-0.3%) | 100.0% / 100.0% |
| `kv_q8` (`NCX_KV_TYPE=q8_0`) | 58.61 (-0.9%) | 59.51 (-6.9%) | 85.42 (-7.4%) | 21.9% / 10.0% |

Note: elastic VMM KV at 128K already avoids pre-allocating unused KV, so `q8_0` adds dequant overhead without increasing VRAM expert count (`vram_experts=2849`).

## Rounds 2–4 — `NCX_MTP_HOT_EXPERTS` x `NCX_CPU_EXPERTS`

| Config | Short (`tok/s`) | Long (`tok/s`) | Edit (`tok/s`) | Series (`tok/s`) |
|---|---:|---:|---:|---:|
| `r2_auto` (`NCX_CACHE_BIAS=0.06`) | 64.82 | 71.03 | 99.07 | — |
| `h128_c12` | 66.91 (+3.3%) | 80.68 (+7.3%) | 116.66 (+15.2%) | — |
| `h192_c12` | 69.05 (+6.6%) | 82.02 (+9.1%) | 115.30 (+13.9%) | — |
| `h128_c16` | 67.93 (+4.9%) | 81.55 (+8.4%) | 122.19 (+20.7%) | — |
| `h256_c16` | 74.24 (+8.5%) | 81.69–84.83 | 115.18–116.80 | 112.63 |

(MTP acceptance reached ~42–72% across workloads; `h256_c16` selected for highest short speed and 100% greedy agreement on long/edit.)

## Round 5 — Ampere 28-SM Kernel Shapes (`NCX_W1R` / `NCX_W2P`) & `propose_series`

| Config | Short (`tok/s`) | Long (`tok/s`) | Edit (`tok/s`) | Series (`tok/s`) | Agreement vs `prod_base` (long/edit/series) |
|---|---:|---:|---:|---:|---|
| `prod_base` (`2x2`) | 72.00 | 83.79 | 119.90 | 112.63 | — |
| `new_w4p4` | 71.67 (-0.5%) | 89.45 (+6.8%) | 115.37 (-3.8%) | 107.86 (-4.2%) | 100% / 100% / 18.8% |
| **`new_w4p2`** | **76.90 (+6.8%)** | **85.68 (+2.3%)** | **119.57 (-0.3%)** | **119.22 (+5.9%)** | **100% / 100% / 100%** |

### Negative A/B — `SuffixDrafter::propose_series()` (not kept)

| Config (`W1R=4, W2P=2`) | Short | Long | Edit | Series |
|---|---:|---:|---:|---:|
| **`w4p2_noseries`** | **73.69** | **85.79** | 119.41 | 110.80 |
| `w4p2_series` | 70.35 (-4.5%) | 77.48 (-9.7%) | 119.47 (+0.0%) | 113.39 (+2.3%) |

`propose_series` was bit-exact but only helped periodic series (+2.3%) while competing with DMTP-5 on short/long; not enabled.

## Round 6 — Negative A/B: GPU Active-Pair Filter for Non-Graph Prefill (not kept)

| Config (`W1R=4, W2P=2`) | Short | Long | Edit | Series | Prefill long / edit (`tok/s`) |
|---|---:|---:|---:|---:|---|
| **`filter_off`** | **75.83** | **84.14** | **117.77** | **113.50** | **1586 / 1528** |
| `filter_on` | 70.74 (-6.7%) | 81.24 (-3.5%) | 115.54 (-1.9%) | 106.12 (-6.5%) | 1543 / 1478 |

Reason: host `cudaStreamSynchronize` per layer to read the filtered count serialized the async GPU0/GPU1 prefill pipeline, and non-deterministic `atomicAdd` pair ordering altered grouped-prefill numerics (`ag < 100%`). Reverted.

Trunk fetch-ahead audit: `k_gemv_q8f` already issues weight `uint4` loads before the activation prologue (upstream already implements weight fetch-ahead).

## Final Production Environment Stack

```bash
NCX_CACHE_BIAS=0.06 NCX_SPEC_CPU=1 NCX_MTP_HOT_EXPERTS=256 NCX_CPU_EXPERTS=16 NCX_W1R=4 NCX_W2P=2 strata-nemochonk --serve --model NemoChonk-Nano-95B-A7B-Compact.strata   --dmtp5 NemoChonk-Nano-95B-A7B-DMTP5.strata   --ctx 131072 --ram-gib 16 --peer-device 1 --peer-pool
```

## Deployment Note (CUDA 13.5 `DT_RPATH = $ORIGIN`)

A custom CUDA 13.5 build embeds `DT_RPATH=$ORIGIN:$ORIGIN/lib:/usr/local/cuda-13.5/targets/x86_64-linux/lib`. When placing the binary in an older engine directory that bundles CUDA 13.0 `libcudart.so.13` / `libcublas.so.13`, `$ORIGIN` overrides `LD_LIBRARY_PATH` and mixing 13.0/13.5 libraries triggers a SIGSEGV on first cuBLAS GEMM. Symlinking those `.so.13` files to `/usr/local/cuda/lib64/` (or installing the binary in a matching CUDA 13.5 directory) resolves it.
