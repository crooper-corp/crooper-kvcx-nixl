# Crooper KVCX-Engine™ — Inline RoPE KV-Cache Transport SDK (`NIXL` / `vLLM` / `CXL`)

**Evaluation SDK and host-side KV-cache transport adapter for disaggregated LLM serving**

The SDK uses a CPU library and exposes Python and C++ interfaces. Historical FPGA results and their measurement limits are listed below. UK Patent Pending `GB2628272.3`.

[![Website](https://img.shields.io/badge/crooper.net-Silicon_IP-0D0D10?style=flat-square&logoColor=white)](https://crooper.net)
[![Tier-1 FPGA Pilot](https://img.shields.io/badge/Alveo_U280_Pilot-40_Days_/_500M_Tokens-34D399?style=flat-square)](https://crooper.net/pilot)
[![Follow @crooper_corp](https://img.shields.io/badge/X-@crooper__corp-0D0D10?style=flat-square)](https://x.com/crooper_corp)

---

## Transport and measurement scope

A prefix edit changes the positions of otherwise shared tokens. The codec can use an existing reference and the position shift to predict the new keys. Compression and model accuracy depend on the input, precision mode and available reference.

The SDK's native frame format starts with `KVC2`. The RTL v2 link uses its own `0xC2` header and separate control information. Interoperability requires an explicit conversion layer and an end-to-end test. A successful round trip between two SDK endpoints validates the SDK format only.

## Archived model measurements

The tables below preserve earlier Linux benchmark results. Each run used one prompt and one edit. The byte counts cover the aligned shared suffix, with 128 tokens for Llama and 304 for the two DeepSeek runs. They exclude other prompt tokens and transport overhead outside the codec. The Llama similarity metric was taken at the first prediction. Multiple heads and layers describe the same example.

The original comparison used a clipped, uniformly spaced 8-bit baseline with an assumed one byte per element. The updated scripts use saturating E4M3FN with unit scale and round-to-nearest-even. The historical rows remain labelled with the original method until the large-model runs are repeated. LZ4 byte counts came from software compression.

### 1. Cross-Model Scaling (`Meta-Llama-3.1-8B` · `DeepSeek-R1-14B` · `DeepSeek-R1-32B`)

| Frontier Model (Live `BF16` Weights) | Depth / Real KV Tensors | LZ4 block | Zstd-3 (CPU) | Clipped linear 8-bit (`2.00×`) | **KVCX `0-ULP` Lossless** | **KVCX Outlier-Exact Hybrid** | **KVCX MXFP8 Residual** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Meta-Llama-3.1-8B-Instruct`** (`8.03B`) | `32L` · `512` (`16.78 MB`) | `1.00×` (`-0.3%`) | `1.27×` | `0.999184` cos | **`1.52×`** (`100%` exact) | **`3.51×`** (`0.999553` cos) | **`4.13×`** (`0.999443` cos) |
| **`DeepSeek-R1-Distill-Qwen-14B`** (`14.8B`) | `48L` · `768` (`59.77 MB`) | `1.00×` (`-0.1%`) | `1.28×` | `0.999418` (`92.5%` Top-1) | **`1.56×`** (`100%` exact) | **`3.51×`** (`0.999755`, **`100%` Top-1**) | **`4.12×`** (`0.999687`, `95%` Top-1) |
| **`DeepSeek-R1-Distill-Qwen-32B`** (`32.8B`) | `64L` · `1,024` (`79.69 MB`) | `1.00×` (`-0.2%`) | `1.28×` | `0.999555` (`+0.45` PPL) | **`1.58×`** (`100%` exact) | **`3.49×`** (`0.999900`, `+0.06` PPL) | **`4.12×`** (`0.999872`, `12.99` PPL) |

### 2. Full Breakdown — `DeepSeek-R1-Distill-Qwen-32B` (`64 Layers`, `RoPE θ = 1,000,000`, `Δpos = +56`)

| 64-Layer `32.8B` KV Transport Path | Encoded bytes | Compression Ratio | Byte reduction | `152K`-Vocab Cosine | `<think>` PPL | Top-1 Match |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| **1. NIXL / Mooncake Raw BF16** | `79,691,776` | `1.00×` | `0.0%` | `1.000000` | `13.223` | `100.0%` |
| **2. LZ4 block** | `79,834,798` | **`1.00×`** | **`-0.2%`** *(Expanded)* | `1.000000` | `13.223` | `100.0%` |
| **3. Zstd-3 (Host CPU Software)** | `62,373,494` | `1.28×` | `21.7%` | `1.000000` | `13.223` | `100.0%` |
| **4. Clipped linear 8-bit (estimated bytes)** | `39,845,888` | `2.00×` | `50.0%` | `0.999555` | `13.671` *(+0.448 drift)* | `95.0%` |
| **5. Crooper KVCX `[BF16 0-ULP Lossless]`** | **`50,435,443`** | **`1.58×`** | **`36.7%`** | **`1.000000`** | **`13.223`** | **`100.0%`** *(1,024/1,024 bit-exact)* |
| **6. Crooper KVCX `[Outlier-Exact Hybrid]`** | **`22,834,379`** | **`3.49×`** | **`71.3%`** | **`0.999900`** | **`13.285`** | **`95.0%`** |
| **7. Crooper KVCX `[MXFP8 Wire Residual]`** | **`19,353,563`** | **`4.12×`** | **`75.7%`** | **`0.999872`** | **`12.990`** | **`95.0%`** |

The separate cold-start example reported 1.37× in BF16 mode and 4.12× in MXFP8 hybrid mode with a null reference. Both numbers describe that example.

---

## Archived FPGA implementation

The project archive in `docs/vivado_proof/reports` contains these out-of-context results for the full-duplex top on Alveo U280.

| Historical measurement | Reported value | Source |
| --- | --- | --- |
| Constrained clock | 278.94 MHz, WNS 0.000 ns, WHS +0.009 ns | `fd_closed_live_timing_summary.rpt` |
| Resources | 146,708 CLB LUTs, 97,996 CLB registers, 276 DSPs | `fd_closed_live_utilization.rpt` |
| Routing status | Partially routed, 21 warnings | `fd_closed_live_drc.rpt` |

The timing summary lists 7,478 inputs and 3,714 outputs without delay constraints. The separate 400 MHz run recorded WNS −2.094 ns in `synth/reports/kvcx_v2_fullduplex_top_postroute_timing_summary_400mhz.rpt`. Updated RTL needs a fresh build, interface constraints, clock-domain crossing review and board tests before reporting frequency, latency or power.

---

## Installation and benchmark

From the SDK directory, use `python -m pip install .` or build a wheel with `python -m pip wheel . --no-deps`. The platform wheel includes the matching library under `crooper_kvcx/_native` for Linux x86-64 or Windows x64. Building requires setuptools 70.1 or newer. The installed wrapper uses Python's standard library.

For an offline RAW check, use `KvcxEngine(auto_activate=False)` and request `KVCX_MODE_RAW_BF16`. The benchmark below uses the evaluation workflow. Check the return status, requested mode and effective mode in each row. A RAW fallback measures RAW transport.

```bash
git clone https://github.com/crooper-corp/crooper-kvcx-nixl.git
cd crooper-kvcx-nixl
python benchmarks/rope_kv_shootout.py
```

### Python (`vLLM` / `SGLang` / `PyTorch`) Integration

```python
from crooper_kvcx import (
    KvcxEngine,
    KVCX_MODE_BF16_LOSSLESS_0ULP,
    KVCX_MODE_OUTLIER_EXACT_HYBRID,
    KVCX_MODE_FP8_RESIDUAL,
)

engine = KvcxEngine(auto_activate=True)  # Auto-binds 40d / 500M-token Ed25519 evaluation lease

wire_bytes, actual_mode, rc = engine.compress_bf16_bytes(
    kv_bf16_bytes=cur_kv_u16.tobytes(),
    n_tokens=304,
    head_dim=128,
    mode=KVCX_MODE_OUTLIER_EXACT_HYBRID,
    ref_kv_bf16_bytes=ref_kv_u16.tobytes(),  # Pass None for Cold Turn-1 Stateless mode
    delta_pos=56,                            # Prefix-edit shift (+56 inserted tokens)
    rope_theta=1000000.0,                    # e.g. 1e6 (DeepSeek-R1/Qwen2.5) or 5e5 (Llama-3.1)
)

reconstructed_bf16, frame_mode, rc = engine.decompress_bf16_bytes(
    wire_bytes=wire_bytes,
    n_tokens=304,
    head_dim=128,
    ref_kv_bf16_bytes=ref_kv_u16.tobytes(),
    delta_pos=56,
    rope_theta=1000000.0,
)
```

### C++17 adapter for NIXL integrations

Include [the C API](include/kvcx_api.h) and [the adapter](plugins/nixl/nixl_kvcx_backend.hpp). Link the matching native library. The caller owns the buffers and submits the resulting frame to its transport after checking the status and effective mode.

```cpp
#include "plugins/nixl/nixl_kvcx_backend.hpp"

auto pack_kv(const uint16_t* current, const uint16_t* reference,
             std::vector<uint8_t>& frame, uint32_t& effective_mode) {
    crooper::nixl::NixlKvcxBackend transport;
    crooper::nixl::KvTransferDescriptor desc{
        current, reference, 304, 128, 56, 1000000.0f,
        KVCX_MODE_OUTLIER_EXACT_HYBRID
    };
    return transport.packForRdmaSend(desc, frame, &effective_mode);
}
```

Pass both expected dimensions as the final two arguments of `unpackFromRdmaRecv` for an exact shape check. For the example above they are `304, 128`. Capacity is specified in BF16 elements. Use the decoded buffer only after a successful return.

---

## Precompiled Binary Integrity (`SHA-256`)

| Platform | Binary Path | Size | SHA-256 Checksum |
| :--- | :--- | ---: | :--- |
| **Linux `x86_64`** (glibc `2.31+`) | [`bin/linux-x64/libkvcx_core.so`](bin/linux-x64/libkvcx_core.so) | `324.5 KB` | `24fb6388d40e14ff3e704524a62a8fd08fa80085d93fd3edba21b7acdcd1e5dd` |
| **Windows `x64`** | [`bin/win-x64/kvcx_core.dll`](bin/win-x64/kvcx_core.dll) | `312.0 KB` | `9fbb764d61212838e51fde08af91e8dba85612e43388185305653a94659332b2` |

---

## Evaluation Terms & Tier-1 FPGA / ASIC RTL Licensing

* **Open-Source Wrappers (`include/`, `plugins/`, `python/`, `benchmarks/`):** Licensed under **BSD-3-Clause** for frictionless integration into `NIXL`, `vLLM`, `SGLang`, and `Mooncake`.
* **Evaluation Binaries (`bin/`):** Governed by a hardware-bound (`Host-DNA` + `Ed25519`) **40-Calendar-Day / 500,000,000 KV-Token** non-commercial evaluation gate. Upon expiration, the binary cleanly falls back to `1.00×` uncompressed BF16 pass-through (zero production crashes).
* **40-Day Encrypted `AMD Alveo™ U280 / U250` Hardware Pilot (Zero Upfront Paper NDA):** [https://crooper.net/pilot](https://crooper.net/pilot)
* **SmartNIC / DPU / CXL Controller ASIC RTL Licensing (`Tier-2` / `Tier-3`):** `pilot@crooper.net` · `legal@crooper.net`
* **Interactive KV Bottleneck Simulator & Architecture Brief:** [https://crooper.net](https://crooper.net) · [@crooper_corp](https://x.com/crooper_corp)
