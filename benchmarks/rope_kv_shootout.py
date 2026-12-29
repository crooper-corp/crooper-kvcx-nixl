#!/usr/bin/env python3
"""
===============================================================================
Crooper Silicon Systems — RoPE KV-Cache Wire Compression Benchmark Shootout
Target Ecosystems: NVIDIA Dynamo / NIXL, vLLM, SGLang, Mooncake, CXL 2.0/3.0
===============================================================================
Synthetic BF16 KV data, a software LZ4 block encoder, optional Zstd,
unscaled E4M3FN and the local KVCX binary. Ratios are measured from
the returned buffers. SDK timings include both calls on this host.
"""

import math
import random
import struct
import sys
import time
from pathlib import Path
from typing import List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from crooper_kvcx import (  # noqa: E402
    KvcxEngine,
    KVCX_MODE_BF16_LOSSLESS_0ULP,
    KVCX_MODE_OUTLIER_EXACT_HYBRID,
    KVCX_MODE_FP8_RESIDUAL,
)


def f32_to_bf16_u16(val: float) -> int:
    u32 = struct.unpack("<I", struct.pack("<f", val))[0]
    lsb = (u32 >> 16) & 1
    u32 = (u32 + 0x7FFF + lsb) & 0xFFFFFFFF
    return (u32 >> 16) & 0xFFFF


def bf16_u16_to_f32(b16: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (b16 & 0xFFFF) << 16))[0]


def apply_rope_pair(x0: float, x1: float, pos: int, pair_idx: int, head_dim: int, theta: float) -> Tuple[float, float]:
    freq = theta ** (-2.0 * pair_idx / head_dim)
    ang = pos * freq
    c, s = math.cos(ang), math.sin(ang)
    return (x0 * c - x1 * s, x0 * s + x1 * c)


def generate_realistic_rope_kv_window(
    n_tokens: int = 512,
    head_dim: int = 128,
    delta_pos_shift: int = 27,
    rope_theta: float = 500000.0,
    seed: int = 20261226,
) -> Tuple[bytes, bytes, List[float]]:
    """
    Generates a realistic Llama-3.1 / DeepSeek GQA KV-cache tensor pair:
      - ref_kv_bf16 : Cached Turn-1 KV tensor at token positions [0 .. n_tokens-1]
      - cur_kv_bf16 : Turn-2 KV tensor after a +27-token system/RAG prefix insertion
                      (positions shifted by +delta_pos_shift, with Attention-Sink
                      outlier spikes up to 44.0 on tokens 0..3 & channel outliers,
                      plus realistic attention contextual micro-drift).
    """
    rng = random.Random(seed)
    channel_scales = [rng.uniform(0.22, 1.15) for _ in range(head_dim)]
    # Realistic Transformer KV Attention-Sink outlier channels (1 dominant sink channel per 32-dim sub-block)
    outlier_dims = {3, 37, 71, 105}

    ref_u16: List[int] = []
    cur_u16: List[int] = []
    cur_f32: List[float] = []
    pairs = head_dim // 2

    for tok in range(n_tokens):
        for p in range(pairs):
            d0, d1 = 2 * p, 2 * p + 1
            base0 = rng.gauss(0.0, channel_scales[d0])
            base1 = rng.gauss(0.0, channel_scales[d1])
            # Massive Attention-Sink spikes on tokens 0..3 (characteristic of Llama-3 / DeepSeek heads)
            if tok < 4 and d0 in outlier_dims:
                base0 = rng.choice((-1.0, 1.0)) * rng.uniform(38.0, 54.0)
            if tok < 4 and d1 in outlier_dims:
                base1 = rng.choice((-1.0, 1.0)) * rng.uniform(38.0, 54.0)

            # Turn-1 Reference KV rotated at position `tok`
            r0, r1 = apply_rope_pair(base0, base1, tok, p, head_dim, rope_theta)
            b_r0 = f32_to_bf16_u16(r0)
            b_r1 = f32_to_bf16_u16(r1)
            ref_u16.append(b_r0)
            ref_u16.append(b_r1)

            # Turn-2 KV rotated at shifted position `tok + delta_pos_shift`
            # with realistic multi-turn contextual attention drift across normal tokens
            q_r0, q_r1 = bf16_u16_to_f32(b_r0), bf16_u16_to_f32(b_r1)
            c0, c1 = apply_rope_pair(q_r0, q_r1, delta_pos_shift, p, head_dim, rope_theta)
            b_c0 = f32_to_bf16_u16(c0)
            b_c1 = f32_to_bf16_u16(c1)
            if tok >= 4:
                # Natural contextual BF16 mantissa drift (~0..14 ULPs on most lanes, larger on active edits)
                r_draw = rng.random()
                if r_draw < 0.52:
                    b_c0 = max(0, min(0xFFFF, b_c0 + rng.randint(-6, 6)))
                    b_c1 = max(0, min(0xFFFF, b_c1 + rng.randint(-6, 6)))
                elif r_draw < 0.80:
                    b_c0 = max(0, min(0xFFFF, b_c0 + rng.randint(-45, 45)))
                    b_c1 = max(0, min(0xFFFF, b_c1 + rng.randint(-45, 45)))
            cur_u16.append(b_c0)
            cur_u16.append(b_c1)
            cur_f32.append(bf16_u16_to_f32(b_c0))
            cur_f32.append(bf16_u16_to_f32(b_c1))

    ref_bytes = struct.pack(f"<{len(ref_u16)}H", *ref_u16)
    cur_bytes = struct.pack(f"<{len(cur_u16)}H", *cur_u16)
    return cur_bytes, ref_bytes, cur_f32


def lz4_raw_block_compress(src: bytes) -> bytes:
    """
    Canonical standard LZ4 block compressor (4-byte hash table, 64KB sliding window,
    exact same byte-level match model implemented inside CXL / QAT hardware LZ4 engines).
    Zero external pip dependencies required.
    """
    n = len(src)
    if n < 16:
        return bytes([len(src) << 4]) + src
    ht = [-1] * 4096
    out = bytearray()
    anchor = 0
    i = 0
    limit = n - 12

    while i < limit:
        h = ((src[i] | (src[i + 1] << 8) | (src[i + 2] << 16) | (src[i + 3] << 24)) * 2654435761 >> 20) & 0xFFF
        ref = ht[h]
        ht[h] = i
        if ref >= 0 and (i - ref) <= 65535 and src[ref:ref + 4] == src[i:i + 4]:
            lit_len = i - anchor
            m_len = 4
            max_m = n - 5 - i
            while m_len < max_m and src[ref + m_len] == src[i + m_len]:
                m_len += 1
            ml_tok = min(m_len - 4, 15)
            ll_tok = min(lit_len, 15)
            out.append((ll_tok << 4) | ml_tok)
            if lit_len >= 15:
                rem = lit_len - 15
                while rem >= 255:
                    out.append(255)
                    rem -= 255
                out.append(rem)
            out.extend(src[anchor:i])
            off = i - ref
            out.append(off & 0xFF)
            out.append((off >> 8) & 0xFF)
            if m_len - 4 >= 15:
                rem = (m_len - 4) - 15
                while rem >= 255:
                    out.append(255)
                    rem -= 255
                out.append(rem)
            i += m_len
            anchor = i
        else:
            i += 1

    lit_len = n - anchor
    ll_tok = min(lit_len, 15)
    out.append(ll_tok << 4)
    if lit_len >= 15:
        rem = lit_len - 15
        while rem >= 255:
            out.append(255)
            rem -= 255
        out.append(rem)
    out.extend(src[anchor:n])
    return bytes(out)


def naive_static_fp8_e4m3_roundtrip(cur_f32: List[float], static_clip: float = 448.0) -> List[float]:
    """Unscaled E4M3FN, ties to even and finite saturation. An explicit
    smaller cap is optional for reproducing older clipping experiments.
    """
    if not 0 < static_clip <= 448.0:
        raise ValueError("E4M3FN clip must be in (0, 448]")
    recon = []
    for v in cur_f32:
        if math.isnan(v):
            recon.append(v)
            continue
        magnitude = min(abs(v), static_clip)
        # All subnormals share the 2**-9 step of the smallest normal bin.
        exponent = max(-6, math.frexp(magnitude)[1] - 1)
        step = math.ldexp(1.0, exponent - 3)
        rounded = round(magnitude / step) * step
        recon.append(math.copysign(min(448.0, rounded), v))
    return recon


def compute_fidelity(orig_f32: List[float], recon_f32: List[float], head_dim: int) -> Tuple[float, float, float]:
    dot = 0.0
    na = 0.0
    nb = 0.0
    max_err = 0.0
    outlier_spike_err = 0.0
    sink_limit = 4 * head_dim
    for idx, (a, b) in enumerate(zip(orig_f32, recon_f32)):
        dot += a * b
        na += a * a
        nb += b * b
        err = abs(a - b)
        if err > max_err:
            max_err = err
        if idx < sink_limit and abs(a) >= 25.0 and err > outlier_spike_err:
            outlier_spike_err = err
    cos = dot / (math.sqrt(na * nb) + 1e-18)
    return cos, outlier_spike_err, max_err


def main() -> int:
    n_tokens = 512
    head_dim = 128
    delta_pos = 27
    theta = 500000.0

    engine = KvcxEngine(auto_activate=True)
    st0 = engine.get_status()

    print("=" * 94)
    print(f"  {engine.version}")
    print("=" * 94)
    print(
        f"  Host-DNA : {st0['host_dna']}  |  Licensed : {st0['licensed']} (Anchors: {st0['active_anchors_count']}/4)\n"
        f"  Lease    : Seq #{st0['lease_seq']}  |  Remaining Window : {st0['remaining_days']:.2f} / 40.00 Days\n"
        f"  Budget   : {st0['used_tokens']:,} used  /  {st0['max_tokens']:,} max KV-tokens"
    )
    print("-" * 94)
    print(
        f"  Synthetic workload : GQA RoPE KV Window [{n_tokens} tokens x {head_dim} head_dim = {n_tokens*head_dim*2:,} B]\n"
        f"             Prefix Shift delta_pos = +{delta_pos} tokens (theta = {theta:,.0f}), Attention-Sink Spikes @ pos 0..3"
    )
    print("=" * 94)

    cur_bytes, ref_bytes, cur_f32 = generate_realistic_rope_kv_window(
        n_tokens=n_tokens, head_dim=head_dim, delta_pos_shift=delta_pos, rope_theta=theta
    )
    raw_len = len(cur_bytes)

    rows = []

    # 1. Raw BF16 Baseline (NIXL / Mooncake default)
    rows.append(("1. NIXL / Mooncake Raw BF16", raw_len, 1.00, 1.000000, 0.0000, "Uncompressed input"))

    # 2. Hardware LZ4 (Marvell Structera CXL / Intel QAT equivalent)
    lz4_wire = lz4_raw_block_compress(cur_bytes)
    rows.append((
        "2. LZ4 software block",
        len(lz4_wire),
        raw_len / len(lz4_wire),
        1.000000,
        0.0000,
        "Block length only",
    ))

    # 3. Zstd-3 (Software Block Codec)
    try:
        import zstandard as zstd
        z_wire = zstd.ZstdCompressor(level=3).compress(cur_bytes)
        rows.append((
            "3. Zstd-3 (Host CPU Codec)",
            len(z_wire),
            raw_len / len(z_wire),
            1.000000,
            0.0000,
            "Level 3",
        ))
    except ImportError:
        pass

    # 4. Static E4M3FN on exactly the same BF16 values.
    fp8_recon = naive_static_fp8_e4m3_roundtrip(cur_f32)
    fp8_cos, fp8_sink_err, _ = compute_fidelity(cur_f32, fp8_recon, head_dim)
    rows.append((
        "4. E4M3FN (unscaled)",
        raw_len // 2,
        2.00,
        fp8_cos,
        fp8_sink_err,
        "RNE, finite saturation at 448",
    ))

    # 5-7. Crooper KVCX-Engine Modes
    kvcx_Specs = [
        ("5. KVCX [BF16 0-ULP Lossless]", KVCX_MODE_BF16_LOSSLESS_0ULP),
        ("6. KVCX [Outlier-Exact Hybrid]", KVCX_MODE_OUTLIER_EXACT_HYBRID),
        ("7. KVCX [MXFP8 Wire Residual]", KVCX_MODE_FP8_RESIDUAL),
    ]
    for label, mode in kvcx_Specs:
        t0 = time.perf_counter()
        wire, eff_mode, rc = engine.compress_bf16_bytes(
            cur_bytes, n_tokens, head_dim, mode=mode,
            ref_kv_bf16_bytes=ref_bytes, delta_pos=delta_pos, rope_theta=theta
        )
        recon_bytes, decoded_mode, _ = engine.decompress_bf16_bytes(
            wire, n_tokens, head_dim,
            ref_kv_bf16_bytes=ref_bytes, delta_pos=delta_pos, rope_theta=theta
        )
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        if decoded_mode != eff_mode:
            raise RuntimeError("encoder and decoder reported different modes")
        if eff_mode in (0, KVCX_MODE_BF16_LOSSLESS_0ULP) and recon_bytes != cur_bytes:
            raise RuntimeError("lossless SDK round trip failed")

        recon_u16 = struct.unpack(f"<{n_tokens * head_dim}H", recon_bytes)
        recon_f32 = [bf16_u16_to_f32(x) for x in recon_u16]
        cos, sink_err, _ = compute_fidelity(cur_f32, recon_f32, head_dim)
        if eff_mode != mode:
            label = "KVCX RAW fallback" if eff_mode == 0 else "KVCX alternate mode"
        note = f"requested={mode} actual={eff_mode} rc={rc}, host round trip {elapsed_ms:.2f} ms"
        rows.append((label, len(wire), raw_len / len(wire), cos, sink_err, note))

    print(f"  {'Transport / Codec':<33} | {'Wire Bytes':>10} | {'Ratio':>7} | {'Cosine':>8} | {'Sink Err':>9} | {'Measured mode / notes'}")
    print("  " + "-" * 90)
    for name, wlen, ratio, cos, serr, note in rows:
        print(f"  {name:<33} | {wlen:>10,} | {ratio:>6.2f}x | {cos:>8.6f} | {serr:>9.4f} | {note}")
    print("=" * 94)

    st1 = engine.get_status()
    print(
        f"  Post-Run Metered Quota : {st1['used_tokens']:,} / {st1['max_tokens']:,} KV-tokens "
        f"(+{st1['used_tokens'] - st0['used_tokens']:,} TX+RX tokens charged)"
    )
    print("  40-Day FPGA / SmartNIC / CXL Silicon Pilot (No Upfront Paper NDA): https://crooper.net/pilot")
    print("=" * 94)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
