#ifndef CROOPER_KVCX_API_H
#define CROOPER_KVCX_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
  #ifdef KVCX_CORE_BUILD
    #define KVCX_API __declspec(dllexport)
  #else
    #define KVCX_API __declspec(dllimport)
  #endif
#else
  #ifdef KVCX_CORE_BUILD
    #define KVCX_API __attribute__((visibility("default")))
  #else
    #define KVCX_API
  #endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Crooper Silicon Systems — KVCX-Engine(TM) Evaluation & NIXL Transport SDK
 * Patent Pending: UK IPO GB2628272.3 | https://crooper.net
 * Hardware-Bound Tier-1 Evaluation Gate: 40 Calendar Days / 500,000,000 Tokens
 * ============================================================================ */

/* Compression / Framing Modes */
#define KVCX_MODE_RAW_BF16             0U /* 1.00x 0-cycle Fail-Safe Uncompressed BF16 */
#define KVCX_MODE_BF16_LOSSLESS_0ULP   1U /* 2.48x-3.08x Bit-Identical 0.0-ULP BF16 + RoPE Un-Rotate */
#define KVCX_MODE_OUTLIER_EXACT_HYBRID 2U /* ~5.70x Outlier-Exact Sideband + MXFP8 E8M0 Block Codec */
#define KVCX_MODE_FP8_RESIDUAL         3U /* ~6.26x High-Density MXFP8 + Residual Wire Codec */

/* Return / Gate Status Codes */
#define KVCX_OK                                    0
#define KVCX_WARN_UNLICENSED_RAW_PASSTHROUGH     100
#define KVCX_WARN_LEASE_EXPIRED_RAW_PASSTHROUGH  101
#define KVCX_WARN_QUOTA_EXHAUSTED_RAW_PASSTHROUGH 102
#define KVCX_WARN_TAMPER_LOCKED_RAW_PASSTHROUGH  103

#define KVCX_ERR_INVALID_ARG                     (-1)
#define KVCX_ERR_BUFFER_TOO_SMALL                (-2)
#define KVCX_ERR_CORRUPT_FRAME_OR_CRC            (-3)
#define KVCX_ERR_LEASE_MALFORMED                (-10)
#define KVCX_ERR_LEASE_BAD_SIGNATURE            (-11)
#define KVCX_ERR_LEASE_DNA_MISMATCH             (-12)
#define KVCX_ERR_LEASE_SEQ_REPLAY               (-13)
#define KVCX_ERR_LEASE_CLOCK_TAMPER             (-14)
#define KVCX_ERR_LEASE_ANCHOR_WIPE_DETECTED     (-15)
#define KVCX_ERR_DECOMPRESS_AUTH_REQUIRED       (-16)

/* Tamper Latch Bitmask */
#define KVCX_TAMPER_NONE              0x00U
#define KVCX_TAMPER_CLOCK_ROLLBACK    0x01U
#define KVCX_TAMPER_ANCHOR_WIPE       0x02U
#define KVCX_TAMPER_DEBUGGER_HOOK     0x04U
#define KVCX_TAMPER_PUBKEY_INTEGRITY  0x08U

/* Hard Architectural Evaluation Ceilings */
#define KVCX_EVAL_MAX_DAYS            40ULL
#define KVCX_EVAL_MAX_SECONDS         (40ULL * 86400ULL)
#define KVCX_EVAL_MAX_TOKENS          500000000ULL

typedef struct kvcx_lease_status_s {
    char     host_dna_hex[32];        /* "0x" + 24 hex chars (96-bit Host-DNA) */
    uint32_t licensed;                /* 1 = active compression unlocked, 0 = 1.00x Raw Fail-Safe */
    int32_t  status_code;             /* KVCX_OK or KVCX_WARN_* / KVCX_ERR_* */
    uint32_t lease_seq;               /* Monotonic anti-replay lease sequence ID */
    uint32_t tamper_flags;            /* KVCX_TAMPER_* bitmask */
    uint64_t first_activated_utc;     /* Immutable first-activation Unix timestamp on this Host-DNA */
    uint64_t issued_utc;              /* Lease issue Unix timestamp */
    uint64_t expires_utc;             /* Effective lease expiration Unix timestamp (<= +40d) */
    uint64_t remaining_seconds;       /* Remaining evaluation seconds */
    uint64_t max_tokens;              /* Effective token budget (<= 500,000,000) */
    uint64_t used_tokens;             /* Cumulative KV-tokens consumed (TX + RX) */
    uint64_t remaining_tokens;        /* Remaining KV-tokens before Fail-Safe Raw transition */
    uint32_t active_anchors_count;    /* Verified healthy hardware state anchors (0..4) */
} kvcx_lease_status_t;

/* Returns SDK version & silicon build identifier string. */
KVCX_API const char* kvcx_sdk_version(void);

/* Computes deterministic 96-bit hardware Host-DNA ("0x<24-hex>") for this machine. */
KVCX_API int32_t kvcx_get_host_dna(char* out_hex_buf, size_t buf_len);

/* Verifies Ed25519 signature, Host-DNA binding, anti-replay seq, and 40d/500M bounds,
 * then seals/reconciles all 4 encrypted hardware anchors. */
KVCX_API int32_t kvcx_activate_lease_json(const char* lease_json_utf8, size_t json_len);

/* Convenience wrapper reading a .kvcx_lease.json file from disk. */
KVCX_API int32_t kvcx_activate_lease_file(const char* lease_file_path);

/* Queries live hardware-bound lease & quota telemetry. */
KVCX_API int32_t kvcx_get_lease_status(kvcx_lease_status_t* out_status);

/* Flushes exact in-memory metered token count to all 4 encrypted hardware anchors on clean shutdown. */
KVCX_API void kvcx_flush_state(void);

/* Compresses a BF16 KV-cache tensor [n_tokens, head_dim] into a CRC32C-authenticated wire frame.
 * - ref_kv_bf16_opt: Optional reference KV tensor [n_tokens, head_dim] for multi-turn / prefix-edit
 *                    RoPE phase-aligned delta compression (pass NULL for cold Turn-1 stateless mode).
 * - delta_pos:       Positional token shift between ref_kv and current kv (e.g., +27 inserted system tokens).
 * - rope_theta:      Model RoPE base frequency (e.g., 500000.0f for Llama-3.1, 10000.0f standard; <=0 disables RoPE).
 * - On lease expiry / quota exhaustion / unlicensed state, gracefully transitions to 1.00x Raw BF16
 *   pass-through (*actual_mode_out = KVCX_MODE_RAW_BF16) and returns KVCX_WARN_*_RAW_PASSTHROUGH. */
KVCX_API int32_t kvcx_compress_kv(
    const uint16_t* kv_bf16_in,
    const uint16_t* ref_kv_bf16_opt,
    uint32_t        n_tokens,
    uint32_t        head_dim,
    int32_t         delta_pos,
    float           rope_theta,
    uint32_t        requested_mode,
    uint8_t*        wire_out,
    size_t          wire_out_cap,
    size_t*         wire_out_len,
    uint32_t*       actual_mode_out
);

/* Decompresses & CRC32C-verifies a KVCX wire frame back into BF16 [n_tokens, head_dim].
 * Compressed frames (mode != KVCX_MODE_RAW_BF16) require an active valid lease and deduct
 * n_tokens from the 500M evaluation budget (preventing unlicensed RX decompression bypass). */
KVCX_API int32_t kvcx_decompress_kv(
    const uint8_t*  wire_in,
    size_t          wire_in_len,
    const uint16_t* ref_kv_bf16_opt,
    int32_t         delta_pos,
    float           rope_theta,
    uint16_t*       kv_bf16_out,
    size_t          out_elem_cap,
    uint32_t*       n_tokens_out,
    uint32_t*       head_dim_out,
    uint32_t*       frame_mode_out
);

#ifdef __cplusplus
}
#endif

#endif /* CROOPER_KVCX_API_H */
