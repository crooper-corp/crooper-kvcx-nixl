#ifndef CROOPER_NIXL_KVCX_BACKEND_HPP
#define CROOPER_NIXL_KVCX_BACKEND_HPP

/* ============================================================================
 * Crooper Silicon Systems — NVIDIA NIXL (`ai-dynamo/nixl`) Southbound Plugin
 * Drop-in KV-Cache Wire Compression Transport Adapter for Disaggregated
 * Prefill-Decode RDMA (RoCEv2 / UEC 400G/800G) & CXL 2.0/3.0 Memory Pools.
 *
 * Wraps the host KVC2 codec. An adapter is required to exchange data with
 * the independent RTL window/beat interface.
 * ============================================================================ */

#include "../../include/kvcx_api.h"
#include <cstdint>
#include <cstddef>
#include <vector>
#include <limits>
#include <stdexcept>

namespace crooper::nixl {

struct KvTransferDescriptor {
    const uint16_t* local_kv_bf16;
    const uint16_t* reference_kv_bf16; /* Optional cached prefix slot for RoPE delta */
    uint32_t        n_tokens;
    uint32_t        head_dim;
    int32_t         delta_pos;         /* Prefix edit token shift (0 if aligned) */
    float           rope_theta;        /* e.g. 500000.0f for Llama-3.1, 10000.0f base */
    uint32_t        wire_mode;         /* KVCX_MODE_BF16_LOSSLESS_0ULP / HYBRID / FP8 */
};

class NixlKvcxBackend {
public:
    explicit NixlKvcxBackend(const char* lease_file_opt = nullptr) {
        if (lease_file_opt && *lease_file_opt) {
            (void)kvcx_activate_lease_file(lease_file_opt);
        }
    }

    kvcx_lease_status_t leaseStatus() const {
        kvcx_lease_status_t st{};
        kvcx_get_lease_status(&st);
        return st;
    }

    /* Southbound TX Hook: Compresses KV-cache block prior to UCX / RDMA post_send
     * or CXL.mem DMA write. Automatically falls back to 1.00x Raw BF16 if the
     * 40-day / 500M-token evaluation lease expires (zero production stall). */
    int32_t packForRdmaSend(
        const KvTransferDescriptor& desc,
        std::vector<uint8_t>&       rdma_staging_buf,
        uint32_t*                   effective_mode_out = nullptr)
    {
        if (!desc.local_kv_bf16 || !desc.n_tokens || !desc.head_dim ||
            desc.n_tokens > ((std::numeric_limits<size_t>::max)() - 24) / 2 / desc.head_dim)
            return KVCX_ERR_INVALID_ARG;
        const size_t max_wire = 24 + size_t(desc.n_tokens) * desc.head_dim * 2;
        if (rdma_staging_buf.size() < max_wire) {
            rdma_staging_buf.resize(max_wire);
        }
        size_t actual_bytes = 0;
        uint32_t eff_mode = KVCX_MODE_RAW_BF16;
        int32_t rc = kvcx_compress_kv(
            desc.local_kv_bf16,
            desc.reference_kv_bf16,
            desc.n_tokens,
            desc.head_dim,
            desc.delta_pos,
            desc.rope_theta,
            desc.wire_mode,
            rdma_staging_buf.data(),
            rdma_staging_buf.size(),
            &actual_bytes,
            &eff_mode
        );
        if (rc < 0) return rc;
        if (!actual_bytes || actual_bytes > rdma_staging_buf.size())
            return KVCX_ERR_BUFFER_TOO_SMALL;
        rdma_staging_buf.resize(actual_bytes);
        if (effective_mode_out) *effective_mode_out = eff_mode;
        return rc;
    }

    /* Southbound RX Hook: Verifies Castagnoli CRC32C & reconstructs BF16 KV block
     * upon RDMA recv completion on the Decode worker node. Supply both
     * expected dimensions for a fixed-shape tensor. Existing capacity-only
     * callers can omit them. Consume the buffer only on KVCX_OK. */
    int32_t unpackFromRdmaRecv(
        const uint8_t*  wire_buf,
        size_t          wire_len,
        const uint16_t* reference_kv_bf16,
        int32_t         delta_pos,
        float           rope_theta,
        uint16_t*       decode_vram_staging,
        size_t          elem_capacity,
        uint32_t        expected_n_tokens = 0,
        uint32_t        expected_head_dim = 0)
    {
        if (!wire_buf || !wire_len || !decode_vram_staging || !elem_capacity ||
            ((expected_n_tokens == 0) != (expected_head_dim == 0)))
            return KVCX_ERR_INVALID_ARG;
        if (expected_head_dim && expected_n_tokens > elem_capacity / expected_head_dim)
            return KVCX_ERR_BUFFER_TOO_SMALL;
        uint32_t nt = 0, hd = 0, md = 0;
        const int32_t rc = kvcx_decompress_kv(
            wire_buf, wire_len, reference_kv_bf16, delta_pos, rope_theta,
            decode_vram_staging, elem_capacity, &nt, &hd, &md
        );
        if (rc != KVCX_OK) return rc;
        if (!nt || !hd || nt > elem_capacity / hd)
            return KVCX_ERR_CORRUPT_FRAME_OR_CRC;
        if (expected_n_tokens && (nt != expected_n_tokens || hd != expected_head_dim))
            return KVCX_ERR_INVALID_ARG;
        return KVCX_OK;
    }
};

} /* namespace crooper::nixl */

#endif /* CROOPER_NIXL_KVCX_BACKEND_HPP */
