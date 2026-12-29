"""
Crooper Silicon Systems — KVCX-Engine(TM) Python & vLLM / NIXL Transport SDK
Patent Pending: UK IPO GB2628272.3 | https://crooper.net

Zero-dependency ctypes binding around the stripped native KVCX evaluation binary
(`kvcx_core.dll` on Windows x64, `libkvcx_core.so` on Linux x64).
"""

import atexit
import ctypes
import json
import os
import platform
import operator
import sys
import urllib.request
from pathlib import Path
from typing import Dict, Optional, Tuple

KVCX_MODE_RAW_BF16 = 0
KVCX_MODE_BF16_LOSSLESS_0ULP = 1
KVCX_MODE_OUTLIER_EXACT_HYBRID = 2
KVCX_MODE_FP8_RESIDUAL = 3

KVCX_OK = 0
KVCX_WARN_UNLICENSED_RAW_PASSTHROUGH = 100
KVCX_WARN_LEASE_EXPIRED_RAW_PASSTHROUGH = 101
KVCX_WARN_QUOTA_EXHAUSTED_RAW_PASSTHROUGH = 102
KVCX_WARN_TAMPER_LOCKED_RAW_PASSTHROUGH = 103

KVCX_ERR_LEASE_ANCHOR_WIPE_DETECTED = -15
KVCX_ERR_DECOMPRESS_AUTH_REQUIRED = -16


class _LeaseStatusC(ctypes.Structure):
    _fields_ = [
        ("host_dna_hex", ctypes.c_char * 32),
        ("licensed", ctypes.c_uint32),
        ("status_code", ctypes.c_int32),
        ("lease_seq", ctypes.c_uint32),
        ("tamper_flags", ctypes.c_uint32),
        ("first_activated_utc", ctypes.c_uint64),
        ("issued_utc", ctypes.c_uint64),
        ("expires_utc", ctypes.c_uint64),
        ("remaining_seconds", ctypes.c_uint64),
        ("max_tokens", ctypes.c_uint64),
        ("used_tokens", ctypes.c_uint64),
        ("remaining_tokens", ctypes.c_uint64),
        ("active_anchors_count", ctypes.c_uint32),
    ]


def _default_binary_path() -> Path:
    package_dir = Path(__file__).resolve().parent
    names = {
        "windows": ("win-x64", "kvcx_core.dll"),
        "linux": ("linux-x64", "libkvcx_core.so"),
    }
    system = platform.system().lower()
    if (system not in names or platform.machine().lower() not in {"amd64", "x86_64"}
            or ctypes.sizeof(ctypes.c_void_p) != 8):
        raise OSError("The bundled KVCX core requires x86-64 Linux or Windows")
    folder, filename = names[system]
    installed = package_dir / "_native" / filename
    if installed.is_file():
        return installed
    # Source checkout and editable installation.
    return package_dir.parents[1] / "bin" / folder / filename


def _shape(n_tokens: int, head_dim: int) -> Tuple[int, int, int]:
    if isinstance(n_tokens, bool) or isinstance(head_dim, bool):
        raise ValueError("tensor dimensions must be positive integers")
    try:
        nt, hd = operator.index(n_tokens), operator.index(head_dim)
    except TypeError as exc:
        raise ValueError("tensor dimensions must be positive integers") from exc
    if not (0 < nt <= 0xffffffff and 0 < hd <= 0xffffffff) or nt * hd > (sys.maxsize - 88) // 2:
        raise ValueError("tensor shape is outside the native API range")
    return nt, hd, nt * hd


class KvcxEngine:
    def __init__(
        self,
        binary_path: Optional[str] = None,
        lease_path: Optional[str] = None,
        lease_server_url: Optional[str] = None,
        auto_activate: bool = True,
    ) -> None:
        lib_path = Path(binary_path) if binary_path else _default_binary_path()
        if not lib_path.exists():
            raise FileNotFoundError(f"KVCX native binary not found at: {lib_path}")

        self._lib = ctypes.CDLL(str(lib_path))
        self._bind_signatures()

        self._lease_server_url = (
            lease_server_url
            or os.environ.get("KVCX_LEASE_SERVER_URL")
            or "https://crooper.net"
        ).rstrip("/")
        self._default_lease_file = (
            Path(lease_path)
            if lease_path
            else (Path.home() / ".crooper_kvcx_eval.lic.json")
        )

        if auto_activate:
            self.ensure_activated()
        atexit.register(self._safe_flush)

    def _safe_flush(self) -> None:
        try:
            self._lib.kvcx_flush_state()
        except Exception:
            pass

    def _bind_signatures(self) -> None:
        L = self._lib
        L.kvcx_sdk_version.argtypes = []
        L.kvcx_sdk_version.restype = ctypes.c_char_p

        L.kvcx_get_host_dna.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        L.kvcx_get_host_dna.restype = ctypes.c_int32

        L.kvcx_activate_lease_json.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        L.kvcx_activate_lease_json.restype = ctypes.c_int32

        L.kvcx_activate_lease_file.argtypes = [ctypes.c_char_p]
        L.kvcx_activate_lease_file.restype = ctypes.c_int32

        L.kvcx_get_lease_status.argtypes = [ctypes.POINTER(_LeaseStatusC)]
        L.kvcx_get_lease_status.restype = ctypes.c_int32

        L.kvcx_flush_state.argtypes = []
        L.kvcx_flush_state.restype = None

        u16_p = ctypes.POINTER(ctypes.c_uint16)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        L.kvcx_compress_kv.argtypes = [
            u16_p, u16_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_int32, ctypes.c_float, ctypes.c_uint32,
            u8_p, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_uint32),
        ]
        L.kvcx_compress_kv.restype = ctypes.c_int32

        L.kvcx_decompress_kv.argtypes = [
            u8_p, ctypes.c_size_t, u16_p,
            ctypes.c_int32, ctypes.c_float,
            u16_p, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        L.kvcx_decompress_kv.restype = ctypes.c_int32

    @property
    def version(self) -> str:
        return self._lib.kvcx_sdk_version().decode("utf-8")

    def get_host_dna(self) -> str:
        buf = ctypes.create_string_buffer(32)
        rc = self._lib.kvcx_get_host_dna(buf, 32)
        if rc != KVCX_OK:
            raise RuntimeError(f"kvcx_get_host_dna failed ({rc})")
        return buf.value.decode("ascii")

    def activate_lease_json(self, lease_json: str) -> int:
        raw = lease_json.encode("utf-8")
        return int(self._lib.kvcx_activate_lease_json(raw, len(raw)))

    def activate_lease_file(self, path_str: str) -> int:
        return int(self._lib.kvcx_activate_lease_file(str(path_str).encode("utf-8")))

    def get_status(self) -> Dict[str, object]:
        st = _LeaseStatusC()
        rc = self._lib.kvcx_get_lease_status(ctypes.byref(st))
        if rc != KVCX_OK:
            raise RuntimeError(f"kvcx_get_lease_status failed ({rc})")
        return {
            "host_dna": st.host_dna_hex.decode("ascii"),
            "licensed": bool(st.licensed),
            "status_code": int(st.status_code),
            "lease_seq": int(st.lease_seq),
            "tamper_flags": int(st.tamper_flags),
            "first_activated_utc": int(st.first_activated_utc),
            "issued_utc": int(st.issued_utc),
            "expires_utc": int(st.expires_utc),
            "remaining_seconds": int(st.remaining_seconds),
            "remaining_days": round(st.remaining_seconds / 86400.0, 4),
            "max_tokens": int(st.max_tokens),
            "used_tokens": int(st.used_tokens),
            "remaining_tokens": int(st.remaining_tokens),
            "active_anchors_count": int(st.active_anchors_count),
        }

    def _read_saved_lease_id(self) -> str:
        try:
            if self._default_lease_file.exists():
                doc = json.loads(self._default_lease_file.read_text(encoding="utf-8"))
                payload = str(doc.get("payload") or "")
                for part in payload.split("|"):
                    if part.startswith("lease_id="):
                        return part.split("=", 1)[1].strip()
        except Exception:
            pass
        return ""

    def ensure_activated(self) -> Dict[str, object]:
        st = self.get_status()
        if st["licensed"]:
            return st

        if self._default_lease_file.exists():
            rc = self.activate_lease_file(str(self._default_lease_file))
            if rc == KVCX_OK:
                return self.get_status()

        # Request / Re-sync Hardware-Bound 40d/500M-Token Lease from Lease Authority
        dna = self.get_host_dna()
        saved_lease_id = self._read_saved_lease_id()
        try:
            req = urllib.request.Request(
                f"{self._lease_server_url}/api/sdk-lease",
                data=json.dumps({
                    "host_dna": dna,
                    "used_tokens": st["used_tokens"],
                    "lease_id": saved_lease_id,
                    "sdk_version": "2.1",
                }).encode("utf-8"),
                headers={"Content-Type": "application/json", "User-Agent": "Crooper-KVCX-SDK/2.1"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                if body.get("ok") and body.get("lease"):
                    lease_str = json.dumps(body["lease"], indent=2)
                    rc = self.activate_lease_json(lease_str)
                    if rc == KVCX_OK:
                        try:
                            self._default_lease_file.write_text(lease_str, encoding="utf-8")
                        except OSError:
                            pass
        except Exception:
            pass
        return self.get_status()

    def sync_usage_telemetry(self) -> None:
        st = self.get_status()
        if not st["used_tokens"]:
            return
        try:
            req = urllib.request.Request(
                f"{self._lease_server_url}/api/sdk-usage",
                data=json.dumps({
                    "host_dna": st["host_dna"],
                    "used_tokens": st["used_tokens"],
                    "lease_id": self._read_saved_lease_id(),
                }).encode("utf-8"),
                headers={"Content-Type": "application/json", "User-Agent": "Crooper-KVCX-SDK/2.1"},
                method="POST",
            )
            urllib.request.urlopen(req, timeout=3.0).close()
        except Exception:
            pass

    def compress_bf16_bytes(
        self,
        kv_bf16_bytes: bytes,
        n_tokens: int,
        head_dim: int,
        mode: int = KVCX_MODE_BF16_LOSSLESS_0ULP,
        ref_kv_bf16_bytes: Optional[bytes] = None,
        delta_pos: int = 0,
        rope_theta: float = 500000.0,
    ) -> Tuple[bytes, int, int]:
        n_tokens, head_dim, n_elems = _shape(n_tokens, head_dim)
        expected_bytes = n_elems * 2
        if len(kv_bf16_bytes) != expected_bytes:
            raise ValueError(f"kv_bf16_bytes length {len(kv_bf16_bytes)} != expected {expected_bytes}")
        if ref_kv_bf16_bytes is not None and len(ref_kv_bf16_bytes) != expected_bytes:
            raise ValueError("ref_kv_bf16_bytes size mismatch")

        in_arr = (ctypes.c_uint16 * (n_tokens * head_dim)).from_buffer_copy(kv_bf16_bytes)
        ref_ptr = None
        if ref_kv_bf16_bytes is not None:
            ref_arr = (ctypes.c_uint16 * (n_tokens * head_dim)).from_buffer_copy(ref_kv_bf16_bytes)
            ref_ptr = ctypes.cast(ref_arr, ctypes.POINTER(ctypes.c_uint16))

        out_cap = 24 + expected_bytes + 64
        out_buf = (ctypes.c_uint8 * out_cap)()
        out_len = ctypes.c_size_t(0)
        actual_mode = ctypes.c_uint32(0)

        rc = int(
            self._lib.kvcx_compress_kv(
                ctypes.cast(in_arr, ctypes.POINTER(ctypes.c_uint16)),
                ref_ptr,
                ctypes.c_uint32(n_tokens),
                ctypes.c_uint32(head_dim),
                ctypes.c_int32(delta_pos),
                ctypes.c_float(rope_theta),
                ctypes.c_uint32(mode),
                ctypes.cast(out_buf, ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_size_t(out_cap),
                ctypes.byref(out_len),
                ctypes.byref(actual_mode),
            )
        )
        if rc < 0:
            raise RuntimeError(f"kvcx_compress_kv error ({rc})")
        if not 0 < out_len.value <= out_cap:
            raise RuntimeError("invalid compressed size returned by the native core")
        wire = ctypes.string_at(ctypes.addressof(out_buf), out_len.value)
        return wire, int(actual_mode.value), rc

    def decompress_bf16_bytes(
        self,
        wire_bytes: bytes,
        n_tokens: int,
        head_dim: int,
        ref_kv_bf16_bytes: Optional[bytes] = None,
        delta_pos: int = 0,
        rope_theta: float = 500000.0,
    ) -> Tuple[bytes, int, int]:
        n_tokens, head_dim, n_elems = _shape(n_tokens, head_dim)
        if not wire_bytes:
            raise ValueError("empty KVCX frame")
        if ref_kv_bf16_bytes is not None and len(ref_kv_bf16_bytes) != n_elems * 2:
            raise ValueError("ref_kv_bf16_bytes size mismatch")
        in_buf = (ctypes.c_uint8 * len(wire_bytes)).from_buffer_copy(wire_bytes)
        ref_ptr = None
        if ref_kv_bf16_bytes is not None:
            ref_arr = (ctypes.c_uint16 * n_elems).from_buffer_copy(ref_kv_bf16_bytes)
            ref_ptr = ctypes.cast(ref_arr, ctypes.POINTER(ctypes.c_uint16))

        out_arr = (ctypes.c_uint16 * n_elems)()
        nt_out = ctypes.c_uint32(0)
        hd_out = ctypes.c_uint32(0)
        md_out = ctypes.c_uint32(0)

        rc = int(
            self._lib.kvcx_decompress_kv(
                ctypes.cast(in_buf, ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_size_t(len(wire_bytes)),
                ref_ptr,
                ctypes.c_int32(delta_pos),
                ctypes.c_float(rope_theta),
                ctypes.cast(out_arr, ctypes.POINTER(ctypes.c_uint16)),
                ctypes.c_size_t(n_elems),
                ctypes.byref(nt_out),
                ctypes.byref(hd_out),
                ctypes.byref(md_out),
            )
        )
        if rc != KVCX_OK:
            raise RuntimeError(f"kvcx_decompress_kv error ({rc})")
        actual = (nt_out.value, hd_out.value)
        if actual != (n_tokens, head_dim):
            raise ValueError(f"decoded shape {actual} differs from requested {(n_tokens, head_dim)}")
        raw_out = ctypes.string_at(ctypes.addressof(out_arr), n_elems * 2)
        return raw_out, int(md_out.value), rc
