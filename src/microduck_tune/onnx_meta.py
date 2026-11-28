"""Zero-dependency pure-Python ONNX ModelProto `metadata_props` reader & patcher.

Works on any compact ARM SBC (Radxa Zero 3W, Radxa Cubie A7Z, Orange Pi 3W) with
zero `onnx`, `protobuf`, `onnxruntime`, or `torch` dependencies while preserving
every byte of the ONNX graph, weights, and opsets untouched.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

_FIELD_METADATA_PROPS = 14


def _read_varint(buf: bytes | memoryview, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
        if shift > 70:
            raise ValueError("Corrupt protobuf varint (exceeded 10 bytes)")
    raise ValueError("Unexpected EOF while reading protobuf varint")


def _encode_varint(val: int) -> bytes:
    if val < 0:
        raise ValueError(f"Varint value must be non-negative (got {val})")
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _decode_string_entry(sub: bytes | memoryview) -> tuple[str, str]:
    pos = 0
    n = len(sub)
    key = ""
    val = ""
    while pos < n:
        tag, pos = _read_varint(sub, pos)
        fn, wt = tag >> 3, tag & 7
        if wt == 2:
            ln, pos = _read_varint(sub, pos)
            raw = bytes(sub[pos : pos + ln])
            pos += ln
            if fn == 1:
                key = raw.decode("utf-8", errors="replace")
            elif fn == 2:
                val = raw.decode("utf-8", errors="replace")
        elif wt == 0:
            _, pos = _read_varint(sub, pos)
        elif wt == 1:
            pos += 8
        elif wt == 5:
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wt} inside StringStringEntryProto")
    return key, val


def _encode_string_entry(key: str, val: str) -> bytes:
    kb = key.encode("utf-8")
    vb = val.encode("utf-8")
    inner = b"\x0a" + _encode_varint(len(kb)) + kb + b"\x12" + _encode_varint(len(vb)) + vb
    tag = _encode_varint((_FIELD_METADATA_PROPS << 3) | 2)
    return tag + _encode_varint(len(inner)) + inner


def _walk_model_proto(buf: bytes) -> tuple[list[bytes], dict[str, str]]:
    """Split an ONNX `ModelProto` into exact raw non-metadata chunks and ordered `metadata_props`."""
    mv = memoryview(buf)
    pos = 0
    n = len(mv)
    kept_chunks: list[bytes] = []
    meta: dict[str, str] = {}

    while pos < n:
        start = pos
        tag, pos = _read_varint(mv, pos)
        fn, wt = tag >> 3, tag & 7
        if wt == 0:
            _, pos = _read_varint(mv, pos)
        elif wt == 1:
            pos += 8
        elif wt == 5:
            pos += 4
        elif wt == 2:
            ln, pos = _read_varint(mv, pos)
            end = pos + ln
            if end > n:
                raise ValueError(f"Truncated length-delimited field {fn} (need {end}, have {n})")
            if fn == _FIELD_METADATA_PROPS:
                k, v = _decode_string_entry(mv[pos:end])
                meta[k] = v
                pos = end
                continue
            pos = end
        else:
            raise ValueError(f"Unsupported protobuf wire type {wt} at byte offset {start}")
        if pos > n:
            raise ValueError(f"Truncated field {fn} at byte offset {start}")
        kept_chunks.append(bytes(mv[start:pos]))

    return kept_chunks, meta


def read_onnx_metadata(onnx_path: Path | str) -> dict[str, str]:
    """Read all `metadata_props` from an ONNX file using pure Python stdlib."""
    buf = Path(onnx_path).read_bytes()
    _, meta = _walk_model_proto(buf)
    return meta


def read_onnx_home_pos(onnx_path: Path | str) -> np.ndarray | None:
    """Read 14-D `default_joint_pos` from ONNX `metadata_props`, or `None` if absent."""
    meta = read_onnx_metadata(onnx_path)
    raw = meta.get("default_joint_pos", "").strip()
    if not raw:
        return None
    vals = [float(x) for x in raw.split(",") if x.strip()]
    if len(vals) != 14:
        return None
    return np.asarray(vals, dtype=np.float32)


def patch_onnx_metadata(
    src_onnx: Path | str,
    dst_onnx: Path | str,
    updates: dict[str, str],
) -> dict[str, str]:
    """Rewrite ONLY `metadata_props` of an ONNX file while preserving all graph/weight bytes bit-for-bit."""
    src_p = Path(src_onnx)
    dst_p = Path(dst_onnx)
    buf = src_p.read_bytes()
    kept_chunks, meta = _walk_model_proto(buf)
    for k, v in updates.items():
        meta[str(k)] = str(v)

    out = bytearray()
    for ch in kept_chunks:
        out.extend(ch)
    for k, v in meta.items():
        out.extend(_encode_string_entry(k, v))

    dst_p.parent.mkdir(parents=True, exist_ok=True)
    dst_p.write_bytes(bytes(out))

    # Immediate self-verification: re-parse written bytes cleanly
    _, verified = _walk_model_proto(dst_p.read_bytes())
    for k, v in updates.items():
        if verified.get(str(k)) != str(v):
            raise RuntimeError(f"ONNX metadata verification failed for key '{k}'")
    return verified


def patch_onnx_home_pos(
    src_onnx: Path | str,
    dst_onnx: Path | str,
    trim: dict[str, Any],
) -> dict[str, str]:
    """Apply a fitted `microduck-tune` hardware trim to ANY Microduck walk ONNX (`default_joint_pos`).

    Works on stock Pollen Robotics `velstand_v10.onnx`, adaptive JEPA walk ONNX policies,
    or any custom community walking policy that uses the 14-joint Microduck metadata contract.
    """
    cal_home = trim["calibrated_home_pos"]
    if len(cal_home) != 14:
        raise ValueError(f"Expected 14 calibrated_home_pos entries, got {len(cal_home)}")
    updates: dict[str, str] = {
        "default_joint_pos": ",".join(f"{float(v):.6f}" for v in cal_home),
        "microduck_tune_delta_q_rad": ",".join(f"{float(v):.6f}" for v in trim["delta_q_est_rad"]),
        "microduck_tune_imu_rp_rad": ",".join(f"{float(v):.6f}" for v in trim["imu_bias_rp_rad"]),
        "microduck_tune_multi_heading": "1" if trim.get("multi_heading_ok") else "0",
    }
    return patch_onnx_metadata(src_onnx, dst_onnx, updates)
