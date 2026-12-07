#!/usr/bin/env python3
"""Offline multithreaded NaN/Inf scanner for DeepSeek-V4-Flash KV cache files dumped by vLLM-Ascend + UCM.

Covers vLLM-Ascend 0.25.0 ~ 0.32.0 and UCM 0.8.1 ~ 0.10.0 PosixStore dumps
(Cache|Posix, Posix, Mooncake|Posix, YuanRong|Posix).

Features:
- Specify one or more directories/files via positional args or `-d/--dir`.
- Multithreaded scanning with reusable per-thread read buffers (low memory, zero-copy numpy views).
- Live progress bar (TTY in-place refresh, non-TTY periodic log lines) with files/s, GiB/s, and ETA.
- Reliable cancellation via Ctrl+C (SIGINT), SIGTERM, or a programmatic `threading.Event`:
  - First signal cancels cooperatively between chunks/regions/files, prints partial summary,
    writes partial JSON report (`"cancelled": true`), and exits cleanly (130/143).
  - Second signal forces immediate exit if any worker is blocked in uninterruptible storage I/O.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np

HEX32_RE = re.compile(r"^[0-9a-fA-F]{32}$")
ALIGN_4K = 4096
READ_CHUNK_BYTES = (
    1024 * 1024
)  # 1 MiB chunks allow responsive cancel on slow NFS/Lustre

# DeepSeek-V4-Flash architecture constants (num_hidden_layers=43, compress_ratios=[0,0,4,128,...,4]).
DEFAULT_C4_LAYERS = 21  # even layers 2, 4, ..., 42
DEFAULT_C128_LAYERS = 20  # odd layers 3, 5, ..., 41
DEFAULT_SWA_LAYERS_NO_MTP = 43
DEFAULT_SWA_WINDOW = 128
# C4 compressor state (WA): 4 tail tokens * (2048 + 512) float32 = 32768 + 8192 = 40960 B / C4 layer.
# C128 compressor state has tail_tokens = 128 - 128 = 0, so it is never persisted.
C4_MAIN_STATE_BYTES_PER_LAYER = 4 * 2048 * 4  # 32768 B (float32)
C4_IDX_STATE_BYTES_PER_LAYER = 4 * 512 * 4  # 8192 B (float32)
C4_STATE_BYTES_PER_LAYER = (
    C4_MAIN_STATE_BYTES_PER_LAYER + C4_IDX_STATE_BYTES_PER_LAYER
)  # 40960 B


def round_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def format_bytes(num_bytes: float) -> str:
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    val = float(num_bytes)
    for unit in units:
        if abs(val) < 1024.0 or unit == units[-1]:
            return f"{val:.2f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{val:.2f} TiB"


def format_eta(seconds: Optional[float]) -> str:
    if seconds is None or seconds < 0 or not np.isfinite(seconds):
        return "--:--"
    secs = int(seconds + 0.5)
    hours, rem = divmod(secs, 3600)
    mins, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


@dataclass(frozen=True)
class FieldSpec:
    """One scalar field inside a fixed-stride row."""

    name: str
    offset: int  # byte offset inside row
    size: int  # byte length inside row
    dtype: str  # bf16 | fp16 | fp32 | fp8_e4m3fn | fp8_e8m0fnu


@dataclass(frozen=True)
class RowFormat:
    """Byte layout of one physical token/state row."""

    name: str
    row_bytes: int
    fields: tuple[FieldSpec, ...]


# Row formats used by DeepSeek-V4-Flash on vLLM-Ascend 0.25.0 ~ 0.32.0:
ROW_BF16_512 = RowFormat(
    name="bf16_512",
    row_bytes=1024,
    fields=(FieldSpec("kv", 0, 1024, "bf16"),),
)
# A5 FP8 vLLM-Ascend >= 0.30.0 (cann_ops_transformer.kv_compress_epilog, quantMode=1):
#   [rope(64 bf16 = 128B) | nope(448 fp8_e4m3fn = 448B) | scale(7 bf16 = 14B) | pad(18B)]
ROW_A5_FP8_608 = RowFormat(
    name="a5_fp8_608",
    row_bytes=608,
    fields=(
        FieldSpec("rope", 0, 128, "bf16"),
        FieldSpec("nope", 128, 448, "fp8_e4m3fn"),
        FieldSpec("scale", 576, 14, "bf16"),
    ),
)
# A5 FP8 vLLM-Ascend 0.25.0 ~ 0.30.0rc2 (in-tree kv_compress_epilog, quantMode=2 MXFP8, layout=1):
#   [rope(64 bf16 = 128B) | nope(448 fp8_e4m3fn = 448B) | scale(7 fp8_e8m0fnu = 7B) | pad(57B)]
ROW_A5_FP8_640 = RowFormat(
    name="a5_fp8_640",
    row_bytes=640,
    fields=(
        FieldSpec("rope", 0, 128, "bf16"),
        FieldSpec("nope", 128, 448, "fp8_e4m3fn"),
        FieldSpec("scale", 576, 7, "fp8_e8m0fnu"),
    ),
)
# A2/A3 TurboQuant 4-bit (vLLM-Ascend >= 0.28, turboquant_4bit_nc):
#   SLOT_BYTES = 512 // 2 + 2 = 258B = [packed_4bit(256B uint8, skip) | scale(1 fp16 = 2B)]
ROW_TQ4_258 = RowFormat(
    name="tq4_258",
    row_bytes=258,
    fields=(FieldSpec("scale", 256, 2, "fp16"),),
)


@dataclass(frozen=True)
class ProfileSpec:
    """Layout profile for a hardware + KV dtype + vLLM-Ascend/UCM version combo."""

    name: str
    description: str
    hardware: str  # "a2_a3" or "a5"
    c4_row: RowFormat
    c128_row: RowFormat
    swa_row: RowFormat
    indexer_k_dtype: Optional[str]  # None for int8 (no NaN); "fp8_e4m3fn" on A5
    indexer_k_bytes: int  # 128
    indexer_scale_dtype: str  # "fp16" on A2/A3; "fp32" on A5
    indexer_scale_bytes: int  # 2 on A2/A3; 4 on A5
    # Before UCM #1554 (select_transfer_views), A5 dumped all 3 overlapping views
    # (k, scale, full) -> 2 copies of [k_plane, scale_plane] per indexer layer.
    indexer_dup_views: bool = False


PROFILES: dict[str, ProfileSpec] = {
    "a2_a3_bf16": ProfileSpec(
        name="a2_a3_bf16",
        description="Ascend A2/A3 BF16 KV (vllm-ascend 0.25~0.32, UCM 0.8.1~0.10.0)",
        hardware="a2_a3",
        c4_row=ROW_BF16_512,
        c128_row=ROW_BF16_512,
        swa_row=ROW_BF16_512,
        indexer_k_dtype=None,  # int8
        indexer_k_bytes=128,
        indexer_scale_dtype="fp16",
        indexer_scale_bytes=2,
        indexer_dup_views=False,
    ),
    "a2_a3_tq4": ProfileSpec(
        name="a2_a3_tq4",
        description="Ascend A2/A3 TurboQuant INT4 KV (vllm-ascend 0.28~0.32, UCM 0.9~0.10)",
        hardware="a2_a3",
        c4_row=ROW_TQ4_258,
        c128_row=ROW_BF16_512,
        swa_row=ROW_BF16_512,
        indexer_k_dtype=None,  # int8
        indexer_k_bytes=128,
        indexer_scale_dtype="fp16",
        indexer_scale_bytes=2,
        indexer_dup_views=False,
    ),
    "a5_bf16": ProfileSpec(
        name="a5_bf16",
        description="Ascend A5 BF16 KV (vllm-ascend 0.27~0.32, UCM >=0.9 / post-#1554)",
        hardware="a5",
        c4_row=ROW_BF16_512,
        c128_row=ROW_BF16_512,
        swa_row=ROW_BF16_512,
        indexer_k_dtype="fp8_e4m3fn",
        indexer_k_bytes=128,
        indexer_scale_dtype="fp32",
        indexer_scale_bytes=4,
        indexer_dup_views=False,
    ),
    "a5_bf16_dup_idx": ProfileSpec(
        name="a5_bf16_dup_idx",
        description="Ascend A5 BF16 KV (UCM 0.8.x / pre-#1554 duplicated indexer views)",
        hardware="a5",
        c4_row=ROW_BF16_512,
        c128_row=ROW_BF16_512,
        swa_row=ROW_BF16_512,
        indexer_k_dtype="fp8_e4m3fn",
        indexer_k_bytes=128,
        indexer_scale_dtype="fp32",
        indexer_scale_bytes=4,
        indexer_dup_views=True,
    ),
    "a5_fp8_608": ProfileSpec(
        name="a5_fp8_608",
        description="Ascend A5 FP8 608B/tok (vllm-ascend 0.30.0~0.32.0, UCM >=0.9 / post-#1554)",
        hardware="a5",
        c4_row=ROW_A5_FP8_608,
        c128_row=ROW_A5_FP8_608,
        swa_row=ROW_A5_FP8_608,
        indexer_k_dtype="fp8_e4m3fn",
        indexer_k_bytes=128,
        indexer_scale_dtype="fp32",
        indexer_scale_bytes=4,
        indexer_dup_views=False,
    ),
    "a5_fp8_608_dup_idx": ProfileSpec(
        name="a5_fp8_608_dup_idx",
        description="Ascend A5 FP8 608B/tok (pre-#1554 duplicated indexer views)",
        hardware="a5",
        c4_row=ROW_A5_FP8_608,
        c128_row=ROW_A5_FP8_608,
        swa_row=ROW_A5_FP8_608,
        indexer_k_dtype="fp8_e4m3fn",
        indexer_k_bytes=128,
        indexer_scale_dtype="fp32",
        indexer_scale_bytes=4,
        indexer_dup_views=True,
    ),
    "a5_fp8_640": ProfileSpec(
        name="a5_fp8_640",
        description="Ascend A5 FP8 640B/tok (vllm-ascend 0.25~0.30.0rc2, UCM >=0.9 / post-#1554)",
        hardware="a5",
        c4_row=ROW_A5_FP8_640,
        c128_row=ROW_A5_FP8_640,
        swa_row=ROW_A5_FP8_640,
        indexer_k_dtype="fp8_e4m3fn",
        indexer_k_bytes=128,
        indexer_scale_dtype="fp32",
        indexer_scale_bytes=4,
        indexer_dup_views=False,
    ),
    "a5_fp8_640_dup_idx": ProfileSpec(
        name="a5_fp8_640_dup_idx",
        description="Ascend A5 FP8 640B/tok (vllm-ascend 0.25~0.30.0rc2, UCM 0.8.x / pre-#1554)",
        hardware="a5",
        c4_row=ROW_A5_FP8_640,
        c128_row=ROW_A5_FP8_640,
        swa_row=ROW_A5_FP8_640,
        indexer_k_dtype="fp8_e4m3fn",
        indexer_k_bytes=128,
        indexer_scale_dtype="fp32",
        indexer_scale_bytes=4,
        indexer_dup_views=True,
    ),
}

SUPPORTED_BLOCK_SIZES = (32, 64, 128)


@dataclass(frozen=True)
class RegionSpan:
    """One contiguous byte region in a dumped file."""

    component: str
    layer_label: str
    offset: int
    length: int
    row_format: Optional[RowFormat] = None
    flat_dtype: Optional[str] = None  # None = non-float/padding, intentionally skipped


@dataclass(frozen=True)
class FileLayout:
    store_kind: str  # "fa" or "wa"
    profile: str
    block_size: int
    payload_bytes: int
    aligned_bytes: int
    swa_layers: Optional[int]
    regions: tuple[RegionSpan, ...]


def build_fa_layout(
    profile: ProfileSpec,
    block_size: int,
    c4_layers: int = DEFAULT_C4_LAYERS,
    c128_layers: int = DEFAULT_C128_LAYERS,
) -> FileLayout:
    """Build the exact byte-span layout of one `fawa_fa` block file."""
    if (block_size * 4) % 128 != 0:
        raise ValueError(f"Unsupported FA block_size={block_size}")
    c128_states = (block_size * 4) // 128
    regions: list[RegionSpan] = []
    pos = 0

    for idx in range(c4_layers):
        layer_id = 2 + idx * 2
        label = f"layer_{layer_id}"
        c4_bytes = block_size * profile.c4_row.row_bytes
        regions.append(
            RegionSpan("c4_mla", label, pos, c4_bytes, row_format=profile.c4_row)
        )
        pos += c4_bytes

        idx_copies = 2 if profile.indexer_dup_views else 1
        k_plane_bytes = block_size * profile.indexer_k_bytes
        s_plane_bytes = block_size * profile.indexer_scale_bytes
        for copy_i in range(idx_copies):
            suffix = "" if idx_copies == 1 else f"_copy{copy_i}"
            regions.append(
                RegionSpan(
                    f"c4_indexer_k{suffix}",
                    label,
                    pos,
                    k_plane_bytes,
                    flat_dtype=profile.indexer_k_dtype,
                )
            )
            pos += k_plane_bytes
            regions.append(
                RegionSpan(
                    f"c4_indexer_scale{suffix}",
                    label,
                    pos,
                    s_plane_bytes,
                    flat_dtype=profile.indexer_scale_dtype,
                )
            )
            pos += s_plane_bytes

    for idx in range(c128_layers):
        layer_id = 3 + idx * 2
        label = f"layer_{layer_id}"
        c128_bytes = c128_states * profile.c128_row.row_bytes
        regions.append(
            RegionSpan("c128_mla", label, pos, c128_bytes, row_format=profile.c128_row)
        )
        pos += c128_bytes

    return FileLayout(
        store_kind="fa",
        profile=profile.name,
        block_size=block_size,
        payload_bytes=pos,
        aligned_bytes=round_up(pos, ALIGN_4K),
        swa_layers=None,
        regions=tuple(regions),
    )


def build_wa_layout(
    profile: ProfileSpec,
    swa_layers: int,
    c4_layers: int = DEFAULT_C4_LAYERS,
) -> FileLayout:
    """Build the exact byte-span layout of one `fawa_wa` snapshot file."""
    swa_bytes = swa_layers * DEFAULT_SWA_WINDOW * profile.swa_row.row_bytes
    state_bytes = c4_layers * C4_STATE_BYTES_PER_LAYER
    regions = (
        RegionSpan(
            component="swa",
            layer_label=f"swa_all({swa_layers}L)",
            offset=0,
            length=swa_bytes,
            row_format=profile.swa_row,
        ),
        RegionSpan(
            component="c4_compressor_state",
            layer_label=f"c4_state_all({c4_layers}L)",
            offset=swa_bytes,
            length=state_bytes,
            flat_dtype="fp32",
        ),
    )
    payload = swa_bytes + state_bytes
    return FileLayout(
        store_kind="wa",
        profile=profile.name,
        block_size=0,
        payload_bytes=payload,
        aligned_bytes=round_up(payload, ALIGN_4K),
        swa_layers=swa_layers,
        regions=regions,
    )


def _match_size(actual_size: int, payload_bytes: int, aligned_bytes: int) -> bool:
    return actual_size == aligned_bytes or actual_size == payload_bytes


def infer_fa_candidates(
    file_size: int,
    *,
    profile_filter: Optional[str] = None,
    hardware_filter: Optional[str] = None,
    block_size_filter: Optional[int] = None,
    c4_layers: int = DEFAULT_C4_LAYERS,
    c128_layers: int = DEFAULT_C128_LAYERS,
) -> list[FileLayout]:
    candidates: list[FileLayout] = []
    block_sizes = (block_size_filter,) if block_size_filter else SUPPORTED_BLOCK_SIZES
    for prof in PROFILES.values():
        if profile_filter and prof.name != profile_filter:
            continue
        if hardware_filter and prof.hardware != hardware_filter:
            continue
        for bs in block_sizes:
            layout = build_fa_layout(
                prof, bs, c4_layers=c4_layers, c128_layers=c128_layers
            )
            if _match_size(file_size, layout.payload_bytes, layout.aligned_bytes):
                candidates.append(layout)
    return candidates


def infer_wa_candidates(
    file_size: int,
    *,
    profile_filter: Optional[str] = None,
    hardware_filter: Optional[str] = None,
    swa_layers_filter: Optional[int] = None,
    c4_layers: int = DEFAULT_C4_LAYERS,
) -> list[FileLayout]:
    candidates: list[FileLayout] = []
    state_bytes = c4_layers * C4_STATE_BYTES_PER_LAYER
    for prof in PROFILES.values():
        if profile_filter and prof.name != profile_filter:
            continue
        if hardware_filter and prof.hardware != hardware_filter:
            continue
        per_swa_layer = DEFAULT_SWA_WINDOW * prof.swa_row.row_bytes
        if swa_layers_filter is not None:
            layer_counts = (swa_layers_filter,)
        else:
            if file_size <= state_bytes:
                continue
            est = (file_size - state_bytes) // per_swa_layer
            layer_counts = tuple(
                n for n in range(max(1, est - 1), est + 2) if 1 <= n <= 128
            )
        for swa_layers in layer_counts:
            layout = build_wa_layout(prof, swa_layers=swa_layers, c4_layers=c4_layers)
            if _match_size(file_size, layout.payload_bytes, layout.aligned_bytes):
                candidates.append(layout)
    return candidates


def _nan_inf_mask(
    buf: np.ndarray, dtype: str, check_inf: bool
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Return boolean masks (nan_mask, inf_mask) over a 1D uint8 byte view."""
    if dtype == "fp32":
        vals = np.frombuffer(buf, dtype="<u4")
        abs_bits = vals & np.uint32(0x7FFFFFFF)
        nan_mask = abs_bits > np.uint32(0x7F800000)
        inf_mask = (abs_bits == np.uint32(0x7F800000)) if check_inf else None
        return nan_mask, inf_mask
    if dtype == "bf16":
        vals = np.frombuffer(buf, dtype="<u2")
        abs_bits = vals & np.uint16(0x7FFF)
        nan_mask = abs_bits > np.uint16(0x7F80)
        inf_mask = (abs_bits == np.uint16(0x7F80)) if check_inf else None
        return nan_mask, inf_mask
    if dtype == "fp16":
        vals = np.frombuffer(buf, dtype="<u2")
        abs_bits = vals & np.uint16(0x7FFF)
        nan_mask = abs_bits > np.uint16(0x7C00)
        inf_mask = (abs_bits == np.uint16(0x7C00)) if check_inf else None
        return nan_mask, inf_mask
    if dtype == "fp8_e4m3fn":
        nan_mask = (buf & np.uint8(0x7F)) == np.uint8(0x7F)
        return nan_mask, None
    if dtype == "fp8_e8m0fnu":
        nan_mask = buf == np.uint8(0xFF)
        return nan_mask, None
    raise ValueError(f"Unsupported float dtype: {dtype}")


def _dtype_elem_size(dtype: str) -> int:
    return {"fp32": 4, "bf16": 2, "fp16": 2, "fp8_e4m3fn": 1, "fp8_e8m0fnu": 1}[dtype]


@dataclass
class HitDetail:
    component: str
    layer: str
    field: str
    dtype: str
    nan_count: int
    inf_count: int
    first_byte_offset: int
    first_raw_hex: str


@dataclass
class FileScanResult:
    path: str
    store_kind: str
    file_size: int
    profile: str
    block_size: int
    swa_layers: Optional[int]
    nan_count: int = 0
    inf_count: int = 0
    hits: list[HitDetail] = field(default_factory=list)
    error: Optional[str] = None
    cancelled: bool = False


@dataclass
class ScanSummary:
    files_total: int = 0
    files_scanned: int = 0
    files_skipped_unknown: int = 0
    bytes_total: int = 0
    bytes_scanned: int = 0
    bad_files: list[FileScanResult] = field(default_factory=list)
    error_files: list[FileScanResult] = field(default_factory=list)
    total_nan_count: int = 0
    total_inf_count: int = 0
    component_nan_counts: dict[str, int] = field(default_factory=dict)
    elapsed_sec: float = 0.0
    cancelled: bool = False
    cancel_reason: Optional[str] = None


def _scan_flat_slice(
    raw: np.ndarray,
    base_offset: int,
    dtype: str,
    check_inf: bool,
) -> tuple[int, int, Optional[int], Optional[str]]:
    nan_mask, inf_mask = _nan_inf_mask(raw, dtype, check_inf)
    nan_count = int(np.count_nonzero(nan_mask))
    inf_count = int(np.count_nonzero(inf_mask)) if inf_mask is not None else 0
    if nan_count == 0 and inf_count == 0:
        return 0, 0, None, None
    elem_size = _dtype_elem_size(dtype)
    first_idx = int(np.argmax(nan_mask if nan_count > 0 else inf_mask))
    byte_off = base_offset + first_idx * elem_size
    raw_hex = bytes(raw[first_idx * elem_size : (first_idx + 1) * elem_size]).hex()
    return nan_count, inf_count, byte_off, raw_hex


def _scan_row_field(
    rows: np.ndarray,
    region_offset: int,
    row_bytes: int,
    fspec: FieldSpec,
    check_inf: bool,
) -> tuple[int, int, Optional[int], Optional[str]]:
    field_view = rows[:, fspec.offset : fspec.offset + fspec.size]
    flat = np.ascontiguousarray(field_view).ravel()
    nan_mask, inf_mask = _nan_inf_mask(flat, fspec.dtype, check_inf)
    nan_count = int(np.count_nonzero(nan_mask))
    inf_count = int(np.count_nonzero(inf_mask)) if inf_mask is not None else 0
    if nan_count == 0 and inf_count == 0:
        return 0, 0, None, None
    elem_size = _dtype_elem_size(fspec.dtype)
    elems_per_row = fspec.size // elem_size
    first_idx = int(np.argmax(nan_mask if nan_count > 0 else inf_mask))
    row_idx, col_elem = divmod(first_idx, elems_per_row)
    byte_off = region_offset + row_idx * row_bytes + fspec.offset + col_elem * elem_size
    raw_start = first_idx * elem_size
    raw_hex = bytes(flat[raw_start : raw_start + elem_size]).hex()
    return nan_count, inf_count, byte_off, raw_hex


def scan_buffer(
    data: np.ndarray,
    layout: FileLayout,
    path: str,
    *,
    check_inf: bool = False,
    cancel_event: Optional[threading.Event] = None,
) -> FileScanResult:
    result = FileScanResult(
        path=path,
        store_kind=layout.store_kind,
        file_size=int(data.size),
        profile=layout.profile,
        block_size=layout.block_size,
        swa_layers=layout.swa_layers,
    )
    if data.size < layout.payload_bytes:
        result.error = (
            f"Truncated file: size={data.size} < payload={layout.payload_bytes}"
        )
        return result

    for region in layout.regions:
        if cancel_event is not None and cancel_event.is_set():
            result.cancelled = True
            return result
        seg = data[region.offset : region.offset + region.length]
        if region.row_format is not None:
            rf = region.row_format
            num_rows = region.length // rf.row_bytes
            if (
                len(rf.fields) == 1
                and rf.fields[0].offset == 0
                and rf.fields[0].size == rf.row_bytes
            ):
                fspec = rf.fields[0]
                n_nan, n_inf, byte_off, raw_hex = _scan_flat_slice(
                    seg, region.offset, fspec.dtype, check_inf
                )
                if n_nan or n_inf:
                    result.nan_count += n_nan
                    result.inf_count += n_inf
                    result.hits.append(
                        HitDetail(
                            component=region.component,
                            layer=region.layer_label,
                            field=fspec.name,
                            dtype=fspec.dtype,
                            nan_count=n_nan,
                            inf_count=n_inf,
                            first_byte_offset=byte_off or 0,
                            first_raw_hex=raw_hex or "",
                        )
                    )
            else:
                rows = seg.reshape(num_rows, rf.row_bytes)
                for fspec in rf.fields:
                    if cancel_event is not None and cancel_event.is_set():
                        result.cancelled = True
                        return result
                    n_nan, n_inf, byte_off, raw_hex = _scan_row_field(
                        rows, region.offset, rf.row_bytes, fspec, check_inf
                    )
                    if n_nan or n_inf:
                        result.nan_count += n_nan
                        result.inf_count += n_inf
                        result.hits.append(
                            HitDetail(
                                component=region.component,
                                layer=region.layer_label,
                                field=fspec.name,
                                dtype=fspec.dtype,
                                nan_count=n_nan,
                                inf_count=n_inf,
                                first_byte_offset=byte_off or 0,
                                first_raw_hex=raw_hex or "",
                            )
                        )
        elif region.flat_dtype is not None:
            n_nan, n_inf, byte_off, raw_hex = _scan_flat_slice(
                seg, region.offset, region.flat_dtype, check_inf
            )
            if n_nan or n_inf:
                result.nan_count += n_nan
                result.inf_count += n_inf
                result.hits.append(
                    HitDetail(
                        component=region.component,
                        layer=region.layer_label,
                        field="values",
                        dtype=region.flat_dtype,
                        nan_count=n_nan,
                        inf_count=n_inf,
                        first_byte_offset=byte_off or 0,
                        first_raw_hex=raw_hex or "",
                    )
                )
    return result


class ProgressReporter:
    """Thread-safe progress bar on stderr (TTY in-place or non-TTY periodic lines)."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        interval_sec: Optional[float] = None,
        stream=None,
    ) -> None:
        self.stream = stream if stream is not None else sys.stderr
        self.enabled = enabled
        self.is_tty = bool(getattr(self.stream, "isatty", lambda: False)())
        if interval_sec is not None:
            self.interval_sec = max(0.05, interval_sec)
        else:
            self.interval_sec = 0.2 if self.is_tty else 5.0
        self._lock = threading.Lock()
        self._last_render_ts = 0.0
        self._last_line_len = 0
        self._active_tty_line = False

    def _clear_tty_line_unlocked(self) -> None:
        if self.is_tty and self._active_tty_line:
            self.stream.write("\r" + (" " * self._last_line_len) + "\r")
            self.stream.flush()
            self._active_tty_line = False
            self._last_line_len = 0

    def print_message(self, msg: str, *, to_stderr: bool = False) -> None:
        """Print a normal log line without corrupting an active TTY progress bar."""
        with self._lock:
            self._clear_tty_line_unlocked()
            target = self.stream if to_stderr else sys.stdout
            target.write(msg + "\n")
            target.flush()

    def update_discovery(
        self, count: int, total_bytes: int, *, force: bool = False
    ) -> None:
        if not self.enabled:
            return
        now = time.monotonic()
        with self._lock:
            if not force and (now - self._last_render_ts) < self.interval_sec:
                return
            self._last_render_ts = now
            line = f"Discovering files... {count:,} files ({format_bytes(total_bytes)})"
            self._write_progress_unlocked(line)

    def update_scan(
        self,
        *,
        done_files: int,
        total_files: int,
        done_bytes: int,
        total_bytes: int,
        bad_files: int,
        error_files: int,
        elapsed_sec: float,
        force: bool = False,
        cancelled: bool = False,
    ) -> None:
        if not self.enabled:
            return
        now = time.monotonic()
        with self._lock:
            if not force and (now - self._last_render_ts) < self.interval_sec:
                return
            self._last_render_ts = now
            pct = (100.0 * done_files / total_files) if total_files > 0 else 100.0
            file_rate = (done_files / elapsed_sec) if elapsed_sec > 1e-6 else 0.0
            byte_rate = (done_bytes / elapsed_sec) if elapsed_sec > 1e-6 else 0.0
            remaining_bytes = max(0, total_bytes - done_bytes)
            eta = (remaining_bytes / byte_rate) if byte_rate > 1e-6 else None

            bar_width = 24
            filled = int(bar_width * min(1.0, max(0.0, pct / 100.0)))
            bar = "#" * filled + "-" * (bar_width - filled)
            tag = " [CANCELLED]" if cancelled else ""
            err_part = f" err={error_files}" if error_files else ""
            line = (
                f"[{bar}] {pct:5.1f}% | "
                f"{done_files:,}/{total_files:,} files | "
                f"{format_bytes(done_bytes)}/{format_bytes(total_bytes)} | "
                f"{file_rate:6.1f} f/s | {format_bytes(byte_rate)}/s | "
                f"bad={bad_files}{err_part} | ETA {format_eta(eta)}{tag}"
            )
            self._write_progress_unlocked(line)

    def finish(self) -> None:
        if not self.enabled:
            return
        with self._lock:
            if self.is_tty and self._active_tty_line:
                self.stream.write("\n")
                self.stream.flush()
                self._active_tty_line = False
                self._last_line_len = 0

    def _write_progress_unlocked(self, line: str) -> None:
        if self.is_tty:
            pad = max(0, self._last_line_len - len(line))
            self.stream.write("\r" + line + (" " * pad))
            self.stream.flush()
            self._last_line_len = len(line)
            self._active_tty_line = True
        else:
            self.stream.write(line + "\n")
            self.stream.flush()


@dataclass(frozen=True)
class DiscoveredFile:
    path: Path
    store_kind: str  # "fa", "wa", or "unknown"
    size: int


def discover_files(
    paths: Iterable[Path],
    *,
    store_filter: str = "all",
    include_tmp: bool = False,
    all_files: bool = False,
    cancel_event: Optional[threading.Event] = None,
    progress: Optional[ProgressReporter] = None,
) -> tuple[list[DiscoveredFile], bool]:
    """Recursively discover block files under `paths` using `os.scandir`.

    Returns `(files, was_cancelled)`.
    """
    discovered: list[DiscoveredFile] = []
    total_bytes = 0

    def classify_path(p: Path) -> str:
        for part in reversed(p.parts):
            low = part.lower()
            if low == "fawa_fa" or low.endswith("_fa"):
                return "fa"
            if low == "fawa_wa" or low.endswith("_wa"):
                return "wa"
        return "unknown"

    def is_target_file(name: str) -> bool:
        if name.startswith(".") or ".health_probe" in name:
            return False
        if name.endswith(".tmp"):
            if not include_tmp:
                return False
            base = name[:-4]
            return True if all_files else (HEX32_RE.match(base) is not None)
        if all_files:
            return True
        return HEX32_RE.match(name) is not None

    for raw_path in paths:
        if cancel_event is not None and cancel_event.is_set():
            return discovered, True
        p = raw_path.resolve()
        if p.is_file():
            kind = classify_path(p)
            if store_filter == "all" or kind == store_filter or kind == "unknown":
                st = p.stat()
                discovered.append(DiscoveredFile(p, kind, st.st_size))
                total_bytes += st.st_size
                if progress is not None:
                    progress.update_discovery(len(discovered), total_bytes)
            continue
        if not p.is_dir():
            msg = f"[WARN] Path does not exist: {raw_path}"
            if progress is not None:
                progress.print_message(msg, to_stderr=True)
            else:
                print(msg, file=sys.stderr)
            continue

        fawa_fa = p / "fawa_fa"
        fawa_wa = p / "fawa_wa"
        stack: list[tuple[Path, str]] = []
        if fawa_fa.is_dir() or fawa_wa.is_dir():
            if fawa_wa.is_dir() and store_filter in ("all", "wa"):
                stack.append((fawa_wa, "wa"))
            if fawa_fa.is_dir() and store_filter in ("all", "fa"):
                stack.append((fawa_fa, "fa"))
        else:
            kind = classify_path(p)
            if store_filter == "all" or kind == store_filter or kind == "unknown":
                stack.append((p, kind))

        while stack:
            if cancel_event is not None and cancel_event.is_set():
                return discovered, True
            cur_dir, default_kind = stack.pop()
            try:
                with os.scandir(cur_dir) as it:
                    subdirs: list[Path] = []
                    for entry in it:
                        if cancel_event is not None and cancel_event.is_set():
                            return discovered, True
                        name = entry.name
                        if name.startswith("."):
                            continue
                        try:
                            if entry.is_dir(follow_symlinks=False):
                                subdirs.append(Path(entry.path))
                            elif entry.is_file(
                                follow_symlinks=False
                            ) and is_target_file(name):
                                fpath = Path(entry.path)
                                fsize = entry.stat(follow_symlinks=False).st_size
                                kind = (
                                    default_kind
                                    if default_kind != "unknown"
                                    else classify_path(fpath)
                                )
                                discovered.append(DiscoveredFile(fpath, kind, fsize))
                                total_bytes += fsize
                                if (
                                    progress is not None
                                    and (len(discovered) & 0xFF) == 0
                                ):
                                    progress.update_discovery(
                                        len(discovered), total_bytes
                                    )
                        except OSError:
                            continue
                    # Push in reverse sorted order for deterministic traversal.
                    for sub in sorted(subdirs, reverse=True):
                        sub_kind = (
                            default_kind
                            if default_kind != "unknown"
                            else classify_path(sub)
                        )
                        if (
                            store_filter == "all"
                            or sub_kind == store_filter
                            or sub_kind == "unknown"
                        ):
                            stack.append((sub, sub_kind))
            except OSError as exc:
                msg = f"[WARN] Failed to scan directory {cur_dir}: {exc}"
                if progress is not None:
                    progress.print_message(msg, to_stderr=True)
                else:
                    print(msg, file=sys.stderr)

    if progress is not None and discovered:
        progress.update_discovery(len(discovered), total_bytes, force=True)
        progress.finish()
    discovered.sort(key=lambda item: str(item.path))
    return discovered, False


def resolve_layout_for_size(
    file_size: int,
    store_kind: str,
    *,
    profile: Optional[str],
    hardware: Optional[str],
    block_size: Optional[int],
    swa_layers: Optional[int],
    c4_layers: int,
    c128_layers: int,
    preferred_profile: Optional[str] = None,
) -> tuple[Optional[FileLayout], Optional[str]]:
    if store_kind == "fa":
        cands = infer_fa_candidates(
            file_size,
            profile_filter=profile,
            hardware_filter=hardware,
            block_size_filter=block_size,
            c4_layers=c4_layers,
            c128_layers=c128_layers,
        )
    elif store_kind == "wa":
        cands = infer_wa_candidates(
            file_size,
            profile_filter=profile,
            hardware_filter=hardware,
            swa_layers_filter=swa_layers,
            c4_layers=c4_layers,
        )
    else:
        cands = infer_fa_candidates(
            file_size,
            profile_filter=profile,
            hardware_filter=hardware,
            block_size_filter=block_size,
            c4_layers=c4_layers,
            c128_layers=c128_layers,
        ) + infer_wa_candidates(
            file_size,
            profile_filter=profile,
            hardware_filter=hardware,
            swa_layers_filter=swa_layers,
            c4_layers=c4_layers,
        )

    if not cands:
        return None, (
            f"Unrecognized {store_kind.upper()} file size {file_size} bytes "
            f"(profile={profile or 'auto'}, hardware={hardware or 'auto'}, "
            f"block_size={block_size or 'auto'}, c4={c4_layers}, c128={c128_layers})"
        )

    if len(cands) == 1:
        return cands[0], None

    if preferred_profile:
        matched = [c for c in cands if c.profile == preferred_profile]
        if len(matched) == 1:
            return matched[0], None

    unique_regions = {c.regions for c in cands}
    if len(unique_regions) == 1:
        chosen = cands[0]
        if preferred_profile:
            for c in cands:
                if c.profile == preferred_profile:
                    chosen = c
                    break
        return chosen, None

    cand_desc = ", ".join(f"{c.profile}(bs={c.block_size})" for c in cands)
    return None, (
        f"Ambiguous {store_kind.upper()} file size {file_size} bytes: matches [{cand_desc}]. "
        f"Re-run with --profile or --hardware (a2_a3 / a5)."
    )


def _read_file_cancellable(
    fpath: Path,
    expected_size: int,
    buf_holder: list[bytearray],
    cancel_event: Optional[threading.Event],
) -> tuple[Optional[np.ndarray], bool]:
    """Read file into a reusable per-thread bytearray in chunks, checking cancel_event."""
    if cancel_event is not None and cancel_event.is_set():
        return None, True

    target_cap = max(expected_size, READ_CHUNK_BYTES)
    if not buf_holder or len(buf_holder[0]) < target_cap:
        buf_holder[:] = [bytearray(target_cap)]
    buf = buf_holder[0]
    mv = memoryview(buf)
    offset = 0

    with open(fpath, "rb") as fh:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                return None, True
            if offset >= len(buf):
                # File grew since stat(); grow buffer smoothly.
                new_buf = bytearray(len(buf) * 2)
                new_buf[:offset] = buf[:offset]
                buf = new_buf
                buf_holder[0] = buf
                mv = memoryview(buf)
            end = min(len(buf), offset + READ_CHUNK_BYTES)
            n = fh.readinto(mv[offset:end])
            if not n:
                break
            offset += n

    return np.frombuffer(buf, dtype=np.uint8, count=offset), False


def scan_one_file(
    fpath: Path,
    layout: FileLayout,
    *,
    expected_size: int,
    buf_holder: list[bytearray],
    check_inf: bool,
    cancel_event: Optional[threading.Event] = None,
) -> FileScanResult:
    try:
        data, cancelled = _read_file_cancellable(
            fpath, expected_size, buf_holder, cancel_event
        )
    except OSError as exc:
        return FileScanResult(
            path=str(fpath),
            store_kind=layout.store_kind,
            file_size=-1,
            profile=layout.profile,
            block_size=layout.block_size,
            swa_layers=layout.swa_layers,
            error=f"Read error: {exc}",
        )
    if cancelled or data is None:
        return FileScanResult(
            path=str(fpath),
            store_kind=layout.store_kind,
            file_size=expected_size,
            profile=layout.profile,
            block_size=layout.block_size,
            swa_layers=layout.swa_layers,
            cancelled=True,
        )
    return scan_buffer(
        data, layout, str(fpath), check_inf=check_inf, cancel_event=cancel_event
    )


def run_multithreaded_scan(
    tasks: list[tuple[DiscoveredFile, FileLayout]],
    *,
    workers: int,
    check_inf: bool = False,
    stop_on_first: bool = False,
    verbose: bool = False,
    cancel_event: Optional[threading.Event] = None,
    progress: Optional[ProgressReporter] = None,
    on_file_done: Optional[Callable[[FileScanResult], None]] = None,
) -> ScanSummary:
    """Scan `(file, layout)` pairs across `workers` daemon threads with reliable cancellation."""
    if cancel_event is None:
        cancel_event = threading.Event()
    stop_event = threading.Event()

    total_files = len(tasks)
    total_bytes = sum(df.size for df, _ in tasks)
    summary = ScanSummary(files_total=total_files, bytes_total=total_bytes)
    if total_files == 0:
        return summary

    index_lock = threading.Lock()
    state_lock = threading.Lock()
    next_index = 0
    start_ts = time.monotonic()

    def should_stop() -> bool:
        return cancel_event.is_set() or stop_event.is_set()

    def worker_loop() -> None:
        nonlocal next_index
        buf_holder: list[bytearray] = []
        while not should_stop():
            with index_lock:
                if next_index >= total_files or should_stop():
                    return
                idx = next_index
                next_index += 1

            df, layout = tasks[idx]
            res = scan_one_file(
                df.path,
                layout,
                expected_size=df.size,
                buf_holder=buf_holder,
                check_inf=check_inf,
                cancel_event=cancel_event,
            )
            if res.cancelled:
                return

            bad_msg: Optional[str] = None
            err_msg: Optional[str] = None
            with state_lock:
                summary.files_scanned += 1
                summary.bytes_scanned += max(0, df.size)
                if res.error:
                    summary.error_files.append(res)
                    err_msg = f"[ERROR] {res.path}: {res.error}"
                elif res.nan_count > 0 or (check_inf and res.inf_count > 0):
                    summary.bad_files.append(res)
                    summary.total_nan_count += res.nan_count
                    summary.total_inf_count += res.inf_count
                    for hit in res.hits:
                        key = (
                            f"{res.store_kind}:{hit.component}.{hit.field}({hit.dtype})"
                        )
                        summary.component_nan_counts[key] = (
                            summary.component_nan_counts.get(key, 0) + hit.nan_count
                        )
                    if verbose or len(summary.bad_files) <= 20:
                        first = res.hits[0]
                        inf_str = f" Inf={res.inf_count}" if check_inf else ""
                        bad_msg = (
                            f"[FOUND] {res.path} | {res.store_kind.upper()} {res.profile} | "
                            f"NaN={res.nan_count}{inf_str} | "
                            f"first={first.component}/{first.layer}.{first.field}({first.dtype}) "
                            f"@0x{first.first_byte_offset:x} (0x{first.first_raw_hex})"
                        )
                    if stop_on_first:
                        stop_event.set()
                done_f = summary.files_scanned
                done_b = summary.bytes_scanned
                n_bad = len(summary.bad_files)
                n_err = len(summary.error_files)

            if err_msg is not None:
                if progress is not None:
                    progress.print_message(err_msg, to_stderr=True)
                else:
                    print(err_msg, file=sys.stderr)
            if bad_msg is not None:
                if progress is not None:
                    progress.print_message(bad_msg, to_stderr=False)
                else:
                    print(bad_msg)
            if on_file_done is not None:
                on_file_done(res)
            if progress is not None:
                progress.update_scan(
                    done_files=done_f,
                    total_files=total_files,
                    done_bytes=done_b,
                    total_bytes=total_bytes,
                    bad_files=n_bad,
                    error_files=n_err,
                    elapsed_sec=time.monotonic() - start_ts,
                )

    num_threads = max(1, min(workers, total_files))
    threads = [
        threading.Thread(target=worker_loop, name=f"ucm-nan-scan-{i}", daemon=True)
        for i in range(num_threads)
    ]
    for t in threads:
        t.start()

    # Poll with short timeouts so Python signal handlers fire promptly on Windows & Linux.
    while any(t.is_alive() for t in threads):
        for t in threads:
            if t.is_alive():
                t.join(timeout=0.05)
        if progress is not None:
            with state_lock:
                done_f = summary.files_scanned
                done_b = summary.bytes_scanned
                n_bad = len(summary.bad_files)
                n_err = len(summary.error_files)
            progress.update_scan(
                done_files=done_f,
                total_files=total_files,
                done_bytes=done_b,
                total_bytes=total_bytes,
                bad_files=n_bad,
                error_files=n_err,
                elapsed_sec=time.monotonic() - start_ts,
                cancelled=cancel_event.is_set(),
            )

    summary.elapsed_sec = time.monotonic() - start_ts
    summary.cancelled = cancel_event.is_set()
    summary.bad_files.sort(key=lambda r: r.path)
    summary.error_files.sort(key=lambda r: r.path)

    if progress is not None:
        progress.update_scan(
            done_files=summary.files_scanned,
            total_files=total_files,
            done_bytes=summary.bytes_scanned,
            total_bytes=total_bytes,
            bad_files=len(summary.bad_files),
            error_files=len(summary.error_files),
            elapsed_sec=summary.elapsed_sec,
            force=True,
            cancelled=summary.cancelled,
        )
        progress.finish()
    return summary


def print_profiles_table(c4_layers: int, c128_layers: int) -> None:
    print(
        f"{'Profile':<20} {'HW':<6} {'BS':>3} | "
        f"{'FA Size':>10} {'(Payload/Pad)':>18} | "
        f"{'WA 43L':>10} {'WA 44L(MTP)':>11} | Description"
    )
    print("-" * 126)
    for prof in PROFILES.values():
        wa43 = build_wa_layout(prof, swa_layers=43, c4_layers=c4_layers)
        wa44 = build_wa_layout(prof, swa_layers=44, c4_layers=c4_layers)
        for bs in SUPPORTED_BLOCK_SIZES:
            fa = build_fa_layout(prof, bs, c4_layers=c4_layers, c128_layers=c128_layers)
            pad = fa.aligned_bytes - fa.payload_bytes
            desc = prof.description if bs == 32 else ""
            print(
                f"{prof.name:<20} {prof.hardware:<6} {bs:>3} | "
                f"{fa.aligned_bytes:>10d} ({fa.payload_bytes:>8d}/+{pad:<4d}) | "
                f"{wa43.aligned_bytes:>10d} {wa44.aligned_bytes:>11d} | {desc}"
            )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Multithreaded NaN/Inf scanner for DeepSeek-V4-Flash KV cache files "
            "dumped by vLLM-Ascend + UCM, with live progress and reliable cancellation."
        )
    )
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="Directory or file path(s) to scan (backend root, fawa_fa/fawa_wa, or block files).",
    )
    parser.add_argument(
        "-d",
        "--dir",
        dest="dirs",
        action="append",
        type=Path,
        default=[],
        help="Directory path to scan recursively (repeatable, alternative to positional paths).",
    )
    parser.add_argument(
        "--profile",
        choices=["auto", *PROFILES.keys()],
        default="auto",
        help="Layout profile (default: auto-detect from file sizes).",
    )
    parser.add_argument(
        "--hardware",
        choices=["auto", "a2_a3", "a5"],
        default="auto",
        help="Narrow auto-detection to Ascend A2/A3 or A5.",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        choices=list(SUPPORTED_BLOCK_SIZES),
        default=None,
        help="User vLLM --block-size (32/64/128). Default: auto-detect.",
    )
    parser.add_argument(
        "--store",
        choices=["all", "fa", "wa"],
        default="all",
        help="Which FAWA store(s) to scan (default: all).",
    )
    parser.add_argument(
        "--c4-layers",
        type=int,
        default=DEFAULT_C4_LAYERS,
        help=f"Number of C4 layers (default: {DEFAULT_C4_LAYERS} for DeepSeek-V4-Flash).",
    )
    parser.add_argument(
        "--c128-layers",
        type=int,
        default=DEFAULT_C128_LAYERS,
        help=f"Number of C128 layers (default: {DEFAULT_C128_LAYERS} for DeepSeek-V4-Flash).",
    )
    parser.add_argument(
        "--swa-layers",
        type=int,
        default=None,
        help="Override number of SWA layers in WA files (default: auto-detect 43/44/43+K).",
    )
    parser.add_argument(
        "--check-inf",
        action="store_true",
        help="Also report +/-Inf values in addition to NaN.",
    )
    parser.add_argument(
        "--include-tmp",
        action="store_true",
        help="Include in-flight `.tmp` block files (skipped by default).",
    )
    parser.add_argument(
        "--all-files",
        action="store_true",
        help="Scan all non-hidden files under the directory instead of only 32-char hex UCM block names.",
    )
    parser.add_argument(
        "--skip-unknown",
        action="store_true",
        help="Skip files whose size does not match any known layout instead of failing.",
    )
    parser.add_argument(
        "-j",
        "--workers",
        type=int,
        default=min(16, (os.cpu_count() or 4)),
        help="Number of concurrent scanner threads (default: min(16, cpu_count)).",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Scan at most N files (useful for quick spot-checks).",
    )
    parser.add_argument(
        "--stop-on-first",
        action="store_true",
        help="Stop scanning as soon as the first NaN/Inf is found.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable progress bar / periodic progress output.",
    )
    parser.add_argument(
        "--progress-interval",
        type=float,
        default=None,
        help="Progress refresh interval in seconds (default: 0.2s on TTY, 5.0s on non-TTY).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-file details for every bad file and resolved layouts.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Write structured JSON report (including partial results if cancelled) to this path.",
    )
    parser.add_argument(
        "--list-profiles",
        action="store_true",
        help="Print all supported profiles and their exact FA/WA file sizes, then exit.",
    )
    return parser


def _install_signal_handlers(
    cancel_event: threading.Event,
    cancel_state: dict[str, Optional[int]],
    progress: ProgressReporter,
) -> list[tuple[int, object]]:
    """Install two-stage SIGINT/SIGTERM handlers (graceful cancel -> force exit on 2nd signal)."""
    if threading.current_thread() is not threading.main_thread():
        return []

    previous: list[tuple[int, object]] = []

    def handler(signum: int, _frame) -> None:
        sig_name = signal.Signals(signum).name
        if not cancel_event.is_set():
            cancel_state["signum"] = signum
            cancel_event.set()
            progress.print_message(
                f"[CANCEL] Received {sig_name}, stopping workers cleanly "
                f"(send {sig_name} again to force immediate exit)...",
                to_stderr=True,
            )
        else:
            sys.stderr.write(
                f"\n[CANCEL] Second {sig_name} received, forcing immediate exit.\n"
            )
            sys.stderr.flush()
            os._exit(128 + signum)

    for sig in (signal.SIGINT, getattr(signal, "SIGTERM", None)):
        if sig is None:
            continue
        try:
            prev = signal.getsignal(sig)
            signal.signal(sig, handler)
            previous.append((sig, prev))
        except (ValueError, OSError):
            pass
    return previous


def _restore_signal_handlers(previous: list[tuple[int, object]]) -> None:
    for sig, prev in previous:
        try:
            signal.signal(sig, prev)
        except (ValueError, OSError):
            pass


def _write_json_report(json_out: Path, summary: ScanSummary) -> None:
    payload = {
        "files_total": summary.files_total,
        "files_scanned": summary.files_scanned,
        "files_skipped_unknown": summary.files_skipped_unknown,
        "bytes_total": summary.bytes_total,
        "bytes_scanned": summary.bytes_scanned,
        "elapsed_sec": round(summary.elapsed_sec, 3),
        "cancelled": summary.cancelled,
        "cancel_reason": summary.cancel_reason,
        "bad_file_count": len(summary.bad_files),
        "error_file_count": len(summary.error_files),
        "total_nan_count": summary.total_nan_count,
        "total_inf_count": summary.total_inf_count,
        "component_nan_counts": summary.component_nan_counts,
        "bad_files": [asdict(r) for r in summary.bad_files],
        "errors": [asdict(r) for r in summary.error_files],
    }
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main(
    argv: Optional[list[str]] = None,
    *,
    cancel_event: Optional[threading.Event] = None,
) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.list_profiles:
        print_profiles_table(args.c4_layers, args.c128_layers)
        return 0

    all_paths = [*args.dirs, *args.paths]
    if not all_paths:
        parser.error(
            "Provide at least one directory/file path (positional or -d/--dir), or use --list-profiles."
        )

    profile_filter = None if args.profile == "auto" else args.profile
    hw_filter = None if args.hardware == "auto" else args.hardware
    if cancel_event is None:
        cancel_event = threading.Event()
    cancel_state: dict[str, Optional[int]] = {"signum": None}
    progress = ProgressReporter(
        enabled=not args.no_progress,
        interval_sec=args.progress_interval,
    )
    prev_handlers = _install_signal_handlers(cancel_event, cancel_state, progress)

    try:
        files, disc_cancelled = discover_files(
            all_paths,
            store_filter=args.store,
            include_tmp=args.include_tmp,
            all_files=args.all_files,
            cancel_event=cancel_event,
            progress=progress,
        )
        if disc_cancelled or cancel_event.is_set():
            progress.finish()
            signum = cancel_state["signum"]
            reason = signal.Signals(signum).name if signum else "cancelled"
            print(f"\n=== Scan Cancelled during discovery ({reason}) ===")
            print(f"Files discovered before cancel: {len(files)}")
            if args.json_out:
                summary = ScanSummary(
                    files_total=len(files),
                    cancelled=True,
                    cancel_reason=reason,
                )
                _write_json_report(args.json_out, summary)
                print(f"Partial JSON report written to {args.json_out}")
            return (128 + signum) if signum else 130

        if args.max_files is not None:
            files = files[: args.max_files]

        if not files:
            print("No UCM block files found.")
            return 0

        # Resolve layout per unique (store_kind, file_size).
        size_buckets: dict[tuple[str, int], int] = {}
        for df in files:
            size_buckets[(df.store_kind, df.size)] = (
                size_buckets.get((df.store_kind, df.size), 0) + 1
            )

        preferred_profile = profile_filter
        if preferred_profile is None:
            fa_profiles: set[str] = set()
            for kind, fsize in size_buckets:
                if kind == "fa":
                    cands = infer_fa_candidates(
                        fsize,
                        hardware_filter=hw_filter,
                        block_size_filter=args.block_size,
                        c4_layers=args.c4_layers,
                        c128_layers=args.c128_layers,
                    )
                    if len(cands) == 1:
                        fa_profiles.add(cands[0].profile)
            if len(fa_profiles) == 1:
                preferred_profile = next(iter(fa_profiles))

        layout_cache: dict[tuple[str, int], Optional[FileLayout]] = {}
        skipped_unknown = 0
        for (kind, fsize), count in sorted(size_buckets.items()):
            layout, err = resolve_layout_for_size(
                fsize,
                kind,
                profile=profile_filter,
                hardware=hw_filter,
                block_size=args.block_size,
                swa_layers=args.swa_layers,
                c4_layers=args.c4_layers,
                c128_layers=args.c128_layers,
                preferred_profile=preferred_profile,
            )
            if err is not None or layout is None:
                if args.skip_unknown:
                    layout_cache[(kind, fsize)] = None
                    skipped_unknown += count
                    print(f"[SKIP] ({count} files) {err}", file=sys.stderr)
                    continue
                print(f"[ERROR] ({count} files) {err}", file=sys.stderr)
                print(
                    "Hint: pass --skip-unknown to skip non-matching files.",
                    file=sys.stderr,
                )
                return 1
            layout_cache[(kind, fsize)] = layout
            if args.verbose:
                extra = (
                    f"bs={layout.block_size}"
                    if layout.store_kind == "fa"
                    else f"swa_layers={layout.swa_layers}"
                )
                print(
                    f"[LAYOUT] {layout.store_kind.upper():<2} size={fsize} ({count} files) -> "
                    f"profile={layout.profile}, {extra}, payload={layout.payload_bytes}, "
                    f"tail_pad={fsize - layout.payload_bytes}"
                )

        tasks: list[tuple[DiscoveredFile, FileLayout]] = []
        for df in files:
            layout = layout_cache[(df.store_kind, df.size)]
            if layout is not None:
                tasks.append((df, layout))

        summary = run_multithreaded_scan(
            tasks,
            workers=max(1, args.workers),
            check_inf=args.check_inf,
            stop_on_first=args.stop_on_first,
            verbose=args.verbose,
            cancel_event=cancel_event,
            progress=progress,
        )
        summary.files_skipped_unknown = skipped_unknown
        if summary.cancelled:
            signum = cancel_state["signum"]
            summary.cancel_reason = (
                signal.Signals(signum).name if signum else "cancelled"
            )

        status_header = (
            f"=== Scan Summary (CANCELLED: {summary.cancel_reason}) ==="
            if summary.cancelled
            else "=== Scan Summary ==="
        )
        print(f"\n{status_header}")
        print(f"Files scanned : {summary.files_scanned:,}/{summary.files_total:,}")
        if skipped_unknown:
            print(f"Files skipped : {skipped_unknown:,} (unrecognized size)")
        print(
            f"Data scanned  : {format_bytes(summary.bytes_scanned)}/{format_bytes(summary.bytes_total)} "
            f"in {summary.elapsed_sec:.2f}s"
        )
        print(f"Files with NaN: {sum(1 for r in summary.bad_files if r.nan_count > 0)}")
        print(f"Total NaN vals: {summary.total_nan_count}")
        if args.check_inf:
            print(
                f"Files with Inf: {sum(1 for r in summary.bad_files if r.inf_count > 0)}"
            )
            print(f"Total Inf vals: {summary.total_inf_count}")
        if summary.error_files:
            print(f"Read errors   : {len(summary.error_files)}")
        if summary.component_nan_counts:
            print("Breakdown by component:")
            for comp, cnt in sorted(
                summary.component_nan_counts.items(), key=lambda kv: (-kv[1], kv[0])
            ):
                print(f"  {comp:<42} {cnt}")

        if args.json_out:
            _write_json_report(args.json_out, summary)
            print(f"JSON report written to {args.json_out}")

        if summary.cancelled:
            signum = cancel_state["signum"]
            return (128 + signum) if signum else 130
        if summary.error_files:
            return 1
        if summary.total_nan_count > 0 or (
            args.check_inf and summary.total_inf_count > 0
        ):
            return 2
        return 0
    finally:
        _restore_signal_handlers(prev_handlers)


if __name__ == "__main__":
    raise SystemExit(main())
