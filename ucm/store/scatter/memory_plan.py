from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

DEFAULT_WINDOW_BLOCKS = 4
COPY_CHUNK_BYTES = 32 * 1024
DEFAULT_AIV_CORES = 2
MAX_COPY_WORKERS = 40
DEFAULT_LOAD_SLOTS = 2
DEFAULT_FA_LOAD_SLOTS = 4
DEFAULT_WA_LOAD_SLOTS = 1
DEFAULT_DUMP_SLOTS = 2


@dataclass(frozen=True)
class ScatterStageMemoryPlan:
    shard_size: int
    tensor_count: int
    chunk_count: int
    window_blocks: int
    load_slots: int
    dump_slots: int
    load_staging_bytes: int
    dump_staging_bytes: int
    chunk_layout_bytes: int
    load_address_bytes: int
    dump_address_bytes: int

    @property
    def payload_bytes(self) -> int:
        return self.load_staging_bytes + self.dump_staging_bytes

    @property
    def metadata_bytes(self) -> int:
        return (
            self.chunk_layout_bytes + self.load_address_bytes + self.dump_address_bytes
        )

    @property
    def total_bytes(self) -> int:
        return self.payload_bytes + self.metadata_bytes


@dataclass(frozen=True)
class ScatterWorkerMemoryPlan:
    stages: tuple[ScatterStageMemoryPlan, ...]

    @property
    def total_bytes(self) -> int:
        return sum(stage.total_bytes for stage in self.stages)


def calculate_stage_memory_plan(
    tensor_sizes: Sequence[int],
    shard_size: int,
    load_slots: int = DEFAULT_LOAD_SLOTS,
    dump_slots: int = DEFAULT_DUMP_SLOTS,
    window_blocks: int = DEFAULT_WINDOW_BLOCKS,
) -> ScatterStageMemoryPlan:
    """Compute exact HBM bytes allocated by one ScatterStore stage."""
    sizes = tuple(int(size) for size in tensor_sizes)
    if not sizes or any(size < 0 for size in sizes):
        raise ValueError("tensor_sizes must be non-empty and non-negative")
    shard_size = int(shard_size)
    load_slots = int(load_slots)
    dump_slots = int(dump_slots)
    window_blocks = int(window_blocks)
    if shard_size <= 0 or load_slots <= 0 or dump_slots <= 0 or window_blocks <= 0:
        raise ValueError(
            "shard_size, load_slots, dump_slots, and window_blocks must be positive"
        )
    logical_size = sum(sizes)
    if logical_size <= 0 or logical_size > shard_size:
        raise ValueError(
            f"tensor_sizes sum {logical_size} must be in (0, shard_size={shard_size}]"
        )

    chunk_count = sum(
        (size + COPY_CHUNK_BYTES - 1) // COPY_CHUNK_BYTES for size in sizes
    )
    window_payload_bytes = window_blocks * shard_size
    window_address_bytes = window_blocks * len(sizes) * 8

    return ScatterStageMemoryPlan(
        shard_size=shard_size,
        tensor_count=len(sizes),
        chunk_count=chunk_count,
        window_blocks=window_blocks,
        load_slots=load_slots,
        dump_slots=dump_slots,
        load_staging_bytes=load_slots * window_payload_bytes,
        dump_staging_bytes=dump_slots * window_payload_bytes,
        chunk_layout_bytes=chunk_count * 4 * 8,
        load_address_bytes=load_slots * window_address_bytes,
        dump_address_bytes=dump_slots * window_address_bytes,
    )


def calculate_worker_memory_plan(
    stages: Iterable[ScatterStageMemoryPlan],
) -> ScatterWorkerMemoryPlan:
    return ScatterWorkerMemoryPlan(tuple(stages))
