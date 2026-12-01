from __future__ import annotations

from typing import Any

from ucm.store.scatter.memory_plan import (
    DEFAULT_DUMP_SLOTS,
    DEFAULT_FA_LOAD_SLOTS,
    DEFAULT_LOAD_SLOTS,
    DEFAULT_WA_LOAD_SLOTS,
    DEFAULT_WINDOW_BLOCKS,
    calculate_stage_memory_plan,
)


def get_scatter_pipeline_config(vllm_config: Any) -> dict[str, Any] | None:
    """Return UCM connector config when ScatterStore is active, else None."""
    kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
    if kv_transfer_config is None:
        return None

    from ucm.utils import Config

    launch_config = Config(kv_transfer_config).get_config()
    connectors = launch_config.get("ucm_connectors", [])
    if len(connectors) != 1:
        return None
    connector = connectors[0]
    if connector.get("ucm_connector_name") != "UcmPipelineStore":
        return None
    config = dict(connector.get("ucm_connector_config", {}))
    if "Scatter" not in str(config.get("store_pipeline", "")).split("|"):
        return None
    config["use_layerwise"] = bool(launch_config.get("use_layerwise", False))
    return config


def calculate_vllm_reservation(worker: Any) -> int:
    """Return device HBM bytes to reserve for ScatterStore before KV allocation."""
    config = get_scatter_pipeline_config(worker.vllm_config)
    if config is None:
        return 0

    specs = worker.model_runner.get_kv_cache_spec()
    if not specs:
        return 0

    def align_4k(value: int) -> int:
        return (value + 4095) // 4096 * 4096

    def unwrap_spec(spec: Any) -> Any:
        nested = getattr(spec, "kv_cache_specs", None)
        return next(iter(nested.values())) if nested else spec

    def stage_suffix(spec: Any) -> str:
        inner = unwrap_spec(spec)
        return "wa" if getattr(inner, "sliding_window", None) is not None else "fa"

    def stage_int(suffix: str, key: str, default: int) -> int:
        value = int(config.get(f"{key}_{suffix}", config.get(key, default)))
        if value <= 0:
            raise ValueError(f"{key} must be positive, got {value}")
        return value

    def wa_tail_blocks(spec: Any) -> int:
        inner = unwrap_spec(spec)
        sliding_window = getattr(inner, "sliding_window", None)
        block_size = getattr(inner, "block_size", None)
        if (
            isinstance(sliding_window, int)
            and sliding_window > 0
            and isinstance(block_size, int)
            and block_size > 0
        ):
            return max(1, (sliding_window + block_size - 1) // block_size)
        return 1

    explicit_bpc = config.get("scatter_blocks_per_chunk")
    if explicit_bpc is not None:
        blocks_per_chunk = int(explicit_bpc)
    else:
        model_runner = getattr(worker, "model_runner", None)
        connector = None
        for attr in ("kv_connector", "_kv_connector", "connector"):
            connector = getattr(model_runner, attr, None)
            if connector is not None:
                break
        blocks_per_chunk = int(getattr(connector, "blocks_per_chunk", 1))
    if blocks_per_chunk <= 0:
        raise ValueError(
            f"scatter blocks_per_chunk must be positive, got {blocks_per_chunk}"
        )

    spec_values = list(specs.values())
    page_sizes = [int(spec.page_size_bytes) for spec in spec_values]
    if any(size <= 0 for size in page_sizes):
        raise ValueError("KV cache specs contain a non-positive page size")

    suffixes = {stage_suffix(spec) for spec in spec_values}
    if suffixes == {"fa", "wa"}:
        fa_sizes = [
            int(spec.page_size_bytes)
            for spec in spec_values
            if stage_suffix(spec) == "fa"
        ] * blocks_per_chunk
        wa_sizes = [
            int(spec.page_size_bytes)
            for spec in spec_values
            if stage_suffix(spec) == "wa"
            for _ in range(wa_tail_blocks(spec))
        ]
        fa_plan = calculate_stage_memory_plan(
            tensor_sizes=fa_sizes,
            shard_size=align_4k(sum(fa_sizes)),
            load_slots=stage_int("fa", "scatter_load_slots", DEFAULT_FA_LOAD_SLOTS),
            dump_slots=stage_int("fa", "scatter_dump_slots", DEFAULT_DUMP_SLOTS),
            window_blocks=stage_int(
                "fa", "scatter_window_blocks", DEFAULT_WINDOW_BLOCKS
            ),
        )
        wa_plan = calculate_stage_memory_plan(
            tensor_sizes=wa_sizes,
            shard_size=align_4k(sum(wa_sizes)),
            load_slots=stage_int("wa", "scatter_load_slots", DEFAULT_WA_LOAD_SLOTS),
            dump_slots=stage_int("wa", "scatter_dump_slots", DEFAULT_DUMP_SLOTS),
            window_blocks=stage_int(
                "wa", "scatter_window_blocks", DEFAULT_WINDOW_BLOCKS
            ),
        )
        return fa_plan.total_bytes + wa_plan.total_bytes

    window_blocks = int(config.get("scatter_window_blocks", DEFAULT_WINDOW_BLOCKS))
    load_slots = int(config.get("scatter_load_slots", DEFAULT_LOAD_SLOTS))
    dump_slots = int(config.get("scatter_dump_slots", DEFAULT_DUMP_SLOTS))

    if bool(config.get("use_layerwise", False)):
        return max(
            calculate_stage_memory_plan(
                tensor_sizes=[size] * blocks_per_chunk,
                shard_size=align_4k(size * blocks_per_chunk),
                load_slots=load_slots,
                dump_slots=dump_slots,
                window_blocks=window_blocks,
            ).total_bytes
            for size in page_sizes
        )

    tensor_sizes = page_sizes * blocks_per_chunk
    return calculate_stage_memory_plan(
        tensor_sizes=tensor_sizes,
        shard_size=align_4k(sum(tensor_sizes)),
        load_slots=load_slots,
        dump_slots=dump_slots,
        window_blocks=window_blocks,
    ).total_bytes
