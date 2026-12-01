import ast
import ctypes
import importlib
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _isolated_ucm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(REPO_ROOT))

    def ensure_package(name: str, path: Path) -> None:
        if name in sys.modules:
            return
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(path)]
        monkeypatch.setitem(sys.modules, name, pkg)
        parent_name, _, attr = name.rpartition(".")
        if parent_name and parent_name in sys.modules:
            monkeypatch.setattr(sys.modules[parent_name], attr, pkg, raising=False)

    ensure_package("ucm", REPO_ROOT / "ucm")
    ensure_package("ucm.store", REPO_ROOT / "ucm" / "store")

    existing_logger = sys.modules.get("ucm.logger")
    if existing_logger is None or getattr(existing_logger, "__file__", None) is None:
        fake_logger_mod = types.ModuleType("ucm.logger")
        fake_logger = types.SimpleNamespace(
            info=lambda *a, **k: None,
            warning=lambda *a, **k: None,
            error=lambda *a, **k: None,
            debug=lambda *a, **k: None,
        )
        fake_logger_mod.init_logger = lambda name: fake_logger
        monkeypatch.setitem(sys.modules, "ucm.logger", fake_logger_mod)

    try:
        import yaml  # noqa: F401
    except ImportError:
        fake_yaml = types.ModuleType("yaml")
        fake_yaml.YAMLError = ValueError
        fake_yaml.safe_load = lambda stream: {}
        monkeypatch.setitem(sys.modules, "yaml", fake_yaml)

    existing_utils = sys.modules.get("ucm.utils")
    if existing_utils is None or getattr(existing_utils, "__file__", None) is None:
        utils_spec = importlib.util.spec_from_file_location(
            "ucm.utils", REPO_ROOT / "ucm" / "utils.py"
        )
        assert utils_spec is not None and utils_spec.loader is not None
        real_utils = importlib.util.module_from_spec(utils_spec)
        monkeypatch.setitem(sys.modules, "ucm.utils", real_utils)
        utils_spec.loader.exec_module(real_utils)


@dataclass
class _FakeSpec:
    page_size_bytes: int
    block_size: int = 128
    sliding_window: int | None = None


class _FakeModelRunner:
    def __init__(self, specs: dict[str, Any], blocks_per_chunk: int = 1) -> None:
        self._specs = specs
        self.kv_connector = types.SimpleNamespace(blocks_per_chunk=blocks_per_chunk)

    def get_kv_cache_spec(self) -> dict[str, Any]:
        return self._specs


def _make_worker(
    store_pipeline: str,
    specs: dict[str, Any],
    *,
    use_layerwise: bool = False,
    extra_connector_config: dict[str, Any] | None = None,
    blocks_per_chunk: int = 1,
) -> Any:
    connector_cfg: dict[str, Any] = {"store_pipeline": store_pipeline}
    if extra_connector_config:
        connector_cfg.update(extra_connector_config)
    kv_transfer_config = types.SimpleNamespace(
        kv_connector="UCMConnector",
        kv_connector_extra_config={
            "use_layerwise": use_layerwise,
            "ucm_connectors": [
                {
                    "ucm_connector_name": "UcmPipelineStore",
                    "ucm_connector_config": connector_cfg,
                }
            ],
        },
    )
    vllm_config = types.SimpleNamespace(kv_transfer_config=kv_transfer_config)
    return types.SimpleNamespace(
        vllm_config=vllm_config,
        model_runner=_FakeModelRunner(specs, blocks_per_chunk=blocks_per_chunk),
    )


def test_stage_memory_plan_exact_bytes() -> None:
    from ucm.store.scatter.memory_plan import (
        DEFAULT_AIV_CORES,
        calculate_stage_memory_plan,
        calculate_worker_memory_plan,
    )

    assert DEFAULT_AIV_CORES == 2
    sizes = [32 * 1024 + 512, 4096, 0, 1024]
    shard_size = 40960
    plan = calculate_stage_memory_plan(
        tensor_sizes=sizes,
        shard_size=shard_size,
        load_slots=3,
        dump_slots=2,
        window_blocks=4,
    )
    assert plan.tensor_count == 4
    assert plan.chunk_count == 4
    assert plan.load_staging_bytes == 3 * 4 * shard_size
    assert plan.dump_staging_bytes == 2 * 4 * shard_size
    assert plan.chunk_layout_bytes == 4 * 4 * 8
    assert plan.load_address_bytes == 3 * 4 * 4 * 8
    assert plan.dump_address_bytes == 2 * 4 * 4 * 8
    assert plan.total_bytes == plan.payload_bytes + plan.metadata_bytes

    worker_plan = calculate_worker_memory_plan([plan, plan])
    assert worker_plan.total_bytes == 2 * plan.total_bytes


@pytest.mark.parametrize(
    ("sizes", "shard_size", "load_slots", "dump_slots", "window_blocks"),
    [
        ([], 4096, 2, 2, 4),
        ([0, 0], 4096, 2, 2, 4),
        ([-1], 4096, 2, 2, 4),
        ([8192], 4096, 2, 2, 4),
        ([4096], 4096, 0, 2, 4),
        ([4096], 4096, 2, 0, 4),
        ([4096], 4096, 2, 2, 0),
    ],
)
def test_stage_memory_plan_rejects_invalid_inputs(
    sizes: list[int],
    shard_size: int,
    load_slots: int,
    dump_slots: int,
    window_blocks: int,
) -> None:
    from ucm.store.scatter.memory_plan import calculate_stage_memory_plan

    with pytest.raises(ValueError):
        calculate_stage_memory_plan(
            sizes,
            shard_size=shard_size,
            load_slots=load_slots,
            dump_slots=dump_slots,
            window_blocks=window_blocks,
        )


def test_reservation_returns_zero_for_non_scatter_pipeline() -> None:
    from ucm.store.scatter.reservation import (
        calculate_vllm_reservation,
        get_scatter_pipeline_config,
    )

    worker = _make_worker("Cache|Posix", {"l0": _FakeSpec(16384)})
    assert get_scatter_pipeline_config(worker.vllm_config) is None
    assert calculate_vllm_reservation(worker) == 0


def test_reservation_whole_block_and_layerwise() -> None:
    from ucm.store.scatter.memory_plan import (
        DEFAULT_DUMP_SLOTS,
        DEFAULT_LOAD_SLOTS,
        DEFAULT_WINDOW_BLOCKS,
        calculate_stage_memory_plan,
    )
    from ucm.store.scatter.reservation import calculate_vllm_reservation

    specs = {"l0": _FakeSpec(6000), "l1": _FakeSpec(10000)}
    whole_worker = _make_worker(
        "Scatter|Cache|Posix",
        specs,
        use_layerwise=False,
        blocks_per_chunk=2,
    )
    expected_whole = calculate_stage_memory_plan(
        tensor_sizes=[6000, 10000, 6000, 10000],
        shard_size=32768,
        load_slots=DEFAULT_LOAD_SLOTS,
        dump_slots=DEFAULT_DUMP_SLOTS,
        window_blocks=DEFAULT_WINDOW_BLOCKS,
    ).total_bytes
    assert calculate_vllm_reservation(whole_worker) == expected_whole

    layerwise_worker = _make_worker(
        "Scatter|Cache|Posix",
        specs,
        use_layerwise=True,
        extra_connector_config={"scatter_window_blocks": 8, "scatter_load_slots": 3},
    )
    expected_layerwise = calculate_stage_memory_plan(
        tensor_sizes=[10000],
        shard_size=12288,
        load_slots=3,
        dump_slots=DEFAULT_DUMP_SLOTS,
        window_blocks=8,
    ).total_bytes
    assert calculate_vllm_reservation(layerwise_worker) == expected_layerwise


def test_reservation_fawa_accounts_for_wa_tail_blocks_and_stage_overrides() -> None:
    from ucm.store.scatter.memory_plan import (
        DEFAULT_DUMP_SLOTS,
        DEFAULT_FA_LOAD_SLOTS,
        DEFAULT_WA_LOAD_SLOTS,
        calculate_stage_memory_plan,
    )
    from ucm.store.scatter.reservation import calculate_vllm_reservation

    specs = {
        "fa0": _FakeSpec(page_size_bytes=8192, block_size=128, sliding_window=None),
        "wa0": _FakeSpec(page_size_bytes=4096, block_size=64, sliding_window=256),
    }
    worker = _make_worker(
        "Scatter|Cache|Posix",
        specs,
        extra_connector_config={
            "scatter_window_blocks_fa": 6,
            "scatter_window_blocks_wa": 2,
        },
    )
    fa_expected = calculate_stage_memory_plan(
        tensor_sizes=[8192],
        shard_size=8192,
        load_slots=DEFAULT_FA_LOAD_SLOTS,
        dump_slots=DEFAULT_DUMP_SLOTS,
        window_blocks=6,
    ).total_bytes
    wa_expected = calculate_stage_memory_plan(
        tensor_sizes=[4096] * 4,
        shard_size=16384,
        load_slots=DEFAULT_WA_LOAD_SLOTS,
        dump_slots=DEFAULT_DUMP_SLOTS,
        window_blocks=2,
    ).total_bytes
    assert calculate_vllm_reservation(worker) == fa_expected + wa_expected


def test_pipeline_connector_scatter_stage_configs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _UnionableMeta(type):
        def __ror__(cls, other: Any) -> Any:
            return object

    try:
        import numpy  # noqa: F401
    except ImportError:
        fake_np = types.ModuleType("numpy")
        fake_np.ndarray = _UnionableMeta("ndarray", (), {})
        fake_np.uint8 = int
        fake_np.uint64 = int
        monkeypatch.setitem(sys.modules, "numpy", fake_np)

    try:
        import torch  # noqa: F401
    except ImportError:
        fake_torch = types.ModuleType("torch")
        fake_torch.Tensor = type("Tensor", (), {})
        monkeypatch.setitem(sys.modules, "torch", fake_torch)

    fake_store_v1 = types.ModuleType("ucm.store.ucmstore_v1")
    fake_store_v1.Task = type("Task", (), {})

    class _BaseStore:
        def __init__(self, config: dict[str, object]) -> None:
            self.config = config

    fake_store_v1.UcmKVStoreBaseV1 = _BaseStore
    monkeypatch.setitem(sys.modules, "ucm.store.ucmstore_v1", fake_store_v1)

    fake_reporter = types.ModuleType("ucm.store.yuanrongstore.resource_reporter")
    fake_reporter.start_yuanrong_resource_reporter = lambda config: None
    fake_yuanrong_pkg = types.ModuleType("ucm.store.yuanrongstore")
    fake_yuanrong_pkg.__path__ = []
    monkeypatch.setitem(sys.modules, "ucm.store.yuanrongstore", fake_yuanrong_pkg)
    monkeypatch.setitem(
        sys.modules, "ucm.store.yuanrongstore.resource_reporter", fake_reporter
    )

    fake_ext = types.ModuleType("ucm.store.pipeline.ucmpipelinestore")

    class _FakePipelineStore:
        def __init__(self) -> None:
            self.stacked: list[tuple[str, str, dict[str, object]]] = []

        def Stack(self, name: str, path: str, cfg: dict[str, object]) -> None:
            self.stacked.append((name, path, dict(cfg)))

        def Self(self) -> int:
            return 0

    fake_ext.PipelineStore = _FakePipelineStore
    fake_ext.StoreNotFoundError = RuntimeError
    fake_ext.StoreUnhealthyError = RuntimeError
    monkeypatch.setitem(sys.modules, "ucm.store.pipeline.ucmpipelinestore", fake_ext)
    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: None)

    connector_path = REPO_ROOT / "ucm" / "store" / "pipeline" / "connector.py"
    spec = importlib.util.spec_from_file_location(
        "scatter_pipeline_connector_under_test", connector_path
    )
    assert spec is not None and spec.loader is not None
    pipeline_connector = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, pipeline_connector)
    spec.loader.exec_module(pipeline_connector)

    worker_cfg = {
        "store_pipeline": "Scatter|Cache|Posix",
        "device_id": 0,
        "shard_size": 16384,
        "block_size": 16384,
        "tensor_size_list": [4096, 8192, 4096],
        "share_buffer_enable": True,
        "local_rank_size": 8,
        "cache_io_aggregation": True,
        "cache_sdma_direct": True,
        "use_gdr": True,
        "gpu_kv_buffer_addrs": [12345],
        "gpu_kv_buffer_sizes": [65536],
    }
    worker_store = pipeline_connector.UcmPipelineStore(worker_cfg)
    names = [entry[0] for entry in worker_store.store_.stacked]
    assert names == ["Posix", "Cache", "Scatter"]

    posix_cfg = worker_store.store_.stacked[0][2]
    cache_cfg = worker_store.store_.stacked[1][2]
    scatter_cfg = worker_store.store_.stacked[2][2]
    assert posix_cfg["tensor_size"] == 16384
    assert cache_cfg["tensor_size_list"] == [16384]
    assert cache_cfg["share_buffer_enable"] is True
    assert cache_cfg["local_rank_size"] == 8
    assert cache_cfg["cache_io_aggregation"] is False
    assert cache_cfg["cache_sdma_direct"] is False
    assert cache_cfg["use_gdr"] is False
    assert "gpu_kv_buffer_addrs" not in cache_cfg
    assert scatter_cfg["tensor_size_list"] == [4096, 8192, 4096]
    assert scatter_cfg["gpu_kv_buffer_addrs"] == [12345]

    sched_cfg = {
        "store_pipeline": "Scatter|Cache|Posix",
        "device_id": -1,
        "block_size": 16384,
    }
    sched_store = pipeline_connector.UcmPipelineStore(sched_cfg)
    assert [entry[0] for entry in sched_store.store_.stacked] == ["Posix", "Cache"]


def test_scatter_metrics_match_example_yaml() -> None:
    from ucm.default_metrics_config import DEFAULT_METRICS_CONFIG

    py_scatter = [
        entry
        for entry in DEFAULT_METRICS_CONFIG["histogram"]
        if entry["name"].startswith("scatter_")
    ]
    assert len(py_scatter) == 18

    yaml_lines = (
        (REPO_ROOT / "examples" / "metrics" / "metrics_configs.yaml")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    yaml_scatter: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    idx = 0
    while idx < len(yaml_lines):
        stripped = yaml_lines[idx].split("#", 1)[0].strip()
        if stripped.startswith("- name:"):
            name = ast.literal_eval(stripped.split(":", 1)[1].strip())
            if isinstance(name, str) and name.startswith("scatter_"):
                current = {"name": name}
                yaml_scatter.append(current)
            else:
                current = None
        elif current is not None and ":" in stripped:
            key, _, val = stripped.partition(":")
            val = val.strip()
            if key == "buckets":
                while "]" not in val:
                    idx += 1
                    val += " " + yaml_lines[idx].split("#", 1)[0].strip()
            current[key] = ast.literal_eval(val)
        idx += 1

    assert py_scatter == yaml_scatter
