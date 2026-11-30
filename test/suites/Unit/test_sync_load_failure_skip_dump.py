"""CPU regressions for skipping same-step KV dumps after sync load failures.

Production connector methods and RankConsistencyManager execute via AST
extraction without requiring torch, vLLM, or NPU libraries. The Store is
simulated so the tests isolate load-failure -> skip-dump -> finish-lifecycle
invariants across Direct, Layerwise, FAWA, and HLA connectors.
"""

import ast
import math
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
UCM_PATH = ROOT / "ucm/integration/vllm/ucm_connector.py"
HMA_PATH = ROOT / "ucm/integration/vllm/hma_connector.py"
HLA_PATH = ROOT / "ucm/integration/vllm/hla_connector.py"
CONSISTENCY_PATH = ROOT / "ucm/integration/vllm/rank_consistency.py"
ERRORS_PATH = ROOT / "ucm/store/pipeline/errors.py"


def _load_consistency_types():
    ns = {"logger": Mock()}
    for path in (ERRORS_PATH, CONSISTENCY_PATH):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        module = ast.parse("from __future__ import annotations")
        module.body.extend(n for n in tree.body if isinstance(n, ast.ClassDef))
        exec(compile(module, str(path), "exec"), ns)
    return ns


def _load_class(path: Path, class_name: str, methods: set[str], extra_ns: dict):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name
    )
    cls.body = [
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in methods
    ]
    cls.bases = [ast.Name(id="Base", ctx=ast.Load())] if "Base" in extra_ns else []
    cls.decorator_list = []
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            cls,
        ],
        type_ignores=[],
    )
    ns = dict(extra_ns)
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), ns)
    return ns[class_name]


def _pending_dump_task(**kwargs):
    kwargs.setdefault("wait_for_save_start_ms", 0.0)
    return NS(**kwargs)


class FakeStore:
    def __init__(self, *, fail_load_submit=set(), fail_load_wait=set()):
        self.fail_load_submit = set(fail_load_submit)
        self.fail_load_wait = set(fail_load_wait)
        self.dumped: list[tuple[list[bytes], list[int], int]] = []
        self.tasks = []

    def load_data(self, keys, shard_indices, ptrs, **_kwargs):
        shard = shard_indices[0] if shard_indices else 0
        for key in keys:
            if (key, shard) in self.fail_load_submit or key in self.fail_load_submit:
                raise RuntimeError(f"injected load submit error for {key!r}")
        task = NS(kind="load", keys=list(keys), shard=shard)
        self.tasks.append(task)
        return task

    def dump_data(self, keys, shard_indices, ptrs, event_handle):
        assert len(keys) == len(
            ptrs
        ), f"ptr row count {len(ptrs)} does not match key count {len(keys)}"
        self.dumped.append((list(keys), list(shard_indices), len(ptrs)))
        task = NS(kind="dump", keys=list(keys), done=False)
        self.tasks.append(task)
        return task

    def check(self, task):
        return getattr(task, "done", False)

    def wait(self, task):
        if task.kind == "load":
            for key in task.keys:
                if (
                    key,
                    task.shard,
                ) in self.fail_load_wait or key in self.fail_load_wait:
                    raise RuntimeError(f"injected load wait error for {key!r}")
        task.done = True


def _worker_meta():
    failed: set[str] = set()
    return NS(
        load_failed_reqs=failed,
        missing_reqs=set(),
        missing_blocks=set(),
        dump_succeeded_blocks=set(),
        mark_failed=failed.add,
    )


# ---------------------------------------------------------------------------
# 1. UCMFAWAConnector (hma_connector.py)
# ---------------------------------------------------------------------------


def _make_fawa_connector(owner_rank: int, owner_size: int, *, wa_block_wise: bool):
    submitted: dict[str, tuple[list[bytes], dict[str, set[bytes]]]] = {}

    class Base:
        def bind_connector_metadata(self, connector_metadata):
            self._connector_metadata = connector_metadata

    direct_cls = _load_class(
        UCM_PATH,
        "UCMDirectConnector",
        {"bind_connector_metadata"},
        {"Base": Base},
    )
    fawa_cls = _load_class(
        HMA_PATH,
        "UCMFAWAConnector",
        {"_handle_load_err", "_get_mla_dump_slice", "wait_for_save"},
        {
            "Base": direct_cls,
            "np": np,
            "logger": Mock(),
            "ucmmetrics": Mock(),
            "UCMFAWAConnectorMetadata": NS,
        },
    )

    obj = fawa_cls()
    obj.fa_group_ids = [0]
    obj.window_group_ids = [1]
    obj.group_metas = {1: NS(tail_blocks=2)}
    obj.fa_store = object()
    obj.wa_store = object()
    obj.wa_dump_block_wise = wa_block_wise
    obj.dump_owner_rank = owner_rank
    obj.dump_owner_size = owner_size
    obj.tp_dump_tasks = {}
    obj.file_size = {"FA": 16, "WA": 8}
    obj._failure_req_ids = set()
    obj._connector_worker_meta = _worker_meta()
    obj._poll_completed_dump_tasks = lambda: None
    obj._get_event_handle = lambda: 1
    obj._get_request_all_block_ids = lambda _rid: [101, 102]
    obj._record_load_error = Mock()
    obj._extract_fa_ptr = lambda keys, *_a, **_kw: np.zeros(
        (len(keys), 2), dtype=np.uint64
    )
    obj._extract_wa_ptr = lambda keys, *_a, **_kw: np.zeros(
        (len(keys), 2), dtype=np.uint64
    )

    def submit(label, _store, keys, _ptrs, _event, blocks_by_request):
        submitted[label] = (list(keys), blocks_by_request)
        return NS(key_count=len(keys))

    obj._submit_dump_task = submit
    return obj, submitted


def _fawa_request(prefix: str, start: int, count: int):
    positions = list(range(start, start + count))
    return NS(
        dump_keys=[f"{prefix}:{p}".encode() for p in positions],
        dump_hash_start=start,
        dump_hash_end=start + count,
        dump_vllm_block_ids=(
            [1000 + p for p in positions],
            [2000 + p * 2 + t for p in positions for t in range(2)],
        ),
    )


@pytest.mark.parametrize("owner_size", [1, 4])
@pytest.mark.parametrize("wa_block_wise", [True, False])
def test_fawa_wait_for_save_skips_sync_load_failed_request(owner_size, wa_block_wise):
    metadata = NS(
        request_meta={
            "failed": _fawa_request("failed", 0, 4),
            "healthy": _fawa_request("healthy", 0, 4),
        }
    )
    all_fa, all_wa = [], []
    for owner in range(owner_size):
        obj, submitted = _make_fawa_connector(
            owner, owner_size, wa_block_wise=wa_block_wise
        )
        obj._get_connector_metadata = lambda: metadata
        obj._handle_load_err("failed")
        obj.wait_for_save()
        fa_keys, fa_by_req = submitted.get("FA", ([], {}))
        wa_keys, wa_by_req = submitted.get("WA", ([], {}))
        assert "failed" not in fa_by_req
        assert "failed" not in wa_by_req
        assert all(not k.startswith(b"failed:") for k in fa_keys)
        assert all(not k.startswith(b"failed:") for k in wa_keys)
        all_fa.extend(fa_keys)
        all_wa.extend(wa_keys)

    expected_healthy = metadata.request_meta["healthy"].dump_keys
    assert sorted(all_fa) == sorted(expected_healthy)
    if wa_block_wise:
        assert sorted(all_wa) == sorted(expected_healthy)
    else:
        assert all_wa == [expected_healthy[-1]]


def test_fawa_chunk_wa_ring_index_stays_aligned_when_only_one_rank_fails():
    metadata = NS(
        request_meta={
            "failed": _fawa_request("failed", 0, 2),
            "healthy": _fawa_request("healthy", 0, 2),
        }
    )
    healthy_wa_dumps = []
    for owner in range(2):
        obj, submitted = _make_fawa_connector(owner, 2, wa_block_wise=False)
        obj._get_connector_metadata = lambda: metadata
        if owner == 0:
            obj._handle_load_err("failed")
        obj.wait_for_save()
        _, wa_by_req = submitted.get("WA", ([], {}))
        if "healthy" in wa_by_req:
            healthy_wa_dumps.append(owner)
    assert healthy_wa_dumps == [1]


def test_fawa_bind_connector_metadata_clears_failure_for_retry_step():
    obj, submitted = _make_fawa_connector(0, 1, wa_block_wise=True)
    metadata = NS(request_meta={"req": _fawa_request("req", 0, 2)})
    obj._get_connector_metadata = lambda: metadata
    obj._handle_load_err("req")
    obj.wait_for_save()
    assert submitted == {}

    # Next step (e.g. recompute retry) starts with bind_connector_metadata.
    obj.bind_connector_metadata(metadata)
    obj.wait_for_save()
    assert submitted["FA"][0] == metadata.request_meta["req"].dump_keys


# ---------------------------------------------------------------------------
# 2. UCMDirectConnector (ucm_connector.py)
# ---------------------------------------------------------------------------


def _make_direct_connector(store: FakeStore):
    types_ns = _load_consistency_types()

    class Base:
        def bind_connector_metadata(self, connector_metadata):
            self._connector_metadata = connector_metadata

    direct_cls = _load_class(
        UCM_PATH,
        "UCMDirectConnector",
        {
            "bind_connector_metadata",
            "start_load_kv",
            "wait_for_save",
            "_poll_pending_dump_tasks",
            "_wait_pending_dump_task",
            "_release_dump_event_handle",
            "_non_negative_ms",
            "get_finished",
            "_record_load_error",
        },
        {
            "Base": Base,
            "time": time,
            "math": math,
            "logger": Mock(),
            "ucmmetrics": Mock(),
            "PendingDumpTask": _pending_dump_task,
            "UCMConnectorMetadata": NS,
        },
    )
    obj = direct_cls()
    obj.store = store
    obj._rank_consistency = types_ns["RankConsistencyManager"](
        is_scheduler=False, use_consistency_manager=True
    )
    obj._invalid_block_ids = set()
    obj._failure_req_ids = set()
    obj._async_dump_req_ids = set()
    obj._pending_dump_tasks = []
    obj._connector_worker_meta = _worker_meta()
    obj._skip_null_vllm_blocks = False
    obj.tp_rank = 0
    obj.tp_size = 1
    obj.cp_world_size = 1
    obj.is_mla = False
    obj.enable_event_sync = False
    obj.device = None
    obj.block_data_size = 16
    obj.kv_cache_layout = NS(
        extract_block_addrs=lambda ids: np.array([[b, b] for b in ids], dtype=np.uint64)
    )
    obj._get_rank_dump_blocks = lambda req: req.dump_block_ids
    obj._get_event_handle = lambda: 0
    obj._poll_pending_load_tasks = lambda: set()
    return obj


@pytest.mark.parametrize("failure_stage", ["submit", "wait"])
def test_direct_sync_load_failure_skips_dump_and_keeps_block_release(failure_stage):
    store = FakeStore(
        fail_load_submit={b"bad_load"} if failure_stage == "submit" else set(),
        fail_load_wait={b"bad_load"} if failure_stage == "wait" else set(),
    )
    worker = _make_direct_connector(store)
    metadata = NS(
        request_meta={
            "failed": NS(
                load_block_ids=([b"bad_load"], [10]),
                dump_block_ids=([b"bad_dump"], [11]),
                load_async=False,
            ),
            "healthy": NS(
                load_block_ids=([b"ok_load"], [20]),
                dump_block_ids=([b"ok_dump"], [21]),
                load_async=False,
            ),
        }
    )
    worker.bind_connector_metadata(metadata)
    worker._get_connector_metadata = lambda: metadata
    worker.start_load_kv(NS())
    worker.wait_for_save()

    assert worker._failure_req_ids == {"failed"}
    assert store.dumped == [([b"ok_dump"], [0], 1)]

    # Scheduler registered both requests in _async_dump_req_ids before forward;
    # worker must still report both finished_sending so blocks do not leak.
    finished_sending, finished_recving = worker.get_finished({"failed", "healthy"})
    assert finished_sending == {"failed", "healthy"}
    assert finished_recving is None

    worker._rank_consistency.update_worker_meta(worker._connector_worker_meta)
    assert worker._connector_worker_meta.dump_succeeded_blocks == {b"ok_dump"}


# ---------------------------------------------------------------------------
# 3. UCMLayerWiseConnector (ucm_connector.py)
# ---------------------------------------------------------------------------


def _make_layerwise_connector(store: FakeStore):
    types_ns = _load_consistency_types()

    class Base:
        def bind_connector_metadata(self, connector_metadata):
            self._connector_metadata = connector_metadata

    direct_cls = _load_class(
        UCM_PATH,
        "UCMDirectConnector",
        {
            "bind_connector_metadata",
            "_poll_pending_dump_tasks",
            "_wait_pending_dump_task",
            "_release_dump_event_handle",
            "_non_negative_ms",
            "get_finished",
            "_record_load_error",
        },
        {
            "Base": Base,
            "time": time,
            "math": math,
            "logger": Mock(),
            "ucmmetrics": Mock(),
            "PendingDumpTask": _pending_dump_task,
            "UCMConnectorMetadata": NS,
        },
    )
    lw_cls = _load_class(
        UCM_PATH,
        "UCMLayerWiseConnector",
        {
            "bind_connector_metadata",
            "start_load_kv",
            "_submit_request_load_tasks_for_layer",
            "wait_for_layer_load",
            "save_kv_layer",
            "_submit_layerwise_dump_task",
            "wait_for_save",
        },
        {
            "Base": direct_cls,
            "np": np,
            "time": time,
            "logger": Mock(),
            "ucmmetrics": Mock(),
            "PendingDumpTask": _pending_dump_task,
        },
    )

    obj = lw_cls()
    obj.store = store
    obj._rank_consistency = types_ns["RankConsistencyManager"](
        is_scheduler=False, use_consistency_manager=True
    )
    obj._invalid_block_ids = set()
    obj._failure_req_ids = set()
    obj._async_dump_req_ids = set()
    obj._pending_dump_tasks = []
    obj._connector_worker_meta = _worker_meta()
    obj._dumped_layer_ids = set()
    obj.load_tasks = defaultdict(dict)
    obj.request_data = []
    obj.need_load = False
    obj._layerwise_load_start_by_layer = {}
    obj._layerwise_layer_load_duration_sum_ms = 0.0
    obj._layerwise_load_bytes = 0
    obj._layerwise_save_bytes = 0
    obj.dump_total_ptrs = None
    obj.layer_name_to_id = {"l0": 0, "l1": 1}
    obj.layer_ids = [0, 1]
    obj.first_layer_id = 0
    obj._is_pp = False
    obj.tp_rank = 0
    obj.tp_size = 1
    obj.cp_world_size = 1
    obj.is_mla = False
    obj.enable_event_sync = False
    obj.device = None
    obj.kv_cache_layout = NS(
        shard_size=8,
        extract_block_addrs=lambda ids, layer_first=False: np.array(
            [[[b] for b in ids] for _ in range(2)], dtype=np.uint64
        ),
    )
    obj._get_rank_dump_blocks = lambda req: req.dump_block_ids
    obj._get_event_handle = lambda: 0
    obj._poll_pending_load_tasks = lambda: set()
    obj._record_layerwise_load_duration = lambda _lid, _end: True
    return obj


@pytest.mark.parametrize("failure_stage", ["submit", "wait"])
def test_layerwise_layer0_load_failure_skips_all_layer_dumps(failure_stage):
    store = FakeStore(
        fail_load_submit={(b"bad_load", 0)} if failure_stage == "submit" else set(),
        fail_load_wait={(b"bad_load", 0)} if failure_stage == "wait" else set(),
    )
    worker = _make_layerwise_connector(store)
    metadata = NS(
        request_meta={
            "failed": NS(
                load_block_ids=([b"bad_load"], [10]),
                dump_block_ids=([b"bad_dump"], [11]),
            ),
            "healthy": NS(
                load_block_ids=([b"ok_load"], [20]),
                dump_block_ids=([b"ok_dump"], [21]),
            ),
        }
    )
    worker.bind_connector_metadata(metadata)
    worker._get_connector_metadata = lambda: metadata
    worker.start_load_kv(NS())
    worker.wait_for_layer_load("l0")
    worker.save_kv_layer("l0", None, None)
    worker.wait_for_layer_load("l1")
    worker.save_kv_layer("l1", None, None)
    worker.wait_for_save()

    assert store.dumped == [
        ([b"ok_dump"], [0], 1),
        ([b"ok_dump"], [1], 1),
    ]
    assert worker.get_finished({"failed", "healthy"}) == ({"failed", "healthy"}, None)


def test_layerwise_mid_forward_load_failure_rebuilds_ptrs_and_aborts_consistency():
    # Layer 0 loads succeed for both requests; layer 1 wait fails for "failed".
    store = FakeStore(fail_load_wait={(b"bad_load", 1)})
    worker = _make_layerwise_connector(store)
    metadata = NS(
        request_meta={
            "failed": NS(
                load_block_ids=([b"bad_load"], [10]),
                dump_block_ids=([b"bad_dump"], [11]),
            ),
            "healthy": NS(
                load_block_ids=([b"ok_load"], [20]),
                dump_block_ids=([b"ok_dump"], [21]),
            ),
        }
    )
    worker.bind_connector_metadata(metadata)
    worker._get_connector_metadata = lambda: metadata

    # Layer 0: both load and dump.
    worker.start_load_kv(NS())
    worker.wait_for_layer_load("l0")
    worker.save_kv_layer("l0", None, None)
    assert worker.dump_total_ptrs is not None

    # Layer 1: "failed" fails load -> ptr cache invalidated, layer-1 dump skips it.
    worker.wait_for_layer_load("l1")
    assert worker._failure_req_ids == {"failed"}
    assert worker.dump_total_ptrs is None
    worker.save_kv_layer("l1", None, None)
    worker.wait_for_save()

    assert store.dumped == [
        ([b"bad_dump", b"ok_dump"], [0, 0], 2),
        ([b"ok_dump"], [1], 1),
    ]

    finished_sending, _ = worker.get_finished({"failed", "healthy"})
    assert finished_sending == {"failed", "healthy"}

    # Layer-0 blocks for "failed" must NOT be reported as dump_succeeded_blocks.
    worker._rank_consistency.update_worker_meta(worker._connector_worker_meta)
    assert worker._connector_worker_meta.dump_succeeded_blocks == {b"ok_dump"}


# ---------------------------------------------------------------------------
# 4. HLA Direct & Layerwise (hla_connector.py)
# ---------------------------------------------------------------------------


def _make_hla_layerwise_connector(store: FakeStore):
    types_ns = _load_consistency_types()

    class HybridLinearAttentionLayout:
        pass

    hla_base = _load_class(
        HLA_PATH,
        "UCMHybridLinearAttentionConnector",
        {"_mark_load_failed", "_ensure_dump_plan"},
        {
            "UCMConnectorMetadata": NS,
            "HybridLinearAttentionLayout": HybridLinearAttentionLayout,
        },
    )
    hla_lw = _load_class(
        HLA_PATH,
        "UCMHybridLinearAttentionLayerWiseConnector",
        {
            "_submit_layer_dump",
            "_submit_unowned_slot_dumps",
            "_submit_commit_dump",
            "_wait_dump_tasks",
            "_record_load_bytes",
            "wait_for_save",
        },
        {
            "Base": hla_base,
            "np": np,
            "logger": Mock(),
            "ucmmetrics": Mock(),
            "PendingDumpTask": _pending_dump_task,
            "HybridLinearAttentionLayout": HybridLinearAttentionLayout,
        },
    )

    obj = hla_lw()
    obj.store = store
    obj._rank_consistency = types_ns["RankConsistencyManager"](
        is_scheduler=False, use_consistency_manager=True
    )
    obj._invalid_block_ids = set()
    obj._failure_req_ids = set()
    obj._connector_worker_meta = _worker_meta()
    obj._dump_plan = None
    obj._dump_tasks = []
    obj._dumped_layers = set()
    obj._dumped_group_slots = set()
    obj._submitted_group_slots = set()
    obj._waited_group_slots = set()
    obj.layer_order = ["l0", "l1"]
    obj.layer_to_group = {"l0": 0, "l1": 0}
    obj.layer_to_slot = {"l0": 0, "l1": 1}
    obj._max_slot = 1
    obj._deferred_dump_layers = {"l1"}
    obj._group_commit_layer = {0: "l1"}
    obj.need_load = False
    obj.is_save = False
    obj.enable_event_sync = False
    obj._load_bytes_total = 0
    obj._load_bytes_recorded = False
    obj._save_bytes_total = 0
    obj._get_event_handle = lambda: 0

    layout = HybridLinearAttentionLayout()
    layout.width = 1
    layout.group_pairs = {0: {0, 1}}
    layout.layer_column_bytes = {"l0": 8, "l1": 8}
    layout.extract_layer_addrs = lambda _name, ids: np.array(
        [[b] for b in ids], dtype=np.uint64
    )
    obj.kv_cache_layout = layout

    obj._scope_blocks = lambda ucm, vllm, groups, _n, is_dump: (
        list(ucm),
        list(ucm),
        list(vllm),
        list(groups),
    )
    return obj


def test_hla_direct_ensure_dump_plan_skips_failed_request():
    worker = _make_hla_layerwise_connector(FakeStore())
    metadata = NS(
        request_meta={
            "failed": NS(
                load_block_ids=([b"fl"], [10]),
                dump_block_ids=([b"fd"], [11]),
                dump_group_ids=[0],
                dump_full_attn_count=1,
            ),
            "healthy": NS(
                load_block_ids=([b"hl"], [20]),
                dump_block_ids=([b"hd"], [21]),
                dump_group_ids=[0],
                dump_full_attn_count=1,
            ),
        }
    )
    worker._connector_metadata = metadata
    worker._get_connector_metadata = lambda: metadata
    worker._mark_load_failed(metadata, "failed")

    scoped_ucm, scoped_vllm, _, dump_reqs, by_req = worker._ensure_dump_plan()
    assert scoped_ucm == [b"hd"]
    assert scoped_vllm == [21]
    assert dump_reqs == {"healthy"}
    assert by_req == {"healthy": {b"hd"}}


def test_hla_layerwise_mid_forward_failure_skips_commit_and_aborts_consistency():
    store = FakeStore()
    worker = _make_hla_layerwise_connector(store)
    metadata = NS(
        request_meta={
            "failed": NS(
                load_block_ids=([b"fl"], [10]),
                dump_block_ids=([b"fd"], [11]),
                dump_group_ids=[0],
                dump_full_attn_count=1,
            ),
            "healthy": NS(
                load_block_ids=([b"hl"], [20]),
                dump_block_ids=([b"hd"], [21]),
                dump_group_ids=[0],
                dump_full_attn_count=1,
            ),
        }
    )
    worker._connector_metadata = metadata
    worker._get_connector_metadata = lambda: metadata

    # Layer 0 dumps both requests before layer 1 fails load for "failed".
    worker._submit_layer_dump("l0")
    worker._mark_load_failed(metadata, "failed")
    assert worker._dump_plan is None

    # wait_for_save commits only "healthy" and finishes consistency tracking for both.
    worker.wait_for_save()
    assert store.dumped == [
        ([b"fd", b"hd"], [0, 0], 2),
        ([b"hd"], [1], 1),
    ]
    assert not worker._rank_consistency._dump_blocks_by_request
    worker._rank_consistency.update_worker_meta(worker._connector_worker_meta)
    assert worker._connector_worker_meta.dump_succeeded_blocks == {b"hd"}


def test_hla_layerwise_all_requests_fail_mid_forward_still_finishes_consistency():
    store = FakeStore()
    worker = _make_hla_layerwise_connector(store)
    metadata = NS(
        request_meta={
            "failed": NS(
                load_block_ids=([b"fl"], [10]),
                dump_block_ids=([b"fd"], [11]),
                dump_group_ids=[0],
                dump_full_attn_count=1,
            )
        }
    )
    worker._connector_metadata = metadata
    worker._get_connector_metadata = lambda: metadata

    worker._submit_layer_dump("l0")
    worker._mark_load_failed(metadata, "failed")
    worker.wait_for_save()

    # Commit shard was never written for the failed request, and consistency state drained.
    assert store.dumped == [([b"fd"], [0], 1)]
    assert not worker._rank_consistency._dump_blocks_by_request
    worker._rank_consistency.update_worker_meta(worker._connector_worker_meta)
    assert worker._connector_worker_meta.dump_succeeded_blocks == set()
