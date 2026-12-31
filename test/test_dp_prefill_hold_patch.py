import importlib.util
import logging
import pathlib
import sys
import types
from collections import deque

import pytest


def _load_patch_module():
    try:
        from ucm.integration.vllm.patch.v0300 import dp_prefill_hold_patch

        return dp_prefill_hold_patch
    except ModuleNotFoundError:
        path = (
            pathlib.Path(__file__).resolve().parents[1]
            / "ucm/integration/vllm/patch/v0300/dp_prefill_hold_patch.py"
        )
        fake_utils = types.ModuleType("ucm.integration.vllm.patch.utils")
        fake_utils.when_imported = lambda _name: (lambda fn: fn)
        fake_logger = types.ModuleType("ucm.logger")
        fake_logger.init_logger = lambda name: logging.getLogger(name)
        saved = {
            k: sys.modules.get(k)
            for k in ("ucm.integration.vllm.patch.utils", "ucm.logger")
        }
        sys.modules["ucm.integration.vllm.patch.utils"] = fake_utils
        sys.modules["ucm.logger"] = fake_logger
        try:
            spec = importlib.util.spec_from_file_location(
                "dp_prefill_hold_patch_under_test", path
            )
            module = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(module)
            return module
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v


mod = _load_patch_module()


def _row(
    *,
    done: float = 1.0,
    period: float = 0.025,
    done_tokens: float = 0.0,
    work: float = 0.0,
    x: float = 0.0,
    decodes: float = 4.0,
    queued: float = 0.0,
) -> tuple[float, ...]:
    return (done, period, done_tokens, work, x, decodes, queued)


def test_resolve_config_defaults_and_validation(monkeypatch):
    monkeypatch.delenv("UCM_DP_PREFILL_HOLD_ENABLE", raising=False)
    monkeypatch.delenv("UCM_DP_PREFILL_HOLD_TTFT_WEIGHT", raising=False)
    monkeypatch.delenv("UCM_DP_PREFILL_HOLD_MAX_WAIT", raising=False)
    assert mod.resolve_prefill_hold_config() == (False, 1.0, 1.0)

    monkeypatch.setenv("UCM_DP_PREFILL_HOLD_ENABLE", "1")
    monkeypatch.setenv("UCM_DP_PREFILL_HOLD_TTFT_WEIGHT", "2.0")
    monkeypatch.setenv("UCM_DP_PREFILL_HOLD_MAX_WAIT", "0.8")
    assert mod.resolve_prefill_hold_config() == (True, 2.0, 0.8)

    monkeypatch.setenv("UCM_DP_PREFILL_HOLD_TTFT_WEIGHT", "0")
    with pytest.raises(ValueError, match="UCM_DP_PREFILL_HOLD_TTFT_WEIGHT"):
        mod.resolve_prefill_hold_config()

    monkeypatch.setenv("UCM_DP_PREFILL_HOLD_TTFT_WEIGHT", "1.0")
    monkeypatch.setenv("UCM_DP_PREFILL_HOLD_MAX_WAIT", "-1")
    with pytest.raises(ValueError, match="UCM_DP_PREFILL_HOLD_MAX_WAIT"):
        mod.resolve_prefill_hold_config()


def test_cost3d_learns_mixed_step_model():
    cost = mod._Cost3D()
    for m, s in [(4.0, 4.0), (4.0, 8.0), (2.5, 5.0), (4.0, 12.0), (3.0, 3.0)] * 20:
        y = 70.0 + 71.0 * m + 7.7 * s
        cost.update(m, s, y)
    assert abs(cost.f - 70.0) < 2.0
    assert abs(cost.a - 71.0) < 2.0
    assert abs(cost.b - 7.7) < 1.0


def test_policy_cold_hold_release_and_no_local_decode():
    policy = mod.PrefillHoldPolicy(
        max_wait=0.5,
        ttft_weight=1.0,
        token_budget=4096,
        input_budget=4096,
        decode_tokens_per_req=6,
        draft_slots_per_req=5,
    )
    assert policy.update([_row()] * 8) == "cold"
    for _ in range(3):
        assert policy.update([_row(period=0.025)] * 8) == "cold"
    mixed = [_row(period=0.405, done_tokens=4096.0)] + [_row(period=0.405)] * 7
    policy.update(mixed)

    one_prefill = [_row(period=0.025, work=1.0, x=4000.0, queued=1.0)] + [
        _row(period=0.025)
    ] * 7
    assert policy.update(one_prefill) == "wait"
    assert policy.hold is True

    no_local_dec = [_row(period=0.025, work=1.0, x=4000.0, decodes=0.0, queued=1.0)] + [
        _row(period=0.025)
    ] * 7
    assert policy.update(no_local_dec) == "no_local_decode"
    assert policy.hold is False

    policy.reset()
    assert policy.update(one_prefill) == "wait"
    reason = "wait"
    for _ in range(40):
        reason = policy.update(
            [_row(period=0.025, work=1.0, x=4000.0, queued=1.0)]
            + [_row(period=0.025)] * 7
        )
        if reason != "wait":
            break
    assert reason in ("deadline", "cost")
    assert policy.hold is False


def test_policy_determinism_and_invalid_rows():
    p1 = mod.PrefillHoldPolicy(
        max_wait=1.0, ttft_weight=1.0, token_budget=4096, input_budget=4096
    )
    p2 = mod.PrefillHoldPolicy(
        max_wait=1.0, ttft_weight=1.0, token_budget=4096, input_budget=4096
    )
    rows = [_row(period=0.025, work=1.0, x=3000.0, queued=1.0)] * 2 + [_row()] * 6
    for _ in range(5):
        assert p1.update(rows) == p2.update(rows)
    assert p1.update([_row()[:3]] * 8) == "invalid"
    assert p1.hold is False


def test_scheduler_adapter_filters_loading_and_tracks_tokens(monkeypatch):
    class _Status:
        RUNNING = "RUNNING"
        WAITING = "WAITING"
        WAITING_FOR_REMOTE_KVS = "WAITING_FOR_REMOTE_KVS"

    class _Policy:
        FCFS = "FCFS"
        PRIORITY = "PRIORITY"

    fake_req_mod = types.SimpleNamespace(RequestStatus=_Status)
    fake_q_mod = types.SimpleNamespace(SchedulingPolicy=_Policy)
    monkeypatch.setitem(sys.modules, "vllm.v1.request", fake_req_mod)
    monkeypatch.setitem(sys.modules, "vllm.v1.core.sched.request_queue", fake_q_mod)

    class _FakeReq:
        def __init__(
            self, rid, status, num_tokens, num_computed, arrival, is_chunk=False
        ):
            self.request_id = rid
            self.status = status
            self.num_tokens = num_tokens
            self.num_computed_tokens = num_computed
            self.arrival_time = arrival
            self.is_prefill_chunk = is_chunk

    decode_req = _FakeReq("d1", _Status.RUNNING, 100, 99, 1.0, False)
    loading_req = _FakeReq(
        "l1", _Status.WAITING_FOR_REMOTE_KVS, 65566, 59008, 2.0, False
    )
    ready_remote = _FakeReq(
        "r1", _Status.WAITING_FOR_REMOTE_KVS, 65566, 59008, 3.0, False
    )
    full_hit = _FakeReq("f1", _Status.WAITING, 1000, 999, 4.0, False)

    sched = types.SimpleNamespace(
        vllm_config=types.SimpleNamespace(
            speculative_config=types.SimpleNamespace(max_num_new_slots_for_drafting=5)
        ),
        scheduler_config=types.SimpleNamespace(
            max_num_batched_tokens=4096,
            long_prefill_token_threshold=0,
        ),
        parallel_config=types.SimpleNamespace(data_parallel_rank=0),
        max_num_scheduled_tokens=4096,
        max_num_running_reqs=64,
        num_waiting_for_streaming_input=0,
        num_spec_tokens=5,
        policy=_Policy.FCFS,
        running=[decode_req],
        _inflight_prefills={loading_req, ready_remote},
        skipped_waiting=deque([loading_req, ready_remote]),
        waiting=deque([full_hit]),
        finished_recving_kv_req_ids={"r1"},
        _is_blocked_waiting_status=lambda s: s == _Status.WAITING_FOR_REMOTE_KVS,
    )

    hold = mod.PrefillHold(sched, ttft_weight=1.0, max_wait_s=1.0)
    row = hold.local_row()
    assert row.decodes == 1.0
    assert row.work == 1.0
    assert row.queued == 1.0
    assert row.x == 4096 - (6 + 5) - 5

    out = types.SimpleNamespace(
        total_num_scheduled_tokens=4081,
        num_scheduled_tokens={"r1": 4080, "d1": 1},
        scheduled_new_reqs=[types.SimpleNamespace(req_id="r1")],
        scheduled_cached_reqs=types.SimpleNamespace(req_ids=["d1"]),
    )
    hold.on_scheduled(out, {"r1": ready_remote, "d1": decode_req})
    hold.on_step_finished(out)
    row2 = hold.local_row()
    assert row2.done == 1.0
    assert row2.done_tokens == 4080.0


def test_patch_scheduler_overrides_capacity_bound_when_holding(monkeypatch):
    monkeypatch.setenv("UCM_DP_PREFILL_HOLD_ENABLE", "1")
    seen = []

    class FakeScheduler:
        def __init__(self):
            self.prefill_capacity_bound = True
            self.requests = {}

        def schedule(self, throttle_prefills=False):
            seen.append((throttle_prefills, self.prefill_capacity_bound))
            return "out"

        def _update_after_schedule(self, scheduler_output):
            return None

        def update_from_output(self, scheduler_output, model_runner_output):
            return {}

    fake_mod = types.SimpleNamespace(Scheduler=FakeScheduler)
    mod.patch_scheduler_for_prefill_hold(fake_mod)

    s = FakeScheduler()
    s._ucm_prefill_hold = types.SimpleNamespace(
        hold=True, on_scheduled=lambda *a: None, on_step_finished=lambda *a: None
    )
    s.schedule(throttle_prefills=False)
    assert seen[-1] == (True, False)
    assert s.prefill_capacity_bound is True

    s._ucm_prefill_hold.hold = False
    s.schedule(throttle_prefills=True)
    assert seen[-1] == (False, True)


def test_sync_dp_state_with_row_and_dp_engine_guards(monkeypatch):
    class _FakeTensor:
        def __init__(self, data):
            self.data = list(data)

        def __getitem__(self, idx):
            if isinstance(idx, slice):
                return _FakeTensor(self.data[idx])
            return _FakeScalar(self.data[idx])

        def view(self, rows, cols):
            return _FakeMatrix(
                [self.data[r * cols : (r + 1) * cols] for r in range(rows)]
            )

    class _FakeScalar:
        def __init__(self, val):
            self._val = val

        def item(self):
            return self._val

    class _FakeMatrix:
        def __init__(self, mat):
            self._mat = mat

        def tolist(self):
            return self._mat

    peer_row = [1.0, 0.03, 0.0, 1.0, 2000.0, 3.0, 1.0]

    def fake_all_reduce(tensor, op, group):
        tensor.data[0] += 1.0
        tensor.data[1] += 1.0
        start = 2 + 1 * mod.ROW_SIZE
        tensor.data[start : start + mod.ROW_SIZE] = peer_row

    fake_torch = types.SimpleNamespace(
        float64="float64",
        tensor=lambda buf, dtype, device: _FakeTensor(buf),
        distributed=types.SimpleNamespace(
            ReduceOp=types.SimpleNamespace(SUM="SUM"),
            all_reduce=fake_all_reduce,
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class _FakeGroup:
        def size(self):
            return 2

        def rank(self):
            return 0

    local_row = [1.0, 0.025, 0.0, 0.0, 0.0, 4.0, 0.0]
    has_unfin, pause_cons, rows = mod._sync_dp_state_with_row(
        _FakeGroup(),
        has_unfinished=False,
        pending_pause=True,
        scheduler_state=local_row,
    )
    assert has_unfin is True
    assert pause_cons is True
    assert rows == [local_row, peer_row]

    # Guard checks in patched DPEngineCoreProc
    monkeypatch.setenv("UCM_DP_PREFILL_HOLD_ENABLE", "1")
    fallback_calls = []

    class FakeDPEngineCoreProc:
        def _should_throttle_prefills(self):
            fallback_calls.append("throttle")
            return True

        def _has_global_unfinished_reqs(self, local_unfinished):
            fallback_calls.append(("sync", local_unfinished))
            return True

    mod.patch_dp_engine_core_for_prefill_hold(
        types.SimpleNamespace(DPEngineCoreProc=FakeDPEngineCoreProc)
    )
    eng = FakeDPEngineCoreProc()
    eng.vllm_config = types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(data_parallel_size=2),
        scheduler_config=types.SimpleNamespace(prefill_schedule_interval=4),
    )
    assert eng._should_throttle_prefills() is True
    assert eng._has_global_unfinished_reqs(True) is True
    assert fallback_calls == ["throttle", ("sync", True)]
