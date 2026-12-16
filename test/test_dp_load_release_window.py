from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from test_ucm_connector_metrics import _async_fawa_worker, _reset_fakes

from ucm.integration.vllm.ucm_connector import (
    DP_LOAD_RELEASE_WINDOW_CONFIG_KEY,
    DP_LOAD_RELEASE_WINDOW_ENV,
    KVConnectorRole,
    UCMDirectConnector,
    UCMWorkerMetadata,
    _DPLoadReleaseGate,
    _resolve_dp_load_release_window_ms,
)


def _vllm_config(
    *,
    dp_size: int = 8,
    dp_rank: int = 0,
    tp_size: int = 1,
    is_kv_producer: bool = True,
    is_kv_consumer: bool = True,
    kv_role: str = "kv_both",
):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=dp_size,
            data_parallel_rank=dp_rank,
            tensor_parallel_size=tp_size,
        ),
        kv_transfer_config=SimpleNamespace(
            is_kv_producer=is_kv_producer,
            is_kv_consumer=is_kv_consumer,
            kv_role=kv_role,
        ),
    )


def test_gate_disabled_passes_through():
    now = [10.0]
    gate = _DPLoadReleaseGate(0, clock=lambda: now[0])
    assert not gate.enabled
    assert gate.release({"r1"}) == {"r1"}
    assert gate.buffered_req_ids == frozenset()


def test_gate_buffers_within_tick_and_releases_on_tick_advance():
    now = [10.05]
    gate = _DPLoadReleaseGate(200, clock=lambda: now[0])
    assert gate.enabled

    # First step establishes tick 50.
    assert gate.release(set()) == set()

    # Completions within tick 50 ([10.0, 10.2)) are buffered.
    now[0] = 10.08
    assert gate.release({"r1"}) == set()
    now[0] = 10.18
    assert gate.release({"r2"}) == set()
    assert gate.buffered_req_ids == frozenset({"r1", "r2"})

    # Crossing into tick 51 flushes buffered and newly finished together.
    now[0] = 10.21
    assert gate.release({"r3"}) == {"r1", "r2", "r3"}
    assert gate.buffered_req_ids == frozenset()

    # Multi-tick jump (e.g. after a 400ms prefill step) flushes immediately.
    now[0] = 10.65
    assert gate.release({"r4"}) == {"r4"}
    assert gate.buffered_req_ids == frozenset()


def test_gate_immediate_bypasses_buffering_for_new_and_buffered():
    now = [10.05]
    gate = _DPLoadReleaseGate(200, clock=lambda: now[0])
    assert gate.release(set()) == set()

    now[0] = 10.08
    assert gate.release({"r1", "r2"}) == set()
    assert gate.buffered_req_ids == frozenset({"r1", "r2"})

    # Urgent newly-finished request releases immediately without releasing r1/r2.
    now[0] = 10.11
    assert gate.release({"r_fail"}, immediate={"r_fail"}) == {"r_fail"}
    assert gate.buffered_req_ids == frozenset({"r1", "r2"})

    # Urgent already-buffered request releases immediately without releasing r1.
    now[0] = 10.14
    assert gate.release(set(), immediate={"r2"}) == {"r2"}
    assert gate.buffered_req_ids == frozenset({"r1"})

    # Remaining buffered request releases at next tick.
    now[0] = 10.21
    assert gate.release(set()) == {"r1"}
    assert gate.buffered_req_ids == frozenset()


def test_gate_aligns_scattered_dp_ranks_onto_same_step():
    now = [10.02]
    gates = [_DPLoadReleaseGate(200, clock=lambda: now[0]) for _ in range(4)]
    for gate in gates:
        assert gate.release(set()) == set()

    # Four DP ranks finish async KV loads at different times within [10.0, 10.2).
    finish_schedule = [
        (10.04, 0, "r0"),
        (10.09, 1, "r1"),
        (10.13, 2, "r2"),
        (10.19, 3, "r3"),
    ]
    for ts, rank, req_id in finish_schedule:
        now[0] = ts
        for idx, gate in enumerate(gates):
            released = gate.release({req_id} if idx == rank else set())
            assert released == set()

    # On the first step after 10.20, all four ranks release simultaneously.
    now[0] = 10.21
    released_per_rank = [gate.release(set()) for gate in gates]
    assert released_per_rank == [{"r0"}, {"r1"}, {"r2"}, {"r3"}]


def test_gate_clear_resets_state():
    now = [10.05]
    gate = _DPLoadReleaseGate(200, clock=lambda: now[0])
    gate.release({"r1"})
    assert gate.buffered_req_ids == frozenset({"r1"})
    gate.clear()
    assert gate.buffered_req_ids == frozenset()


def test_resolve_window_config_env_and_guards(monkeypatch):
    monkeypatch.delenv(DP_LOAD_RELEASE_WINDOW_ENV, raising=False)
    cfg = _vllm_config()

    # Default off.
    assert _resolve_dp_load_release_window_ms({}, cfg, KVConnectorRole.WORKER) == 0.0

    # Launch config (YAML) enables on DP>1, TP=1, mixed worker.
    assert (
        _resolve_dp_load_release_window_ms(
            {DP_LOAD_RELEASE_WINDOW_CONFIG_KEY: 200}, cfg, KVConnectorRole.WORKER
        )
        == 200.0
    )

    # Env var overrides launch config (both to a new window and to 0 to disable).
    monkeypatch.setenv(DP_LOAD_RELEASE_WINDOW_ENV, "350")
    assert (
        _resolve_dp_load_release_window_ms(
            {DP_LOAD_RELEASE_WINDOW_CONFIG_KEY: 200}, cfg, KVConnectorRole.WORKER
        )
        == 350.0
    )
    monkeypatch.setenv(DP_LOAD_RELEASE_WINDOW_ENV, "0")
    assert (
        _resolve_dp_load_release_window_ms(
            {DP_LOAD_RELEASE_WINDOW_CONFIG_KEY: 200}, cfg, KVConnectorRole.WORKER
        )
        == 0.0
    )

    # Scope guards: scheduler, dp=1, tp>1, non-mixed roles all disable the gate.
    monkeypatch.setenv(DP_LOAD_RELEASE_WINDOW_ENV, "200")
    assert _resolve_dp_load_release_window_ms({}, cfg, KVConnectorRole.SCHEDULER) == 0.0
    assert (
        _resolve_dp_load_release_window_ms(
            {}, _vllm_config(dp_size=1), KVConnectorRole.WORKER
        )
        == 0.0
    )
    assert (
        _resolve_dp_load_release_window_ms(
            {}, _vllm_config(tp_size=2), KVConnectorRole.WORKER
        )
        == 0.0
    )
    assert (
        _resolve_dp_load_release_window_ms(
            {},
            _vllm_config(
                is_kv_producer=True, is_kv_consumer=False, kv_role="kv_producer"
            ),
            KVConnectorRole.WORKER,
        )
        == 0.0
    )
    assert (
        _resolve_dp_load_release_window_ms(
            {},
            _vllm_config(
                is_kv_producer=False, is_kv_consumer=True, kv_role="kv_consumer"
            ),
            KVConnectorRole.WORKER,
        )
        == 0.0
    )


@pytest.mark.parametrize("bad_value", ["-10", "abc", "nan", "inf"])
def test_resolve_window_rejects_invalid_env(monkeypatch, bad_value):
    monkeypatch.setenv(DP_LOAD_RELEASE_WINDOW_ENV, bad_value)
    with pytest.raises(ValueError):
        _resolve_dp_load_release_window_ms({}, _vllm_config(), KVConnectorRole.WORKER)


def test_resolve_window_rejects_bool_in_config(monkeypatch):
    monkeypatch.delenv(DP_LOAD_RELEASE_WINDOW_ENV, raising=False)
    with pytest.raises(ValueError):
        _resolve_dp_load_release_window_ms(
            {DP_LOAD_RELEASE_WINDOW_CONFIG_KEY: True},
            _vllm_config(),
            KVConnectorRole.WORKER,
        )


def test_fawa_connector_get_finished_gates_normal_and_flushes_urgent():
    _reset_fakes()
    now = [10.05]
    worker = _async_fawa_worker()
    worker._dp_load_release_gate = _DPLoadReleaseGate(200, clock=lambda: now[0])
    worker.start_load_kv(None)

    # First poll establishes tick 50 while load is still in flight.
    sending, recving = worker.get_finished(set())
    assert sending is None and recving is None

    # Load finishes mid-tick: held in gate and kept out of finished_sending.
    worker.fa_store.check.return_value = True
    worker.wa_store.check.return_value = True
    now[0] = 10.10
    worker._async_dump_req_ids.add("req")
    sending, recving = worker.get_finished(set())
    assert sending is None and recving is None
    assert worker._dp_load_release_gate.buffered_req_ids == frozenset({"req"})

    # Tick advances: released cleanly.
    now[0] = 10.22
    sending, recving = worker.get_finished(set())
    assert sending is None and recving == {"req"}
    assert worker._dp_load_release_gate.buffered_req_ids == frozenset()


def test_fawa_connector_failed_load_bypasses_release_gate():
    _reset_fakes()
    now = [10.05]
    worker = _async_fawa_worker()
    worker._dp_load_release_gate = _DPLoadReleaseGate(200, clock=lambda: now[0])
    worker.start_load_kv(None)

    assert worker.get_finished(set()) == (None, None)

    worker.fa_store.check.return_value = True
    worker.fa_store.wait.side_effect = RuntimeError("FA wait failed")
    worker.wa_store.check.return_value = True

    # Still within tick 50, but failed load must be reported immediately.
    now[0] = 10.10
    results = worker.get_transfer_results(set())
    assert results.finished_recving == {"req"}
    assert results.failed_recving == {"req"}
    assert worker._dp_load_release_gate.buffered_req_ids == frozenset()


def test_fawa_connector_cancelled_buffered_load_bypasses_release_gate():
    _reset_fakes()
    now = [10.05]
    worker = _async_fawa_worker()
    worker._dp_load_release_gate = _DPLoadReleaseGate(200, clock=lambda: now[0])
    worker.start_load_kv(None)
    assert worker.get_finished(set()) == (None, None)

    worker.fa_store.check.return_value = True
    worker.wa_store.check.return_value = True
    now[0] = 10.09
    assert worker.get_finished(set()) == (None, None)
    assert worker._dp_load_release_gate.buffered_req_ids == frozenset({"req"})

    # Scheduler cancels the request mid-tick: released immediately.
    now[0] = 10.12
    sending, recving = worker.get_finished({"req"})
    assert sending is None and recving == {"req"}
    assert worker._dp_load_release_gate.buffered_req_ids == frozenset()


def test_fawa_connector_shutdown_clears_release_gate():
    _reset_fakes()
    now = [10.05]
    worker = _async_fawa_worker()
    worker._dp_load_release_gate = _DPLoadReleaseGate(200, clock=lambda: now[0])
    worker._release_bound_async_load_event = Mock()
    worker.start_load_kv(None)
    assert worker.get_finished(set()) == (None, None)

    worker.fa_store.check.return_value = True
    worker.wa_store.check.return_value = True
    now[0] = 10.09
    assert worker.get_finished(set()) == (None, None)
    assert worker._dp_load_release_gate.buffered_req_ids == frozenset({"req"})

    worker.shutdown()
    assert worker._dp_load_release_gate.buffered_req_ids == frozenset()


def test_direct_connector_get_finished_gates_normal_and_flushes_failed():
    _reset_fakes()
    now = [10.05]
    connector = object.__new__(UCMDirectConnector)
    connector._dp_load_release_gate = _DPLoadReleaseGate(200, clock=lambda: now[0])
    connector._async_dump_req_ids = set()
    connector._pending_dump_tasks = []
    connector._rank_consistency = SimpleNamespace(finish_dump=Mock())
    connector._connector_worker_meta = UCMWorkerMetadata()
    polled = [set()]
    connector._poll_pending_load_tasks = lambda: set(polled[0])

    # Establish tick 50.
    assert connector.get_finished(set()) == (None, None)

    # Normal load held mid-tick; failed load bypasses immediately.
    now[0] = 10.10
    connector._connector_worker_meta.mark_failed("r_fail")
    polled[0] = {"r_ok", "r_fail"}
    assert connector.get_finished(set()) == (None, {"r_fail"})
    assert connector._dp_load_release_gate.buffered_req_ids == frozenset({"r_ok"})

    # Next tick releases r_ok.
    now[0] = 10.22
    polled[0] = set()
    assert connector.get_finished(set()) == (None, {"r_ok"})
