#
# MIT License
#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
"""Backport vLLM cross-DP cost-based prefill hold to vLLM 0.30.0.

Ports `vllm/v1/core/sched/dp_prefill_hold.py` as an opt-in runtime patch
enabled via `UCM_DP_PREFILL_HOLD_ENABLE=1`.

Environment variables:
    UCM_DP_PREFILL_HOLD_ENABLE: "1"/"true"/"yes"/"on" to enable (default "0").
    UCM_DP_PREFILL_HOLD_TTFT_WEIGHT: Waiting TTFT vs decode stall weight
        (float > 0, default "1.0").
    UCM_DP_PREFILL_HOLD_MAX_WAIT: Max hold duration in seconds
        (float > 0, default "1.0").
"""

from __future__ import annotations

import heapq
import itertools
import math
import os
import sys
import time
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, NamedTuple

from ucm.integration.vllm.patch.utils import when_imported
from ucm.logger import init_logger

logger = init_logger(__name__)

_DEC_TAU_S = 10.0
_FIT_WINDOW = 200.0
_STALL_FACTOR = 3.0
_MAX_STALL_REJECTS = 5
_DEC_INIT_SAMPLES = 3
_MAX_QUEUE_SCAN = 256
_LOG_INTERVAL_S = 30.0


def _parse_bool_env(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _parse_positive_float_env(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    value = float(raw)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a finite float > 0, got {raw!r}")
    return value


def resolve_prefill_hold_config() -> tuple[bool, float, float]:
    """Return `(enabled, ttft_weight, max_wait_s)` from environment variables."""
    enabled = _parse_bool_env("UCM_DP_PREFILL_HOLD_ENABLE")
    ttft_weight = _parse_positive_float_env("UCM_DP_PREFILL_HOLD_TTFT_WEIGHT", 1.0)
    max_wait_s = _parse_positive_float_env("UCM_DP_PREFILL_HOLD_MAX_WAIT", 1.0)
    return enabled, ttft_weight, max_wait_s


class _RankRow(NamedTuple):
    """Per-rank state all-gathered each step with DP unfinished/pause sync."""

    done: float
    period: float
    done_tokens: float
    work: float
    x: float
    decodes: float
    queued: float


ROW_SIZE = len(_RankRow._fields)


def _solve_3x3(a: list[list[float]], b: list[float]) -> list[float] | None:
    """Solve a regularized 3x3 linear system with partial pivoting."""
    col_norms = [max(abs(a[i][k]) for i in range(3)) for k in range(3)]
    m = [
        [a[i][j] + (1e-6 * max(1.0, a[i][i]) if i == j else 0.0) for j in range(3)]
        + [b[i]]
        for i in range(3)
    ]
    for k in range(3):
        if col_norms[k] < 1e-12:
            return None
        p = max(range(k, 3), key=lambda i: abs(m[i][k]))
        piv = m[p][k]
        if abs(piv) < 1e-4 * col_norms[k]:
            return None
        if p != k:
            m[k], m[p] = m[p], m[k]
        for j in range(k, 4):
            m[k][j] /= piv
        for i in range(3):
            if i != k and m[i][k] != 0.0:
                factor = m[i][k]
                for j in range(k, 4):
                    m[i][j] -= factor * m[k][j]
    return [m[0][3], m[1][3], m[2][3]]


class _Cost3D:
    """Online non-negative WLS for `extra_ms(M, S) = F + a * M + b * S`."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.a_mat = [[0.0] * 3 for _ in range(3)]
        self.b_vec = [0.0, 0.0, 0.0]
        self.w = 0.0
        self.mean_y = 0.0
        self.f = 0.0
        self.a = 0.0
        self.b = 0.0
        self.sig: float | None = None
        self.s_minus_m_sq = 0.0
        self.has_3d = False

    def predict_ms(self, m_ktok: float, s_ktok: float) -> float:
        return self.f + self.a * m_ktok + self.b * s_ktok

    def update(self, m_ktok: float, s_ktok: float, y_ms: float) -> None:
        y_ms = max(0.0, y_ms)
        err = abs(y_ms - self.predict_ms(m_ktok, s_ktok))
        wt = (
            3.0 * self.sig / err
            if self.sig is not None and err > 3.0 * self.sig and err > 0.0
            else 1.0
        )
        self.sig = err if self.sig is None else 0.95 * self.sig + 0.05 * err

        keep = 1.0 - 1.0 / _FIT_WINDOW
        self.w = keep * self.w + wt
        self.s_minus_m_sq = keep * self.s_minus_m_sq + wt * (s_ktok - m_ktok) ** 2
        phi = (1.0, m_ktok, s_ktok)
        for i in range(3):
            self.b_vec[i] = keep * self.b_vec[i] + wt * phi[i] * y_ms
            for j in range(3):
                self.a_mat[i][j] = keep * self.a_mat[i][j] + wt * phi[i] * phi[j]
        self.mean_y = self.b_vec[0] / self.w

        sol = None
        if self.w >= 4.0 and self.s_minus_m_sq / self.w > 1e-3:
            sol = _solve_3x3(self.a_mat, self.b_vec)

        if sol is not None:
            f, a, b = sol
            if f < 0.0 or a < 0.0 or b < 0.0:
                f, a, b = self._nnls_active_set()
            self.f, self.a, self.b = f, a, b
            self.has_3d = True
            return

        m_bar = self.a_mat[0][1] / self.w
        s_bar = self.a_mat[0][2] / self.w
        if self.has_3d:
            # Preserve learned (F, a, b) ratios under collinear steady-state batches.
            pred_bar = self.predict_ms(m_bar, s_bar)
            if pred_bar > 1e-6 and self.mean_y > 0.0:
                scale = self.mean_y / pred_bar
                self.f *= scale
                self.a *= scale
                self.b *= scale
            return

        var_m = self.a_mat[1][1] / self.w - m_bar * m_bar
        if self.w < 2.0 or var_m <= 1e-4:
            self.f, self.a, self.b = max(0.0, self.mean_y), 0.0, 0.0
            return
        cov_my = self.b_vec[1] / self.w - m_bar * self.mean_y
        a = max(0.0, cov_my / var_m)
        f = self.mean_y - a * m_bar
        if f < 0.0:
            f = 0.0
            a = max(0.0, self.b_vec[1] / max(self.a_mat[1][1], 1e-12))
        self.f, self.a, self.b = f, a, 0.0

    def _nnls_active_set(self) -> tuple[float, float, float]:
        best_obj: float | None = None
        best_c: tuple[float, float, float] | None = None
        for mask in range(1, 7):
            idx = [i for i in range(3) if mask & (1 << i)]
            if len(idx) == 1:
                i0 = idx[0]
                diag = self.a_mat[i0][i0] + 1e-6 * max(1.0, self.a_mat[i0][i0])
                vals = [self.b_vec[i0] / diag]
            else:
                i0, i1 = idx
                a00 = self.a_mat[i0][i0] + 1e-6 * max(1.0, self.a_mat[i0][i0])
                a11 = self.a_mat[i1][i1] + 1e-6 * max(1.0, self.a_mat[i1][i1])
                a01 = self.a_mat[i0][i1]
                det = a00 * a11 - a01 * a01
                if abs(det) < 1e-8 * a00 * a11:
                    continue
                b0, b1 = self.b_vec[i0], self.b_vec[i1]
                vals = [(b0 * a11 - b1 * a01) / det, (a00 * b1 - a01 * b0) / det]
            if any(v < 0.0 for v in vals):
                continue
            cand = [0.0, 0.0, 0.0]
            for i, v in zip(idx, vals):
                cand[i] = v
            obj = sum(
                cand[i]
                * (
                    sum(self.a_mat[i][j] * cand[j] for j in range(3))
                    - 2.0 * self.b_vec[i]
                )
                for i in range(3)
            )
            if best_obj is None or obj < best_obj:
                best_obj = obj
                best_c = (cand[0], cand[1], cand[2])
        if best_c is not None:
            return best_c
        return max(0.0, self.mean_y), 0.0, 0.0


class PrefillHoldPolicy:
    """Deterministic cross-DP prefill hold policy driven by `_RankRow` updates."""

    def __init__(
        self,
        max_wait: float,
        ttft_weight: float,
        token_budget: int,
        input_budget: int,
        decode_tokens_per_req: int = 1,
        draft_slots_per_req: int = 0,
        log_stats: bool = False,
    ) -> None:
        self.max_wait = max_wait
        self.ttft_weight = ttft_weight
        self.token_budget = token_budget
        self.input_budget = input_budget
        self.decode_tokens_per_req = decode_tokens_per_req
        self.draft_slots_per_req = draft_slots_per_req
        self.log_stats = log_stats
        self.hold = False

        self._cost = _Cost3D()
        self._t_dec: float | None = None
        self._t_dec_init: list[float] = []
        self._t_dec_warm = False
        self._t_dec_at = 0.0
        self._t_dec_rejects = 0
        self._mix_rejects = 0
        self._num_ranks: int | None = None
        self._clock = 0.0
        self._held: float | None = None
        self._rent = 0.0
        self._prev_queued = 0.0
        self._skip_sample = True
        self._reasons: dict[str, int] = {}
        self._logged_at = 0.0

    def _clear_hold(self) -> None:
        self.hold = False
        self._held = None
        self._rent = 0.0
        self._prev_queued = 0.0

    def reset(self) -> None:
        self._clear_hold()
        self._skip_sample = True

    def prefill_budget(self, decodes: float) -> int:
        """Token budget left for prefill after `decodes` running decode requests."""
        d = int(decodes)
        tok_left = self.token_budget - d * self.decode_tokens_per_req
        inp_left = (
            self.input_budget
            - d * (self.decode_tokens_per_req + self.draft_slots_per_req)
            - self.draft_slots_per_req
        )
        return max(0, min(tok_left, inp_left))

    def update(self, rows: Sequence[Sequence[float]]) -> str:
        """Advance state from all ranks' rows and return hold/release reason."""
        if not rows or any(
            len(r) != ROW_SIZE or any(not math.isfinite(v) for v in r) for r in rows
        ):
            self._clear_hold()
            self._reasons["invalid"] = self._reasons.get("invalid", 0) + 1
            return "invalid"

        num_ranks = len(rows)
        if self._num_ranks is not None and num_ranks != self._num_ranks:
            self._cost.reset()
            self._t_dec = None
            self._t_dec_init.clear()
            self._t_dec_warm = False
            self._t_dec_rejects = 0
            self._mix_rejects = 0
        self._num_ranks = num_ranks

        parsed = [_RankRow(*r) for r in rows]
        period = sum(r.period for r in parsed) / num_ranks
        self._clock += period
        self._learn(parsed, period)

        # Exclude periods that ran prefill (e.g. under async scheduling overlap).
        if self._held is not None and not any(r.done_tokens > 0.0 for r in parsed):
            self._held += period
            self._rent += self.ttft_weight * self._prev_queued * period

        reason = self._decide(parsed)
        self.hold = reason in ("wait", "idle")
        if reason == "wait":
            if self._held is None:
                self._held = 0.0
            self._prev_queued = sum(r.queued for r in parsed)
        else:
            self._held = None
            self._rent = 0.0
            self._prev_queued = 0.0
        if self.log_stats:
            self._log(reason)
        return reason

    def _learn(self, rows: list[_RankRow], period: float) -> None:
        if self._skip_sample:
            self._skip_sample = False
            return
        if period <= 0.0 or not any(r.done for r in rows):
            return
        max_tok = max(r.done_tokens for r in rows)
        if max_tok > 0.0:
            if self._t_dec is None:
                return
            m_ktok = max_tok / 1e3
            s_ktok = sum(r.done_tokens for r in rows) / 1e3
            extra_s = self._cost.predict_ms(m_ktok, s_ktok) / 1e3
            if self._cost.w < 1.0 or period < _STALL_FACTOR * (self._t_dec + extra_s):
                self._mix_rejects = 0
                self._cost.update(m_ktok, s_ktok, (period - self._t_dec) * 1e3)
            else:
                self._mix_rejects += 1
                if self._mix_rejects >= _MAX_STALL_REJECTS:
                    self._mix_rejects = 0
                    self._cost.update(m_ktok, s_ktok, (period - self._t_dec) * 1e3)
            return

        if not self._t_dec_warm:
            self._t_dec_init.append(period)
            ordered = sorted(self._t_dec_init)
            self._t_dec = ordered[(len(ordered) - 1) // 2]
            self._t_dec_at = self._clock
            if len(self._t_dec_init) >= _DEC_INIT_SAMPLES:
                self._t_dec_warm = True
                self._t_dec_init.clear()
        elif self._t_dec is not None and period < _STALL_FACTOR * self._t_dec:
            self._t_dec_rejects = 0
            w = math.exp(-(self._clock - self._t_dec_at) / _DEC_TAU_S)
            self._t_dec = w * self._t_dec + (1.0 - w) * period
            self._t_dec_at = self._clock
        else:
            self._t_dec_rejects += 1
            if self._t_dec_rejects >= _MAX_STALL_REJECTS:
                self._t_dec = period
                self._t_dec_at = self._clock
                self._t_dec_rejects = 0

    def _decide(self, rows: list[_RankRow]) -> str:
        decodes = sum(r.decodes for r in rows)
        if decodes == 0.0:
            return "no_decode"
        if self._t_dec is None or self._cost.w < 1.0:
            return "cold"
        # Release all ranks to piggyback when any rank has prefill and no decode.
        if any(r.decodes == 0.0 and r.x > 0.0 for r in rows):
            return "no_local_decode"

        avail = [r for r in rows if not (r.work > 0.0 and r.x == 0.0)]
        n_avail = len(avail)
        if n_avail == 0:
            return "blocked"

        t_dec = self._t_dec
        c = self._cost
        if not any(r.work for r in rows):
            m_typ = c.a_mat[0][1] / c.w if c.w > 0.0 else 0.0
            amort_ms = (
                (c.f + c.a * m_typ) * (1.0 - 1.0 / n_avail) if n_avail > 1 else c.f
            )
            if 0.5 * decodes * (amort_ms / 1e3) > self.ttft_weight * t_dec:
                return "idle"
            return "nothing"

        if sum(r.x for r in rows) == 0.0:
            return "blocked"

        m_ktok = max(r.x for r in rows) / 1e3
        s_ktok = sum(r.x for r in rows) / 1e3
        h = self.max_wait - (self._held or 0.0)
        if h <= 0.0:
            return "deadline"

        avail_budget_ktok = sum(self.prefill_budget(r.decodes) for r in avail) / 1e3
        f_waste = (
            c.f * max(0.0, 1.0 - s_ktok / avail_budget_ktok)
            if avail_budget_ktok > 0.0
            else 0.0
        )
        a_waste = c.a * max(0.0, m_ktok - s_ktok / n_avail)
        # Factor 0.5 aligns default ttft_weight=1.0 with the E2E optimum.
        buy_cost = 0.5 * decodes * (f_waste + a_waste) / 1e3
        wait = min(t_dec, h)
        queued = sum(r.queued for r in rows)
        if self._rent + self.ttft_weight * queued * wait < buy_cost:
            return "wait"
        return "cost"

    def _log(self, reason: str) -> None:
        self._reasons[reason] = self._reasons.get(reason, 0) + 1
        if self._clock - self._logged_at < _LOG_INTERVAL_S:
            return
        self._logged_at = self._clock
        c = self._cost
        logger.info(
            "UCM DP prefill hold: %s | t_dec=%.1fms F=%.1fms a=%.1fms/ktok "
            "b=%.1fms/ktok w=%.0f",
            " ".join(f"{k}={v}" for k, v in sorted(self._reasons.items())),
            (self._t_dec or 0.0) * 1e3,
            c.f,
            c.a,
            c.b,
            c.w,
        )
        self._reasons = {}


class PrefillHold:
    """Adapter binding `PrefillHoldPolicy` to a vLLM 0.30.0 `Scheduler`."""

    def __init__(
        self,
        scheduler: Any,
        *,
        ttft_weight: float,
        max_wait_s: float,
    ) -> None:
        spec = scheduler.vllm_config.speculative_config
        self._scheduler = scheduler
        self.policy = PrefillHoldPolicy(
            max_wait=max_wait_s,
            ttft_weight=ttft_weight,
            token_budget=scheduler.max_num_scheduled_tokens,
            input_budget=scheduler.scheduler_config.max_num_batched_tokens,
            decode_tokens_per_req=1 + scheduler.num_spec_tokens,
            draft_slots_per_req=(
                spec.max_num_new_slots_for_drafting if spec is not None else 0
            ),
            log_stats=scheduler.parallel_config.data_parallel_rank == 0,
        )
        self.hold = False
        self._last_sync: float | None = None
        self._pending: deque[tuple[Any, int]] = deque()
        self._done_tokens: int | None = None

    def on_scheduled(self, output: Any, requests: Mapping[str, Any]) -> None:
        """Record scheduled prefill tokens before `num_computed_tokens` advances."""
        if output.total_num_scheduled_tokens == 0:
            return
        num_scheduled = output.num_scheduled_tokens
        tokens = 0
        for new in output.scheduled_new_reqs:
            request = requests[new.req_id]
            if request.num_tokens - request.num_computed_tokens > 1:
                tokens += num_scheduled[new.req_id]
        for req_id in output.scheduled_cached_reqs.req_ids:
            if requests[req_id].is_prefill_chunk:
                tokens += num_scheduled[req_id]
        self._pending.append((output, tokens))

    def on_step_finished(self, output: Any) -> None:
        """Mark a scheduled step as completed for timing on the next DP sync."""
        for i, (pending, tokens) in enumerate(self._pending):
            if pending is output:
                for _ in range(i + 1):
                    self._pending.popleft()
                self._done_tokens = tokens
                return

    def local_row(self) -> _RankRow:
        """Build this rank's `_RankRow` for the next DP all-reduce."""
        from vllm.v1.request import RequestStatus

        sched = self._scheduler
        now = time.monotonic()
        period = 0.0 if self._last_sync is None else now - self._last_sync
        self._last_sync = now

        done = 0.0
        done_tokens = 0.0
        if self._done_tokens is not None:
            done = 1.0
            done_tokens = float(self._done_tokens)
            self._done_tokens = None

        # v0.30.0 keeps async KV loads in _inflight_prefills; only count RUNNING chunks.
        chunks = [
            r for r in sched._inflight_prefills if r.status == RequestStatus.RUNNING
        ]
        decodes = float(max(0, len(sched.running) - len(chunks)))
        if not chunks and next(self._startable_waiting(), None) is None:
            return _RankRow(done, period, done_tokens, 0.0, 0.0, decodes, 0.0)

        budget = self.policy.prefill_budget(decodes)
        if budget <= 0:
            return _RankRow(done, period, done_tokens, 1.0, 0.0, decodes, 0.0)

        cap = sched.scheduler_config.long_prefill_token_threshold
        x = queued = 0
        work = 0.0
        for remaining in self._prefill_queue(chunks):
            work = 1.0
            if remaining is None:
                break
            if x < budget:
                step_cap = min(remaining, cap) if cap > 0 else remaining
                x += min(step_cap, budget - x)
            queued += 1
        return _RankRow(
            done, period, done_tokens, work, float(x), decodes, float(queued)
        )

    def _prefill_queue(self, chunks: list[Any]) -> Iterator[int | None]:
        for req in sorted(chunks, key=lambda r: r.arrival_time):
            remaining = req.num_tokens - req.num_computed_tokens
            if remaining > 0:
                yield remaining
        sched = self._scheduler
        slots = (
            sched.max_num_running_reqs
            - sched.num_waiting_for_streaming_input
            - len(sched.running)
        )
        for req in self._startable_waiting():
            if slots <= 0:
                break
            slots -= 1
            remaining = req.num_tokens - req.num_computed_tokens
            # Full prefix hits leave 1 token, which vLLM never defers.
            if remaining > 1:
                yield remaining
        else:
            return
        yield None

    def _startable_waiting(self) -> Iterator[Any]:
        """Yield up to `_MAX_QUEUE_SCAN` waiting requests ready to start now."""
        from vllm.v1.core.sched.request_queue import SchedulingPolicy
        from vllm.v1.request import RequestStatus

        sched = self._scheduler
        ready_skipped = [
            req
            for req in sched.skipped_waiting
            if (
                req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
                and req.request_id in sched.finished_recving_kv_req_ids
            )
            or not sched._is_blocked_waiting_status(req.status)
        ]
        ready_waiting = [
            req
            for req in sched.waiting
            if not sched._is_blocked_waiting_status(req.status)
        ]
        if sched.policy == SchedulingPolicy.PRIORITY:
            merged: Iterator[Any] = heapq.merge(ready_skipped, ready_waiting)
        else:
            merged = heapq.merge(
                ready_skipped, ready_waiting, key=lambda r: r.arrival_time
            )
        return itertools.islice(merged, _MAX_QUEUE_SCAN)

    def on_dp_sync(self, rows: Sequence[Sequence[float]], idle: bool) -> None:
        self.policy.update(rows)
        if idle:
            self.policy.reset()
            self._pending.clear()
            self._done_tokens = None
        self.hold = self.policy.hold


def _sync_dp_state_with_row(
    dp_group: Any,
    has_unfinished: bool,
    pending_pause: bool,
    scheduler_state: Sequence[float],
) -> tuple[bool, bool, list[list[float]]]:
    """Combined CPU SUM all-reduce carrying unfinished, pause, and `_RankRow`."""
    import torch

    dp_size = dp_group.size()
    n = len(scheduler_state)
    buf = [0.0] * (2 + dp_size * n)
    buf[0] = float(has_unfinished)
    buf[1] = float(pending_pause)
    rank = dp_group.rank()
    start = 2 + rank * n
    buf[start : start + n] = scheduler_state
    tensor = torch.tensor(buf, dtype=torch.float64, device="cpu")
    torch.distributed.all_reduce(
        tensor, op=torch.distributed.ReduceOp.SUM, group=dp_group
    )
    rows = tensor[2:].view(dp_size, n).tolist()
    pause_count = int(tensor[1].item())
    has_unfinished_global = tensor[0].item() > 0 or pause_count % dp_size != 0
    return has_unfinished_global, pause_count == dp_size, rows


@when_imported("vllm.v1.core.sched.scheduler")
def patch_scheduler_for_prefill_hold(mod: Any) -> None:
    cls = mod.Scheduler
    if getattr(cls, "_ucm_dp_prefill_hold_patched", False):
        return
    enabled, _, _ = resolve_prefill_hold_config()
    if not enabled:
        return

    orig_schedule = cls.schedule
    orig_update_after_schedule = cls._update_after_schedule
    orig_update_from_output = cls.update_from_output

    def schedule(self: Any, throttle_prefills: bool = False) -> Any:
        hold: PrefillHold | None = getattr(self, "_ucm_prefill_hold", None)
        if hold is None:
            return orig_schedule(self, throttle_prefills=throttle_prefills)
        if hold.hold:
            # Replace prefill_capacity_bound bypass while prefill-hold is active.
            orig_bound = self.prefill_capacity_bound
            self.prefill_capacity_bound = False
            try:
                return orig_schedule(self, throttle_prefills=True)
            finally:
                self.prefill_capacity_bound = orig_bound
        return orig_schedule(self, throttle_prefills=False)

    def _update_after_schedule(self: Any, scheduler_output: Any) -> None:
        hold: PrefillHold | None = getattr(self, "_ucm_prefill_hold", None)
        if hold is not None:
            hold.on_scheduled(scheduler_output, self.requests)
        return orig_update_after_schedule(self, scheduler_output)

    def update_from_output(
        self: Any, scheduler_output: Any, model_runner_output: Any
    ) -> Any:
        result = orig_update_from_output(self, scheduler_output, model_runner_output)
        hold: PrefillHold | None = getattr(self, "_ucm_prefill_hold", None)
        if hold is not None:
            hold.on_step_finished(scheduler_output)
        return result

    cls.schedule = schedule
    cls._update_after_schedule = _update_after_schedule
    cls.update_from_output = update_from_output
    cls._ucm_dp_prefill_hold_patched = True
    logger.info("UCM vLLM 0.30.0 Scheduler patched for cross-DP prefill hold")


@when_imported("vllm.v1.engine.core")
def patch_dp_engine_core_for_prefill_hold(mod: Any) -> None:
    cls = mod.DPEngineCoreProc
    if getattr(cls, "_ucm_dp_prefill_hold_patched", False):
        return
    enabled, ttft_weight, max_wait_s = resolve_prefill_hold_config()
    if not enabled:
        return

    orig_has_global = cls._has_global_unfinished_reqs
    orig_should_throttle = cls._should_throttle_prefills

    def _get_or_create_hold(self: Any) -> PrefillHold | None:
        hold = getattr(self, "_ucm_prefill_hold", None)
        if hold is not None:
            return hold
        if getattr(self, "_ucm_prefill_hold_disabled", False):
            return None
        if self.vllm_config.parallel_config.data_parallel_size <= 1:
            logger.warning(
                "UCM_DP_PREFILL_HOLD_ENABLE=1 ignored: requires data_parallel_size > 1"
            )
            self._ucm_prefill_hold_disabled = True
            return None
        if self.vllm_config.scheduler_config.prefill_schedule_interval > 1:
            logger.warning(
                "UCM_DP_PREFILL_HOLD_ENABLE=1 ignored: incompatible with "
                "prefill_schedule_interval > 1"
            )
            self._ucm_prefill_hold_disabled = True
            return None
        hold = PrefillHold(
            self.scheduler,
            ttft_weight=ttft_weight,
            max_wait_s=max_wait_s,
        )
        self._ucm_prefill_hold = hold
        self.scheduler._ucm_prefill_hold = hold
        logger.info(
            "UCM DP prefill hold enabled: dp_rank=%d/%d, ttft_weight=%.3f, "
            "max_wait=%.3fs",
            self.dp_rank,
            self.vllm_config.parallel_config.data_parallel_size,
            ttft_weight,
            max_wait_s,
        )
        return hold

    def _should_throttle_prefills(self: Any) -> bool:
        if _get_or_create_hold(self) is not None:
            return False
        return orig_should_throttle(self)

    def _has_global_unfinished_reqs(self: Any, local_unfinished: bool) -> bool:
        hold = _get_or_create_hold(self)
        if hold is None:
            return orig_has_global(self, local_unfinished)

        self.step_counter += 1
        row = hold.local_row()
        has_unfinished, pause_consensus, rows = _sync_dp_state_with_row(
            self.dp_group,
            has_unfinished=local_unfinished,
            pending_pause=self.pending_pause,
            scheduler_state=row,
        )
        hold.on_dp_sync(rows, idle=not has_unfinished)

        if pause_consensus:
            self.ignore_start_dp_wave = True
            self.pending_pause = False
            logger.debug("DP pause consensus reached, ignoring START_DP_WAVE.")

        return has_unfinished

    cls._should_throttle_prefills = _should_throttle_prefills
    cls._has_global_unfinished_reqs = _has_global_unfinished_reqs
    cls._ucm_dp_prefill_hold_patched = True
    logger.info("UCM vLLM 0.30.0 DPEngineCoreProc patched for cross-DP prefill hold")


# Re-invoke directly if another UCM patch already set `_ucm_patched` on these modules.
if "vllm.v1.core.sched.scheduler" in sys.modules:
    patch_scheduler_for_prefill_hold(sys.modules["vllm.v1.core.sched.scheduler"])
if "vllm.v1.engine.core" in sys.modules:
    patch_dp_engine_core_for_prefill_hold(sys.modules["vllm.v1.engine.core"])
