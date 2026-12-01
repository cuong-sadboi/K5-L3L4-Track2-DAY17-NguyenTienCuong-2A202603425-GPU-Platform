"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Scale on observed arrival rate + queued backlog, accounting for cold start and hysteresis."""
    current = obs.ready + obs.starting
    cap = max(obs.capacity, 1e-6)

    prev_t = mem.get("prev_t")
    prev_waiting = mem.get("prev_waiting", 0)
    if prev_t is None:
        lam_inst = float(obs.running + obs.waiting)
        lam_ema = lam_inst
    else:
        dt = max(1.0, obs.t - prev_t)
        if obs.waiting > 0 or prev_waiting > 0:
            lam_inst = max(0.0, obs.running + (obs.waiting - prev_waiting) / dt)
        else:
            lam_inst = float(obs.running)
        lam_ema = 0.65 * lam_inst + 0.35 * mem.get("lam_ema", lam_inst)

    mem["prev_t"] = obs.t
    mem["prev_waiting"] = obs.waiting
    mem["lam_ema"] = lam_ema

    rho = 0.80
    drain_s = max(float(DECIDE_EVERY), 0.35 * obs.cold_s)
    need_rate = max(lam_ema, lam_inst * 0.9) / rho + obs.waiting / drain_s
    raw_desired = max(MIN_WORKERS, math.ceil(need_rate / cap))

    hold_window = max(15.0, min(30.0, 0.75 * obs.cold_s))
    recs = mem.setdefault("recs", [])
    recs.append((obs.t, raw_desired))
    mem["recs"] = recs = [(t, d) for t, d in recs if obs.t - t <= hold_window]

    desired = raw_desired
    if raw_desired < current:
        if obs.waiting > 0:
            desired = max(raw_desired, math.ceil(lam_ema / cap))
        else:
            desired = max(d for _, d in recs)

    return max(MIN_WORKERS, min(MAX_WORKERS, desired))


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
