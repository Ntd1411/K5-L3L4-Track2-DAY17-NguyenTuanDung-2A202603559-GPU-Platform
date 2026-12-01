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
    """Queue- and arrival-rate-aware autoscaling policy for IO-bound workers."""
    current = obs.ready + obs.starting
    prev_t = mem.get("prev_t")
    prev_waiting = mem.get("prev_waiting", 0)

    if prev_t is None or obs.t <= prev_t:
        inst_lam = float(obs.running + obs.waiting)
    else:
        dt = obs.t - prev_t
        if obs.waiting > 0 or prev_waiting > 0:
            inst_lam = max(0.0, obs.ready * obs.capacity + (obs.waiting - prev_waiting) / dt)
        else:
            inst_lam = float(obs.running)

    prev_lam = mem.get("est_lam", inst_lam)
    alpha = 0.7 if inst_lam >= prev_lam else 0.35
    est_lam = alpha * inst_lam + (1.0 - alpha) * prev_lam

    mem["prev_t"] = obs.t
    mem["prev_waiting"] = obs.waiting
    mem["est_lam"] = est_lam

    # Steady-state capacity needed for estimated arrival rate + backlog drain over a short horizon.
    rate_workers = est_lam / (obs.capacity * 0.85)
    drain_horizon = max(float(DECIDE_EVERY), 0.4 * obs.cold_s)
    backlog_workers = obs.waiting / (obs.capacity * drain_horizon) if obs.waiting > 0 else 0.0
    raw_desired = max(MIN_WORKERS, min(MAX_WORKERS, math.ceil(rate_workers + backlog_workers)))

    # Avoid scaling down prematurely and paying cold-start penalties again.
    window = max(20.0, min(35.0, obs.cold_s))
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, raw_desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]

    desired = raw_desired
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
