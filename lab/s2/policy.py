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
    """Estimate demand from backlog growth and allow time for cold workers.

    The recommendation is a TOTAL worker count, including starting workers.
    No trace seed, absolute burst time, or reference-cost table is consulted.
    """
    capacity = max(float(obs.capacity), 1e-9)
    previous_t = mem.get("last_t", obs.t - DECIDE_EVERY)
    elapsed = max(1.0, obs.t - previous_t)
    previous_queue = mem.get("last_queue", obs.waiting)

    if obs.waiting > 0:
        # A backlogged ready fleet is busy; conservation estimates arrival rate.
        observed_rate = max(0.0, obs.ready * capacity +
                            (obs.waiting - previous_queue) / elapsed)
    else:
        # In replay running is the most recent served count; live observations
        # are less precise, so queue growth remains the primary scale-up signal.
        observed_rate = min(max(0.0, float(obs.running)), obs.ready * capacity)
    rate = max(observed_rate, 0.7 * mem.get("rate", observed_rate))
    drain_seconds = max(float(DECIDE_EVERY), min(10.0, obs.cold_s))
    desired = math.ceil((rate + obs.waiting / drain_seconds) / (capacity * 0.85))
    desired = max(MIN_WORKERS, min(MAX_WORKERS, desired))

    current = obs.ready + obs.starting
    history = mem.setdefault("queue_recs", [])
    history.append((obs.t, desired))
    window = max(30.0, obs.cold_s + DECIDE_EVERY)
    history = [(t, count) for t, count in history if obs.t - t <= window]
    mem["queue_recs"] = history
    if desired < current:
        if obs.starting or obs.waiting:
            desired = current  # Do not cancel capacity before it can serve.
        else:
            desired = max(count for _, count in history)

    mem.update(last_t=obs.t, last_queue=obs.waiting, rate=rate)
    return max(MIN_WORKERS, min(MAX_WORKERS, desired))


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
