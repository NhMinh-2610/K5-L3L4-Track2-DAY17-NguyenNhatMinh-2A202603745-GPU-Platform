"""Ordered execution of tuple tasks with threads, spawn processes, or async IO."""
from __future__ import annotations

import asyncio
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial


def run_sequential(fn, tasks, n=1):
    return [fn(*task) for task in tasks]


def run_threads(fn, tasks, n):
    with ThreadPoolExecutor(max_workers=n) as executor:
        return list(executor.map(lambda task: fn(*task), tasks))


def _call_task(fn, task):
    """Module-level callable: spawn workers can import and unpickle it."""
    return fn(*task)


def run_processes(fn, tasks, n):
    with ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("spawn")) as executor:
        return list(executor.map(partial(_call_task, fn), tasks))


async def run_async(afn, tasks, n):
    """Bound active IO calls while preserving the original task order."""
    if n < 1:
        raise ValueError("n must be positive")
    semaphore = asyncio.Semaphore(n)

    async def one(task):
        async with semaphore:
            return await afn(*task)

    return await asyncio.gather(*(one(task) for task in tasks))


RUNNERS = {"sequential": run_sequential, "threads": run_threads, "processes": run_processes}
