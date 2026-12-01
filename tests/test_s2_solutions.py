"""Behavioral contracts for the student implementations; no GPU required."""
from __future__ import annotations

import asyncio
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import unittest

from lab.s2.executors import run_async, run_processes
from lab.s2.policy import MAX_WORKERS, MIN_WORKERS, Obs, policy_queue


def child_observation(left, right):
    return left - right, mp.get_start_method(), os.getpid()


class SpawnContracts(unittest.TestCase):
    def test_tuple_arguments_order_and_spawn_are_preserved(self):
        results = run_processes(child_observation, [(8, 3), (2, 9), (7, 1)], 2)
        self.assertEqual([value for value, _, _ in results], [5, -7, 6])
        self.assertTrue(all(method == "spawn" for _, method, _ in results))
        self.assertTrue(all(pid != os.getpid() for _, _, pid in results))

    def test_importing_demo_has_no_pool_or_stdout_side_effect(self):
        result = subprocess.run([sys.executable, "-c", "import lab.s2.demo_spawn"],
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "")


class AsyncContracts(unittest.IsolatedAsyncioTestCase):
    async def test_concurrency_limit_and_input_order(self):
        active = peak = 0

        async def work(value, delay):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            try:
                await asyncio.sleep(delay)
                return value
            finally:
                active -= 1

        results = await run_async(work, [("slow", 0.04), ("fast", 0.001),
                                         ("last", 0.005)], 2)
        self.assertEqual(results, ["slow", "fast", "last"])
        self.assertEqual(peak, 2)
        self.assertEqual(active, 0)
        self.assertEqual(await run_async(work, [], 2), [])
        with self.assertRaises(ValueError):
            await run_async(work, [], 0)


class ShardContracts(unittest.TestCase):
    def test_ownership_is_identical_across_hash_randomization_seeds(self):
        code = ("import json; from lab.s2.shard import shard_key, shard_of; "
                "print(json.dumps([shard_of(shard_key(f'HCM-0001-{i:07d}'), 4) "
                "for i in range(100)]))")
        outputs = []
        for seed in ("1", "987654"):
            result = subprocess.run([sys.executable, "-c", code], check=True,
                                    env=dict(os.environ, PYTHONHASHSEED=seed),
                                    capture_output=True, text=True, timeout=15)
            outputs.append(json.loads(result.stdout))
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(set(outputs[0]), {0, 1, 2, 3})


class QueuePolicyContracts(unittest.TestCase):
    def test_backlog_scales_up_without_double_counting_starting_workers(self):
        mem = {}
        wanted = policy_queue(Obs(5, 100, 8, 1, 0, 0.15, 20, 8), mem)
        self.assertGreater(wanted, 1)
        held = policy_queue(Obs(10, 0, 0, 1, wanted - 1, 0, 20, 8), mem)
        self.assertGreaterEqual(held, wanted)
        self.assertLessEqual(held, MAX_WORKERS)

    def test_idle_fleet_eventually_scales_down_and_stays_bounded(self):
        mem = {}
        for t in range(0, 101, 5):
            wanted = policy_queue(Obs(t, 0, 0, 8, 0, 0, 10, 8), mem)
            self.assertGreaterEqual(wanted, MIN_WORKERS)
            self.assertLessEqual(wanted, MAX_WORKERS)
        self.assertEqual(wanted, MIN_WORKERS)


if __name__ == "__main__":
    unittest.main()
