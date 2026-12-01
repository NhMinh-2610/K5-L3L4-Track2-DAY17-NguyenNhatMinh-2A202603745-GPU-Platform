"""Reproducible validation on public and additional traces; never changes policy."""
from pathlib import Path
import hashlib
import json
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lab.s2.policy import policy_cpu, policy_queue
from lab.s2.sim import replay


def main():
    references = json.loads((ROOT / "grader/reference_costs.json").read_text())["costs"]
    public = []
    for key, reference_cost in references.items():
        seed, cold = map(int, key.split("/"))
        cpu = replay(policy_cpu, seed, cold)
        queue = replay(policy_queue, seed, cold)
        public.append({"seed": seed, "cold_s": cold, "queue_cost": queue["cost"],
                       "cpu_cost": cpu["cost"], "reference_cost": reference_cost,
                       "ratio_to_reference": queue["cost"] / reference_cost,
                       "queue_p95_wait_s": queue["p95_wait_s"]})
    extra = []
    for seed in range(101, 121):
        for cold in (0.3009759650003616, 10.0, 40.0):
            cpu = replay(policy_cpu, seed, cold)
            queue = replay(policy_queue, seed, cold)
            extra.append({"seed": seed, "cold_s": cold, "queue_cost": queue["cost"],
                          "cpu_cost": cpu["cost"], "ratio_to_cpu": queue["cost"] / cpu["cost"],
                          "queue_p95_wait_s": queue["p95_wait_s"],
                          "served": queue["served"], "cpu_served": cpu["served"]})
    output = {"policy_sha256": hashlib.sha256((ROOT / "lab/s2/policy.py").read_bytes()).hexdigest(),
              "public": public, "additional_scenarios": extra,
              "additional_count": len(extra),
              "additional_mean_cost_ratio_to_cpu": statistics.mean(x["ratio_to_cpu"] for x in extra),
              "additional_queue_cheaper_count": sum(x["queue_cost"] < x["cpu_cost"] for x in extra),
              "additional_all_tasks_served": all(x["served"] == x["cpu_served"] for x in extra)}
    target = ROOT / "results/s2/policy_validation.json"
    target.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in output.items() if k != "additional_scenarios"}, indent=2))


if __name__ == "__main__":
    main()
