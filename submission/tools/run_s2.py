"""Run genuine S2 measurements sequentially and preserve each console log."""
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def run(name, args, timeout=180):
    command = [sys.executable, "-X", "utf8", "run.py", *args]
    result = subprocess.run(command, cwd=ROOT, env=dict(os.environ, PYTHONUTF8="1"),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", timeout=timeout)
    target = ROOT / "results/s2" / f"{name}.log"
    target.write_text(result.stdout, encoding="utf-8", newline="\n")
    print(result.stdout, flush=True)
    result.check_returncode()


def main():
    run("spawn_fixed", ["s2", "spawn"])
    run("matrix_fixed", ["s2", "matrix"])
    run("scale", ["s2", "scale", "--w", "w1", "--mode", "processes", "--ns", "1,2,4,8"])
    run("shard", ["s2", "shard"])
    run("autoscale_cpu_sim", ["s2", "autoscale", "--policy", "cpu"])
    run("autoscale_queue_sim", ["s2", "autoscale", "--policy", "queue"])
    run("export", ["s2", "export"])


if __name__ == "__main__":
    main()
