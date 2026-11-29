#!/usr/bin/env python3
"""
Journal ablation: TND_DIS and TND_DIS_inv (multi-view, paper protocol) optimised WITH and WITHOUT the
disagreement-relation penalty d - 2(sqrt(e) - e) <= 0. This penalty is a training heuristic that is exact
only for binary labels; the certificate 2 U_e + U_d is the same in both variants.

Both variants are run on the same forest, splits, certification sample, budget and iterations (paired), by
wrapping experiments/run_paper_pairs.py, whose default keeps both variants only for multiclass tasks.
Grid: the ten binary tasks of the stage-1 runs and Corel (multiclass), stumps / weak / strong trees,
10% and 50% labeled, alpha in {1, 1.1}, seeds 0-9 (same seeds and forests as `run_grid.py --version paper`).

    python experiments/run_relation_ablation.py run --dataset mfeat-large --task ovo:4:9 --config stump --fraction 0.1
    python experiments/run_relation_ablation.py grid --workers 4
"""
import itertools
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MULTICLASS_TASKS = [("corel", "none", "corel")]
FRACTIONS = [0.1, 0.5]
ALPHAS = ["1", "1.1"]
OUT = ROOT / "results-paper-pairs"


def variants(binary, families, orders, ctnd_methods=None):
    """Both relation settings for every task (binary and multiclass)."""
    families = [f for f in families if f.startswith("TND_DIS")]
    if not families:
        raise ValueError("this ablation only concerns TND_DIS and TND_DIS_inv")
    return list(itertools.product(families, orders, ("barrier",), (True, False)))


def run(argv):
    import experiments.run_paper_pairs as rpp
    rpp.variants = variants
    sys.argv = [rpp.__file__, *argv, "--bounds", "TND_DIS", "TND_DIS_inv"]
    rpp.main()


def grid(workers):
    from experiments.run_grid import BINARY_TASKS, CONFIGS
    jobs = []
    for (ds, task, tag), cfg, frac in itertools.product(BINARY_TASKS + MULTICLASS_TASKS, CONFIGS, FRACTIONS):
        cmd = [sys.executable, str(Path(__file__).resolve()), "run", "--dataset", ds, "--task", task, "--config", cfg,
               "--fraction", str(frac), "--alphas", *ALPHAS, "--out", str(OUT)]
        jobs.append((f"{ds}_{tag}_{cfg}_{frac}", cmd))
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MVPB_DEVICE="cpu", PYTHONUNBUFFERED="1")
    log_dir = OUT / "logs_relation_ablation"
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(jobs)} jobs on {workers} workers", flush=True)
    t0 = time.time()

    def launch(name, cmd):
        with open(log_dir / f"{name}.log", "a", encoding="utf-8") as f:
            return name, subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=ROOT).returncode

    done = failures = 0
    with ThreadPoolExecutor(workers) as ex:
        for fut in as_completed([ex.submit(launch, n, c) for n, c in jobs]):
            name, rc = fut.result()
            done += 1
            failures += int(rc != 0)
            print(f"[{done}/{len(jobs)}] {'OK ' if rc == 0 else 'ERR'} {name} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if failures:
        raise SystemExit(f"{failures} job(s) failed")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "grid":
        grid(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 4)
    elif len(sys.argv) >= 2 and sys.argv[1] == "run":
        run(sys.argv[2:])
    else:
        sys.exit(__doc__)
