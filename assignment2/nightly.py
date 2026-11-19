"""Staged live runs under a daily request budget (Gemini free tier).

The free tier allows about 10 requests per minute and 500 per day per project, which is too
little for every task in every configuration. This driver runs a fixed plan in rounds so the
four configurations always cover the same tasks:

    round 1: first 15 tasks per dataset    round 2: first 30 tasks per dataset
    baseline and task on the eight reported datasets
    content and both on the four file datasets (hosts, configs, revisions, logs)
    then content and both on the four record datasets, round 1 then round 2
    then a second baseline of round 1 on the file datasets, written to `results/raw/repeat/`:
    baseline against baseline measures the model's run-to-run noise

task and both take baseline's and content's measured run of a task when MinHash finds no match
(`--miss-from`, see run_experiments), so only baseline, content and actual reuses are measured
live. Each night it resumes where the last one stopped (finished tasks are skipped), spaces requests
by `--request-interval` and stops before `--max-requests`. Run it once per quota day:

    python -m assignment2.nightly --max-requests 450 --request-interval 7

Exit codes: 0 all stages done, 76 budget spent for today, 75 provider quota exhausted.
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

from assignment2.run_experiments import (
    EXIT_BUDGET,
    EXIT_RATE_LIMITED,
    MISS_SOURCES,
    OUT_DIR,
    REPORTED,
    RUNS_DIR,
    Pacer,
    Settings,
    run,
)

FILE_DATASETS = ("hosts", "configs", "revisions", "logs")
RECORD_DATASETS = tuple(d for d in REPORTED if d not in FILE_DATASETS)
ROUNDS = (15, 30)
REPEAT = "repeat"  # subdirectory of results/raw and runs for the second baseline

Stage = tuple[str, int, tuple[str, ...], str | None]  # config, limit, datasets, subdirectory


def stages(rounds: tuple[int, ...] = ROUNDS) -> list[Stage]:
    """Stages in the order they run; finished stages cost nothing when re-entered."""
    plan: list[Stage] = []
    for limit in rounds:
        plan += [("baseline", limit, REPORTED, None), ("task", limit, REPORTED, None)]
        plan += [("content", limit, FILE_DATASETS, None), ("both", limit, FILE_DATASETS, None)]
    for limit in rounds:
        plan += [("content", limit, RECORD_DATASETS, None), ("both", limit, RECORD_DATASETS, None)]
    plan.append(("baseline", rounds[0], FILE_DATASETS, REPEAT))
    return plan


def _rel(path: Path) -> str:
    """Repository-relative path for the printed resume command."""
    try:
        return str(path.relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m assignment2.nightly")
    parser.add_argument("--max-requests", type=int, default=450)
    parser.add_argument("--request-interval", type=float, default=7.0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--rounds", default=",".join(map(str, ROUNDS)))
    parser.add_argument(
        "--no-miss-from", dest="miss_from", action="store_false",
        help="run the agent on every task/both miss instead of reusing the source run",
    )  # fmt: skip
    args = parser.parse_args(argv)
    rounds = tuple(int(n) for n in args.rounds.split(","))
    pacer = Pacer(args.request_interval, args.max_requests)
    print(f"{datetime.now():%Y-%m-%d %H:%M} start, budget {args.max_requests}", flush=True)
    for config, limit, datasets, subdir in stages(rounds):
        stage_argv = ["--config", config, "--datasets", ",".join(datasets), "--limit", str(limit)]
        miss_from = MISS_SOURCES.get(config) if args.miss_from else None
        if miss_from:
            stage_argv += ["--miss-from", miss_from]
        out, runs = OUT_DIR, RUNS_DIR
        if subdir:
            out, runs = OUT_DIR / subdir, RUNS_DIR / subdir
            stage_argv += ["--out", _rel(out), "--runs", _rel(runs)]
        settings = Settings(
            config=config, limit=limit, miss_from=miss_from, out=out, runs=runs, argv=stage_argv
        )
        where = f" {subdir}" if subdir else ""
        print(
            f"stage {config}{where} limit={limit} {','.join(datasets)} "
            f"({pacer.requests} requests so far)",
            flush=True,
        )
        code = run(list(datasets), settings, args.workers, 0.0, pacer)
        if code in (EXIT_BUDGET, EXIT_RATE_LIMITED):
            print(f"{datetime.now():%Y-%m-%d %H:%M} stopped ({code}), {pacer.requests} requests")
            return code
    print(f"{datetime.now():%Y-%m-%d %H:%M} all stages done, {pacer.requests} requests")
    return 0


if __name__ == "__main__":
    sys.exit(main())
