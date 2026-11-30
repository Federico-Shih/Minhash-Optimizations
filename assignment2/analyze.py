"""Tables and plots from the live runs (`results/raw`) and the offline CSVs (`results/offline`).

Reads `<raw>/<config>/<dataset>.jsonl` as written by `run_experiments`, and works on any
subset: a missing config or dataset becomes a row with `status=missing`, a run that has not
covered every incoming task is `partial`. Lines with an `error`, or that are not a JSON object
with a `tid`, are skipped; the last line per `tid` wins.

Changes against baseline are computed on the tasks both configs have finished (`compared`),
so partial runs are compared like for like. Percent changes are of the summed metric over
those tasks; accuracy change is in percentage points. A change against a baseline total of
zero (e.g. policy seconds) is left blank.

Only the first `--limit` tasks per dataset (by `seq`, default 30: the subset the report
evaluates) are read, so runs over the full set still give the reported table; `--limit 0`
reads every task.

Besides `summary.csv` (one row per dataset and config) it writes `rounds.csv` (each config's
totals over all datasets for round 1, the first 15 tasks, and round 2, the first 30) and
`noise.csv` (the repeat baseline under `<raw>/repeat/` against the first baseline on the same
tasks, next to content and both, so a change inside run-to-run noise reads as noise). Rows
with `miss_from` are counted as `borrowed`: they copy another config's measured run and are
not fresh agent runs.

    python -m assignment2.analyze [--raw results/raw] [--offline results/offline]
                                  [--summary results/summary.csv] [--figures results/figures]
                                  [--limit 30]
"""

import argparse
import csv
import json
import sys
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure  # pyplot-free: no GUI backend or global state

from assignment2.eval_offline import CORPUS_DATASETS, DATASETS_DIR, ROOT
from assignment2.run_experiments import CONFIGS, REPORTED, task_files

RAW_DIR = ROOT / "results" / "raw"
OFFLINE_DIR = ROOT / "results" / "offline"
SUMMARY_CSV = ROOT / "results" / "summary.csv"
ROUNDS = (15, 30)  # nested subsets run by nightly.py
NOISE_METRICS = ("input_tokens", "model_requests", "wall_s")
FIGURES_DIR = ROOT / "results" / "figures"
EVAL_LIMIT = 30  # tasks per dataset in the reported evaluation (free-tier quota)
METRICS = ("model_requests", "tool_calls", "input_tokens", "wall_s", "policy_s", "content_s")
SWEEP_DATASETS = ("tickets", "bugs", "docs", "citations")
CONTROL = "logs"  # no near-duplicate files, so content reuse should save nothing
# Same colour per config in every figure; baseline is the neutral reference.
COLORS = {"baseline": "#8a8984", "task": "#2a78d6", "content": "#eb6834", "both": "#1baf7a"}
VARIANT_COLORS = {"similarity-only": "#e34948", "validator+similarity": "#eda100",
                  "final": "#6250d6"}  # fmt: skip
OFFLINE_COLOR = "#52514e"
INK, MUTED = "#0b0b0b", "#8a8984"
Results = dict[tuple[str, str], dict[str, dict]]  # (config, dataset) -> tid -> line


def _parse(line: str) -> dict | None:
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(row, dict) or "tid" not in row or row.get("error"):
        return None
    return row


def load_results(raw: Path) -> Results:
    """Every finished task line under `raw`, keyed by (config, dataset) then tid."""
    results: Results = {}
    if not raw.is_dir():
        return results
    for config_dir in sorted(p for p in raw.iterdir() if p.is_dir()):
        for path in sorted(config_dir.glob("*.jsonl")):
            lines = (_parse(line) for line in path.read_text(errors="replace").splitlines())
            results[(config_dir.name, path.stem)] = {r["tid"]: r for r in lines if r is not None}
    return results


def first_tasks(results: Results, limit: int | None) -> Results:
    """Keep the lines of each dataset's first `limit` incoming tasks (by `seq`)."""
    if not limit:
        return results
    cutoffs: dict[str, int | None] = {}
    for _, dataset in results:
        if dataset not in cutoffs:
            seqs = [task["seq"] for task, _ in task_files(dataset)]
            cutoffs[dataset] = seqs[limit - 1] if len(seqs) >= limit else None
    return {
        key: {t: r for t, r in tasks.items() if cutoffs[key[1]] is None
              or r.get("seq") is None or r["seq"] <= cutoffs[key[1]]}
        for key, tasks in results.items()
    }  # fmt: skip


def _ordered(found: set[str], known: tuple[str, ...]) -> list[str]:
    return [k for k in known if k in found] + sorted(found - set(known))


def expected_tasks(dataset: str, limit: int | None = None) -> int | None:
    incoming = DATASETS_DIR / dataset / "env" / "incoming"
    if not incoming.is_dir():
        return None
    count = len(list(incoming.glob("*.json")))
    return min(count, limit) if limit else count


def _pct(new: float, old: float) -> float | None:
    return 100 * (new - old) / old if old else None


def _total(lines: list[dict], metric: str) -> float:
    return sum(float(r.get(metric) or 0) for r in lines)


def summarize(dataset: str, config: str, tasks: dict[str, dict], base: dict[str, dict] | None,
              expected: int | None) -> dict:  # fmt: skip
    """One summary row. Numbers stay unrounded here; `write_summary` formats them."""
    lines, n = list(tasks.values()), len(tasks)
    row: dict = {"dataset": dataset, "config": config, "tasks": n, "expected": expected}
    row["status"] = "missing" if n == 0 else "complete" if expected in (None, n) else "partial"
    passed = sum(bool(r.get("passed")) for r in lines)
    reused = sum(bool(r.get("reused")) for r in lines)
    row["accuracy"] = passed / n if n else None
    row["reuse_rate"] = reused / n if n else None
    row["reused"] = reused
    row["borrowed"] = sum(bool(r.get("miss_from")) for r in lines)
    row["fresh_runs"] = n - reused - row["borrowed"]
    row["wrong_reuses"] = sum(bool(r.get("reused")) and not r.get("passed") for r in lines)
    for metric in METRICS:
        row[f"total_{metric}"] = _total(lines, metric)
        row[f"mean_{metric}"] = row[f"total_{metric}"] / n if n else None
    chars_in, chars_out = _total(lines, "content_chars_in"), _total(lines, "content_chars_out")
    row["content_saving_pct"] = 100 * (1 - chars_out / chars_in) if chars_in else None
    row["minhash_s"] = row["total_policy_s"] + row["total_content_s"]
    common = sorted(set(tasks) & set(base or {}))
    row["compared"] = len(common)
    mine, theirs = [tasks[t] for t in common], [(base or {})[t] for t in common]
    row["accuracy_change_pp"] = (
        100 * (sum(bool(r.get("passed")) for r in mine) - sum(bool(r.get("passed")) for r in theirs))
        / len(common) if common else None
    )  # fmt: skip
    for metric in METRICS:
        row[f"{metric}_change_pct"] = (
            _pct(_total(mine, metric), _total(theirs, metric)) if common else None
        )
    row["wall_s_saved"] = _total(theirs, "wall_s") - _total(mine, "wall_s") if common else None
    return row


def summary_rows(results: Results, limit: int | None = None) -> list[dict]:
    """A row for every (dataset, config) seen anywhere, plus the four standard configs."""
    results = first_tasks(results, limit)
    datasets = _ordered({d for _, d in results}, REPORTED)
    configs = _ordered({c for c, _ in results} | set(CONFIGS), CONFIGS)
    rows = []
    for dataset in datasets:
        base, expected = results.get(("baseline", dataset)), expected_tasks(dataset, limit)
        for config in configs:
            tasks = results.get((config, dataset), {})
            rows.append(summarize(dataset, config, tasks, base, expected))
    return rows


def round_rows(results: Results, rounds: tuple[int, ...] = ROUNDS) -> list[dict]:
    """Each config's totals over every dataset, per round (first N tasks per dataset)."""
    rows = []
    for limit in rounds:
        capped = first_tasks(results, limit)
        merged = {c: {f"{d}/{t}": r for (c2, d), tasks in capped.items() if c2 == c
                      for t, r in tasks.items()} for c in {c for c, _ in capped}}  # fmt: skip
        base = merged.get("baseline", {})
        for config in _ordered(set(merged) | set(CONFIGS), CONFIGS):
            tasks = merged.get(config, {})
            row = summarize("all", config, tasks, base, None)
            datasets = {key.split("/")[0] for key in tasks}
            rows.append({"round": limit, "datasets": len(datasets)} | row)
    return rows


def noise_rows(results: Results, repeat: Results) -> list[dict]:
    """Per dataset with a repeat baseline: percent change of each metric against the first
    baseline on the same tasks, for the repeat (the noise) and for content and both."""
    rows = []
    for (config, dataset), again in sorted(repeat.items()):
        base = results.get(("baseline", dataset), {})
        if config != "baseline" or not base:
            continue
        others = {c: results.get((c, dataset), {}) for c in ("content", "both")}
        common = sorted(
            set(again) & set(base) & set.intersection(*(set(o) for o in others.values()))
        )
        row: dict = {"dataset": dataset, "tasks": len(common)}
        for name, tasks in ({"repeat": again} | others).items():
            for metric in NOISE_METRICS:
                old = _total([base[t] for t in common], metric)
                row[f"{name}_{metric}_change_pct"] = _pct(
                    _total([tasks[t] for t in common], metric), old
                )
        rows.append(row)
    return rows


def _fmt(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".") if value % 1 else f"{value:.0f}"
    return value


def write_summary(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: _fmt(v) for k, v in row.items()} for row in rows)


def read_offline_csv(path: Path) -> list[dict]:
    """An `eval_offline` CSV (line 1 is a `#` note), or [] when it does not exist."""
    if not path.is_file():
        return []
    lines = [line for line in path.read_text().splitlines() if not line.startswith("#")]
    return list(csv.DictReader(lines))


# --- figures ----------------------------------------------------------------------------


def _style(ax: Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(True, color="#e6e5e1", linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig: Figure, path: Path, rect: tuple[float, float, float, float] = (0, 0, 1, 1)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=rect)
    fig.savefig(path, dpi=150)
    return path


def _with(rows: list[dict], *keys: str) -> list[dict]:
    return [r for r in rows if r["config"] != "baseline" and all(r[k] is not None for k in keys)]


def fig_efficiency_vs_correctness(rows: list[dict], out: Path) -> Path | None:
    points = _with(rows, "input_tokens_change_pct", "accuracy_change_pp")
    if not points:
        return None
    fig = Figure(figsize=(7.5, 5))
    ax = fig.subplots()
    _style(ax)
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.axvline(0, color=MUTED, linewidth=1)
    for config in _ordered({r["config"] for r in points}, CONFIGS):
        mine = [r for r in points if r["config"] == config]
        xs = [-r["input_tokens_change_pct"] for r in mine]
        ys = [r["accuracy_change_pp"] for r in mine]
        ax.scatter(xs, ys, s=64, color=COLORS.get(config, INK), edgecolors="white",
                   linewidths=1.5, label=config, zorder=3)  # fmt: skip
        for x, y, r in zip(xs, ys, mine, strict=True):
            ax.annotate(r["dataset"], (x, y), xytext=(5, 4), textcoords="offset points",
                        fontsize=8, color=INK)  # fmt: skip
    ax.set_xlabel("input tokens saved vs baseline (%)")
    ax.set_ylabel("accuracy change vs baseline (points)")
    ax.set_title("Token savings against accuracy change, per dataset", loc="left")
    ax.legend(frameon=False, fontsize=9)
    return _save(fig, out / "efficiency_vs_correctness.png")


def fig_threshold_impact(sweep: list[dict], out: Path) -> Path | None:
    datasets = [d for d in SWEEP_DATASETS if any(r["dataset"] == d for r in sweep)]
    if not datasets:
        return None
    fig = Figure(figsize=(3.6 * len(datasets), 3.8))
    axes = fig.subplots(1, len(datasets), squeeze=False)
    for ax, dataset in zip(axes[0], datasets, strict=True):
        _style(ax)
        for variant, color in VARIANT_COLORS.items():
            mine = [r for r in sweep if r["dataset"] == dataset and r["variant"] == variant]
            if not mine:
                continue
            xs = [float(r["threshold"]) for r in mine]
            ax.plot(xs, [int(r["reused"]) for r in mine], color=color, linewidth=2,
                    label=f"{variant}: reused")  # fmt: skip
            ax.plot(xs, [int(r["wrong"]) for r in mine], color=color, linewidth=2,
                    linestyle="--", label=f"{variant}: wrong")  # fmt: skip
        ax.set_title(dataset, loc="left", fontsize=10)
    axes[0][0].set_ylabel("tasks (offline replay)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle("Without the validator, low thresholds reuse wrongly", x=0.01, ha="left")
    fig.supxlabel("similarity threshold", y=0.13, fontsize=10)
    return _save(fig, out / "threshold_impact.png", rect=(0, 0.14, 1, 1))


def _grouped_bars(ax: Axes, groups: list[str], series: dict[str, list[float | None]],
                  colors: dict[str, str], label_values: bool = False) -> None:  # fmt: skip
    width = 0.8 / max(len(series), 1)
    for i, (name, values) in enumerate(series.items()):
        for j, value in enumerate(values):
            x = j + (i - (len(series) - 1) / 2) * width
            if value is None:
                ax.text(x, 0, "n/a", ha="center", va="bottom", fontsize=7, color=MUTED)
                continue
            ax.bar(x, value, width * 0.92, color=colors[name], label=name if j == 0 else None)
            if label_values:
                ax.text(x, value, f"{value:.0f}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(range(len(groups)), groups)
    ax.legend(frameon=False, fontsize=9)


def fig_across_datasets(rows: list[dict], out: Path) -> Path | None:
    if not any(r["tasks"] for r in rows):
        return None
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    configs = _ordered({r["config"] for r in rows}, CONFIGS)
    by_key = {(r["config"], r["dataset"]): r["mean_input_tokens"] for r in rows}
    series = {c: [by_key.get((c, d)) for d in datasets] for c in configs}
    fig = Figure(figsize=(max(7.5, 1.3 * len(datasets)), 4.5))
    ax = fig.subplots()
    _style(ax)
    ax.grid(False, axis="x")
    _grouped_bars(ax, datasets, series, {c: COLORS.get(c, INK) for c in configs})
    ax.set_ylabel("mean input tokens per task")
    ax.set_title("Input tokens per task by configuration", loc="left")
    return _save(fig, out / "across_datasets.png")


def fig_overhead_vs_savings(rows: list[dict], out: Path) -> Path | None:
    points = [r for r in _with(rows, "wall_s_saved") if r["minhash_s"] > 0]
    if not points:
        return None
    fig = Figure(figsize=(7.5, 5))
    ax = fig.subplots()
    _style(ax)
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=1)
    ax.axhline(0, color=MUTED, linewidth=1)
    low = min(min(r["minhash_s"] for r in points), 1e-3)
    high = max(max(r["minhash_s"] for r in points), max(abs(r["wall_s_saved"]) for r in points))
    ax.plot([low, high], [low, high], color=MUTED, linewidth=1, linestyle=":",
            label="saved = overhead")  # fmt: skip
    for config in _ordered({r["config"] for r in points}, CONFIGS):
        mine = [r for r in points if r["config"] == config]
        xs, ys = [r["minhash_s"] for r in mine], [r["wall_s_saved"] for r in mine]
        ax.scatter(xs, ys, s=64, color=COLORS.get(config, INK), edgecolors="white",
                   linewidths=1.5, label=config, zorder=3)  # fmt: skip
        for x, y, r in zip(xs, ys, mine, strict=True):
            ax.annotate(r["dataset"], (x, y), xytext=(5, 4), textcoords="offset points",
                        fontsize=8, color=INK)  # fmt: skip
    ax.set_xlabel("MinHash seconds, policy + content (log)")
    ax.set_ylabel("wall seconds saved vs baseline (symlog)")
    ax.set_title("MinHash overhead against wall time saved", loc="left")
    ax.legend(frameon=False, fontsize=9)
    return _save(fig, out / "overhead_vs_savings.png")


def fig_content_savings(rows: list[dict], offline: list[dict], out: Path) -> Path | None:
    live = {(r["config"], r["dataset"]): r["content_saving_pct"] for r in rows}
    offline_pct = {r["dataset"]: float(r["saving_pct"]) for r in offline}
    has_live = {d for (c, d), v in live.items() if c in ("content", "both") and v is not None}
    corpus = [d for d in REPORTED if d in CORPUS_DATASETS and (d in offline_pct or d in has_live)]
    if not corpus:
        return None
    series = {
        "offline": [offline_pct.get(d) for d in corpus],
        "content": [live.get(("content", d)) for d in corpus],
        "both": [live.get(("both", d)) for d in corpus],
    }
    fig = Figure(figsize=(7.5, 4.5))
    ax = fig.subplots()
    _style(ax)
    ax.grid(False, axis="x")
    colors = {"offline": OFFLINE_COLOR, "content": COLORS["content"], "both": COLORS["both"]}
    labels = [f"{d}\n(control)" if d == CONTROL else d for d in corpus]
    _grouped_bars(ax, labels, series, colors, label_values=True)
    ax.set_ylabel("tool-output characters saved (%)")
    ax.set_title("Content folding: offline simulation and live runs", loc="left")
    return _save(fig, out / "content_savings.png")


def fig_noise_floor(noise: list[dict], out: Path) -> Path | None:
    if not noise:
        return None
    datasets = [r["dataset"] for r in noise]
    names = {"repeat": "baseline again (noise)", "content": "content", "both": "both"}
    series = {label: [r.get(f"{key}_input_tokens_change_pct") for r in noise]
              for key, label in names.items()}  # fmt: skip
    colors = {names["repeat"]: COLORS["baseline"], "content": COLORS["content"],
              "both": COLORS["both"]}  # fmt: skip
    fig = Figure(figsize=(7.5, 4.5))
    ax = fig.subplots()
    _style(ax)
    ax.grid(False, axis="x")
    ax.axhline(0, color=MUTED, linewidth=1)
    _grouped_bars(ax, datasets, series, colors, label_values=True)
    ax.set_ylabel("input tokens vs first baseline (%)")
    ax.set_title("Run-to-run noise against the content and both changes (same tasks)", loc="left")
    return _save(fig, out / "noise_floor.png")


def make_figures(rows: list[dict], offline_dir: Path, out: Path,
                 noise: list[dict] | None = None) -> dict[str, Path | None]:  # fmt: skip
    sweep = read_offline_csv(offline_dir / "policy_sweep.csv")
    content = read_offline_csv(offline_dir / "content_summary.csv")
    return {
        "efficiency_vs_correctness": fig_efficiency_vs_correctness(rows, out),
        "threshold_impact": fig_threshold_impact(sweep, out),
        "across_datasets": fig_across_datasets(rows, out),
        "overhead_vs_savings": fig_overhead_vs_savings(rows, out),
        "content_savings": fig_content_savings(rows, content, out),
        "noise_floor": fig_noise_floor(noise or [], out),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m assignment2.analyze")
    parser.add_argument("--raw", type=Path, default=RAW_DIR, help="<raw>/<config>/<ds>.jsonl")
    parser.add_argument("--offline", type=Path, default=OFFLINE_DIR)
    parser.add_argument("--summary", type=Path, default=SUMMARY_CSV)
    parser.add_argument("--figures", type=Path, default=FIGURES_DIR)
    parser.add_argument("--limit", type=int, default=EVAL_LIMIT,
                        help="first N tasks per dataset (default %(default)s); 0 for all")  # fmt: skip
    args = parser.parse_args(argv)
    results = load_results(args.raw)
    rows = summary_rows(results, args.limit)
    if not rows:
        print(f"no results under {args.raw}; nothing written")
        return 0
    noise = noise_rows(first_tasks(results, args.limit), load_results(args.raw / "repeat"))
    write_summary(args.summary, rows)
    write_summary(args.summary.with_name("rounds.csv"), round_rows(results))
    write_summary(args.summary.with_name("noise.csv"), noise)
    print(f"wrote {args.summary}, rounds.csv, noise.csv")
    for row in rows:
        acc = "" if row["accuracy"] is None else f" accuracy={row['accuracy']:.3f}"
        print(f"  {row['dataset']}/{row['config']}: {row['status']} {row['tasks']} tasks{acc}")
    for name, path in make_figures(rows, args.offline, args.figures, noise).items():
        print(f"wrote {path}" if path else f"skipped {name}.png (no data)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
