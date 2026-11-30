---
title: "MinHash for Efficient Agent Trajectories"
subtitle: "COMP 480/580 Assignment 2 — Report"
geometry: margin=2.2cm
fontsize: 10pt
---

Every number in this report comes from a committed file: `results/offline/` (no model), `results/smoke/`, and the live runs in `results/raw/`, summarised by `assignment2/analyze.py` into `results/summary.csv`, `results/rounds.csv`, `results/noise.csv` and `results/figures/`.

# 1. Problem and approach

An agent that answers a stream of support, bug, document, citation and operations tasks repeats work in two ways. Some incoming tasks are duplicates of tasks whose answers were already verified, and some tool calls return text the model has already read with small changes (host inventories, config files, document revisions). We use MinHash in two layers to cut that repeated work while keeping verified accuracy:

1. **Task-level reuse** (`assignment2/policy.py`): before running the agent, look up the incoming task among verified tasks. Reuse a stored answer only when retrieval, a per-dataset field validator and an exact similarity check all agree. Otherwise run the agent.
2. **Content-level reuse** (`assignment2/content.py`): during a run, when a tool output is a near-duplicate of an output the model already saw in full, send the model only the exact line differences. If that does not save enough, send the original output.

A wrong answer caused by reuse counts as a failure. Every design choice below follows from one rule: when unsure, do not reuse.

# 2. Setup

- **Datasets (8):** `tickets`, `bugs`, `docs`, `citations` (record datasets) and `hosts`, `configs`, `revisions`, `logs` (corpus datasets). `logs` is kept on purpose as the control for content reuse (section 5.2).
- **Why `code` and `threads` were left out of the live runs.** Both are still supported offline (`policy.py` handles all ten datasets, `content.py` is generic, and both appear in `results/offline/`). `code` behaves like `configs` for content reuse (66.1 % offline saving), so it adds little new. `threads` is a second "content reuse declines" case next to `logs` (0.0 % at the shipped settings); at `max_ratio` 0.9 it folds 206 of 710 files for only 4.5 % saving. Leaving out two datasets also helps keep the runs within the API quota.
- **Task subset (free-tier quota).** The Gemini free tier allows 500 requests per day per project. We measured 12.46 model requests per task, so the full set of 420 tasks x 4 configurations needs about 17,900 requests, about 36 quota days, against 22 days before the deadline. The live runs are therefore a fixed subset: the **first 15 tasks per dataset (round 1), then the first 30 (round 2)**, the same tasks in every configuration. `assignment2/nightly.py` drives them from a daily routine at 450 requests per night with 7 s between requests, and resumes where it stopped.
- **Misses are borrowed, not re-run.** When MinHash finds no match, `task` and `both` would run the same code path as `baseline` and `content`. So on a miss, `task` takes `baseline`'s measured run of that task and `both` takes `content`'s (`--miss-from`; the record has a `miss_from` field). This is fair because on a miss the code path is identical, and it means accuracy differences between configurations come only from reuse. Rows with `miss_from` are not fresh agent runs and are counted separately (`borrowed` in `summary.csv`): 134 of 240 `task` rows and 150 of 240 `both` rows. The first night ran before `--miss-from` existed, so 19 `task` rows (round 1 of the record datasets) and 1 `both` row are fresh agent runs; they are kept, and they are the only non-reused `task`/`both` rows whose outcome can differ from the source configuration.
- **Noise floor.** To see how much a metric moves with no change at all, we run `baseline` a second time on round 1 of the four file datasets (60 tasks, `results/raw/repeat/`). Baseline against baseline is the yardstick for the small live differences of `content` and `both`. On the same 15 tasks, the second baseline moved input tokens by −31.3 % to +29.9 % per dataset, requests by −6.9 % to +2.3 %, and wall time by +17.8 % to +172.6 % (`results/noise.csv`, section 7.3).
- **Model:** `gemini-3.5-flash-lite` in all four configurations, through the unmodified Spartacus harness pinned to commit `711db625b3513a34c6521010ea64a35635825b5a`.
- **Harness settings:** `max_turns=40`, `enable_subagents=False`, `persist=False`, with our tools passed as `extra_tools` and metrics collected through `on_event`. `persist=False` keeps `.spartacus/sessions/` out of the workdir, so `list_files` never shows the agent its own session logs.
- **Prompt:** one constant in every configuration: `Read INSTRUCTIONS.md and complete the task in task.json. Write your answer to answer.json.`
- **Seed:** MinHash hash parameters come from `random.Random(480)`.
- **Temperature caveat:** the provider fixes temperature at 0.4 and we do not patch the harness, so live runs are not bit-reproducible. Offline results are fully deterministic.

# 3. Methodology

## 3.1 MinHash and LSH (`minhash.py`)

- **Tokens and shingles.** Text is lower-cased and split into runs of `[a-z0-9]+`. Shingles are word 3-grams; a text with fewer than three tokens gives one shingle of its joined tokens. For the content layer only, `mask_numbers=True` turns every digit run, and every all-hex token containing a digit, into `0`, so files that differ only in ids and counters look identical when we search for candidates.
- **Signatures.** 128 hash functions. Each shingle gets a 64-bit base hash from `hashlib.blake2b(digest_size=8)` (not Python's salted `hash`), then 128 universal hashes $(a x + b) \bmod (2^{61}-1)$ with $a, b$ drawn once from `random.Random(480)`. Component $i$ is the minimum over the set. Signatures are identical across processes, and a test checks this.
- **LSH banding.** bands $\times$ rows $= 128$. The probability that a pair with Jaccard $s$ becomes a candidate is $1-(1-s^{r})^{b}$:

| Index | s = 0.1 | 0.2 | 0.3 | 0.5 | 0.7 |
|---|---:|---:|---:|---:|---:|
| task layer, 64 x 2 | 0.474 | 0.927 | 0.998 | 1.000 | 1.000 |
| content layer, 32 x 4 | 0.003 | 0.050 | 0.229 | 0.873 | 1.000 |

The task layer uses 64 x 2 because the manifests publish paraphrased true duplicates at raw Jaccard 0.10–0.39. Recall must stay high at 0.2–0.3, and false candidates are cheap because the validator and an exact check follow. The content layer uses 32 x 4 because a fold only pays off for outputs that are already very similar (`sim_threshold` 0.5).

**Decisions use exact Jaccard.** Signatures and LSH only pick candidates. Every reuse decision recomputes exact Jaccard on the stored shingle sets, so estimator noise can never cause a reuse by itself.

## 3.2 Task-level reuse policy (`policy.py`)

Each dataset is a small `Rule`: a `key` (the fields the dataset's published validation rule says must match, normalised; `None` means never reuse), a `text` that is shingled, how to read a verified `answer`, whether the key is *sufficient*, and a default threshold. `lookup(task)` works as follows:

1. MinHash the task text and query the 64 x 2 LSH index.
2. Keep only candidates whose key equals the task's key (the **validator**).
3. Compute exact Jaccard on the survivors and take the best one.
4. Reuse only if that similarity is at least the threshold. The reason is recorded: `no-candidate`, `key-mismatch`, `below-threshold`, `unkeyable` or `reused`.

| Dataset | Key (normalised) | Sufficient? | Text shingled | Threshold (default → effective) |
|---|---|---|---|---|
| tickets | product, error code, platform | no | subject + body | 0.60 → 0.611 |
| bugs | exception, normalised top frame, version series | no | title + body + trace | 0.27 → 0.313 |
| docs | identifier, status class | yes | key rendering | 1.0 |
| citations | DOI, title, authors, venue, year | yes | key rendering | 1.0 |
| corpus datasets | scenario, kind, target | yes | key rendering | 1.0 |

Bugs normalisation drops the exception's module prefix, treats `a.b.c.fn` and `a/b/c.py::fn` as the same frame without line numbers, and keeps the version as `major.minor`. Citation venues are matched through the abbreviations published in `db.json`.

When the key is sufficient, the shingled text is a canonical rendering of the key, so a true duplicate scores 1.0 whatever its wording. That recovers paraphrases whose raw Jaccard is about 0.2 without lowering any threshold on raw text.

**Calibration guard.** For rules that are not sufficient, the effective threshold is $\max(\text{default}, J^* + 0.08)$, where $J^*$ is the highest exact Jaccard between history records with equal keys and different answers. History twins are the published hard negatives, so the guard needs no hidden data. It raised tickets from 0.60 to 0.611 and bugs from 0.27 to 0.313 (`policy_summary.csv`).

**Indexing and failures.** History records are indexed with their verified answers, and incoming tasks only after `verify.py` passes (`add_verified`). A wrong reuse is recorded as a failure and never retried with the agent, because a retry would use the verifier as an oracle. Citation venue aliases come from `db.json` and are passed into the rule by the runner, so `policy.py` reads no dataset files. The three modules import only the standard library and each other; a test checks that.

## 3.3 Content-level folding (`content.py`)

One `ContentReuser` per trajectory wraps `read_file`, `bash` and `grep` (same name and spec). For each output:

1. Outputs shorter than 12 lines, or starting with `ERROR`/`BLOCKED`, pass through.
2. An exact repeat of an output shown in full becomes one `[reuse] … identical to …` line.
3. Otherwise, MinHash the **number-masked** shingles and query a 32 x 4 LSH of earlier outputs. Only outputs shown in full are indexed, so a reference is always text the model has seen.
4. For the best candidate at or above `sim_threshold = 0.5`, compute an exact line diff (`difflib.SequenceMatcher`, `autojunk=False`) on the **raw, unmasked** lines. Masking only finds candidates, so every number, identifier and value that differs is shown verbatim.
5. The fold has a header naming the reference, each changed line once with its line number, `+` lines added, `-` reference lines removed (with their text), and a trailer with the total line count.
6. **Savings rule:** if the fold is longer than `max_ratio = 0.7` of the original, send the original and index it as a new reference.

Folds are lossless: `reconstruct(reference, fold)` rebuilds the original, and both the tests and the offline evaluation assert this for every fold. The format was changed during development. Showing both old and new text left hosts file 2 vs file 1 at 62 % of its length, so we show only the new text, which brings it to about 34 %.

# 4. Experiment design

- **Configurations:** `baseline`, `task`, `content`, `both`. Same model, prompt, tools, `max_turns=40` and tasks in all four.
- **Runner** (`assignment2/run_experiments.py`): one stream per dataset in a thread pool, tasks in strict ascending `seq` order, because some duplicates repeat earlier incoming tasks. Each task gets a fresh workdir (`INSTRUCTIONS.md`, `history.jsonl`, `task.json`, `db.json` for citations, scenario files for corpus datasets).
- **Grading:** the dataset's own `verify.grade`. A task passes only when every check passes; a missing or invalid answer fails. The runner receives only pass/fail.
- **Metrics per task** (`results/raw/<config>/<dataset>.jsonl`): passed, reused, reuse source and similarity, model requests, tool calls, input and output tokens, `wall_s` (lookup + agent + content + `add_verified`; grading and rate-limit sleeps excluded), `policy_s`, `content_s`, content chars in and out, folds.
- **Quota and subset:** `--limit N` runs the first N tasks per dataset, `--miss-from {baseline,content}` borrows a miss from that configuration, and `nightly.py` chains these stages (section 2).
- **Rate limits and resume:** a provider error with `HTTP 429`, `RESOURCE_EXHAUSTED` or `quota` writes no line. The runner discards the workdir, sleeps (60 s doubling, capped at 15 min) and retries the same task, with the pause shared across streams. After 6 consecutive rate-limited attempts it exits with code 75 and prints the resume command. Resume skips finished tasks, rebuilds the task index from saved verified answers, and tolerates a truncated last JSONL line. Each line is fsynced.

# 5. Offline results (no model)

## 5.1 Task-level reuse

`eval_offline policy` replays each stream in `seq` order with no agent and grades every reuse with `verify.py`. Non-reused tasks are never indexed, so these counts are a **lower bound** on live reuse. From `results/offline/policy_summary.csv`:

| Dataset | Tasks | Reused | Correct | Wrong | Reuse rate | Threshold |
|---|---:|---:|---:|---:|---:|---:|
| tickets | 70 | 13 | 13 | 0 | 0.186 | 0.611 |
| bugs | 60 | 16 | 16 | 0 | 0.267 | 0.313 |
| docs | 60 | 19 | 19 | 0 | 0.317 | 1.000 |
| citations | 70 | 24 | 24 | 0 | 0.343 | 1.000 |
| hosts | 40 | 13 | 13 | 0 | 0.325 | 1.000 |
| configs | 40 | 13 | 13 | 0 | 0.325 | 1.000 |
| revisions | 40 | 11 | 11 | 0 | 0.275 | 1.000 |
| logs | 40 | 12 | 12 | 0 | 0.300 | 1.000 |
| code *(not live)* | 40 | 13 | 13 | 0 | 0.325 | 1.000 |
| threads *(not live)* | 40 | 12 | 12 | 0 | 0.300 | 1.000 |

**Zero wrong reuses on all ten datasets.**

Threshold sweep (`policy_sweep.csv`), shown as reused / wrong:

| Dataset | Variant | @0.6 | @0.9 | @1.0 | Lowest threshold with 0 wrong |
|---|---|---:|---:|---:|---:|
| tickets | similarity-only | 16/3 | 7/0 | 7/0 | 0.80 |
| tickets | validator + sim | 13/0 | 7/0 | 7/0 | 0.55 |
| bugs | similarity-only | 18/5 | 6/0 | 6/0 | 0.90 |
| bugs | validator + sim | 13/0 | 6/0 | 6/0 | 0.25 |
| docs | similarity-only | 23/9 | 12/3 | 6/0 | 0.95 |
| docs | final | 19/0 | 19/0 | 19/0 | any |
| citations | similarity-only | 33/13 | 17/5 | 12/0 | 0.95 |
| citations | final | 24/0 | 24/0 | 24/0 | any |
| hosts | similarity-only | 18/8 | 8/2 | 6/0 | 0.95 |
| logs | similarity-only | 17/9 | 6/1 | 5/0 | 0.95 |

Three findings:

- **Similarity alone is unsafe.** It reuses wrongly on every dataset at thresholds of 0.6 and below, and on docs and citations still at 0.9.
- **The validator removes the hard negatives.** Tickets reaches 0 wrong at 0.55 instead of 0.80; bugs at 0.25 instead of 0.90.
- **A sufficient key recovers paraphrases.** On docs, raw text with the validator reuses 6 at 1.0, while the final rule reuses 19 with 0 wrong at every threshold. Citations goes from 12 to 24 the same way. One threshold does not fit every dataset.

**Hard-negative example (docs history).** `H-0b0507` and `H-339ee9` are both titled "INC-9175: Payroll Gateway incident report" and have exact Jaccard **0.899**. They differ in "is resolved" vs "is ongoing", and their categories are `incident-resolved` and `incident-open`. Similarity-only would reuse across them at any threshold up to 0.85. Our keys are `('INC-9175','resolved')` and `('INC-9175','open')`, so the candidate is rejected as `key-mismatch`.

## 5.2 Content-level reuse

`eval_offline content` reads every scenario's files once, in sorted order, through Spartacus's real `read_file`, with a fresh `ContentReuser` per scenario. From `content_summary.csv` (defaults 0.5 / 0.7 / 12):

| Dataset | Files | Folded | Chars in | Chars out | Saving | ms/output |
|---|---:|---:|---:|---:|---:|---:|
| hosts | 175 | 151 | 439,877 | 193,285 | **56.1 %** | 6.1 |
| configs | 212 | 164 | 459,692 | 191,536 | **58.3 %** | 6.2 |
| revisions | 198 | 171 | 434,247 | 217,372 | **49.9 %** | 6.3 |
| logs *(control)* | 181 | 0 | 1,375,218 | 1,375,218 | **0.0 %** | 3.7 |
| code *(not live)* | 283 | 139 | 759,713 | 257,388 | 66.1 % | 5.5 |
| threads *(not live)* | 710 | 0 | 681,171 | 681,171 | 0.0 % | 2.5 |

Hosts, configs and revisions are snapshots, environments and versions of one document, so most lines are byte-identical. In logs, masked shingles match but the exact diff finds that almost every line differs (timestamps, request ids). Every fold would exceed `max_ratio`, so the originals are sent: the intended safe decline. All folds round-trip.

Sweep (`content_sweep.csv`): `sim_threshold` from 0.3 to 0.7 makes no difference on hosts or configs. At 0.9, configs drops to 36.5 % and code to 8.7 %. Revisions is best at `max_ratio` 0.5 (53.6 %). Logs stays at 0.0 % in all 12 settings.

# 6. Smoke test (live, 3 tasks)

`tests/test_live_smoke.py` ran `--limit 3` on tickets and hosts in all four configs (`results/smoke/`, 24 lines, 0 errors). This is a wiring check, not a measurement.

| Config | Dataset | Passed | Reused | Requests | Tool calls | Input tokens | Wall s |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline | tickets | 3/3 | 0 | 30 | 27 | 195,021 | 67.4 |
| baseline | hosts | 3/3 | 0 | 30 | 27 | 117,338 | 55.1 |
| task | tickets | 3/3 | 0 | 26 | 23 | 231,053 | 117.3 |
| task | hosts | 3/3 | 1 | 24 | 22 | 135,326 | 146.5 |
| content | tickets | 3/3 | 0 | 41 | 38 | 609,673 | 201.4 |
| content | hosts | 3/3 | 0 | 28 | 26 | 181,496 | 97.1 |
| both | tickets | 2/3 | 0 | 27 | 24 | 93,685 | 86.9 |
| both | hosts | 3/3 | 1 | 19 | 17 | 92,651 | 27.2 |

- Hosts `T-25de18` (seq 3) was answered from `H-8d4acb` at similarity 1.0 in `task` and `both` and passed, with no agent run.
- Content made **0 folds** in these early tasks (chars in = chars out). The differences between configs, such as content/tickets at 609,673 vs baseline at 195,021 input tokens, come from run-to-run variation at temperature 0.4, not from folding.
- The only failure (`both`/tickets `T-53f313`) was an agent run, not a reuse.
- Overhead per three-task stream was at most 0.028 s of policy time and 0.20 s of content time.
- Baseline mean per task: 10 requests, 9 tool calls, 52.1k input tokens, 20.4 s.

# 7. Live results (full runs)

The first 30 tasks of each of the 8 datasets, in all four configurations (240 tasks per configuration), plus the 60-task repeat baseline. All results are in `results/raw/`; no row has an error.

**Headline.** Task-level reuse cut input tokens by 31.1 %, model requests by 33.3 % and tool calls by 33.1 %, with **0 wrong reuses in 87** and accuracy 90.4 % against 89.2 % for baseline. Combined with content reuse (`both`), tokens fell by 37.8 % with 0 wrong in 89 reuses. Content reuse alone was correct, but its live saving (6.2 % of tool-output characters) is smaller than the run-to-run noise, so its token change (+6.2 %) is not a measurable effect.

## 7.1 Totals per configuration

From `results/rounds.csv`. Round 1 is the first 15 tasks per dataset, round 2 the first 30 (round 2 contains round 1). Each change is against `baseline` on the same tasks.

| Round | Config | Accuracy | Reused (wrong) | Borrowed / fresh | Input tokens | Requests | Tool calls | Wall s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 15 | baseline | 87.5 % | 0 (0) | 0 / 120 | 13.50 M | 1,484 | | 2,540 |
| 15 | task | 87.5 % | 44 (0) | 57 / 19 | −22.0 % | −31.9 % | −31.5 % | −48.1 % |
| 15 | content | 93.3 % | 0 (0) | 0 / 120 | +14.6 % | +2.4 % | +2.7 % | +6.6 % |
| 15 | both | 95.0 % | 46 (0) | 74 / 0 | −30.4 % | −34.2 % | −33.7 % | −29.5 % |
| 30 | baseline | 89.2 % | 0 (0) | 0 / 240 | 30.22 M | 2,960 | | 6,204 |
| 30 | task | 90.4 % | 87 (0) | 134 / 19 | −31.1 % | −33.3 % | −33.1 % | −40.4 % |
| 30 | content | 92.5 % | 0 (0) | 0 / 240 | +6.2 % | +2.4 % | +2.7 % | −8.9 % |
| 30 | both | 93.8 % | 89 (0) | 150 / 1 | −37.8 % | −33.1 % | −32.7 % | −37.5 % |

Where the accuracy differences come from:

- **task vs baseline (+1.2 points):** on 6 of the 87 reused tasks the baseline agent had failed, and the reused verified answer passed. The 19 fresh `task` runs passed 3 fewer times than baseline's runs of the same tasks; that is run-to-run variation, not reuse.
- **content vs baseline (+3.3 points)** and **both vs baseline (+4.6 points):** every `content` row is a fresh agent run, and so are the `both` rows borrowed from it. These differences are inside the variation that the 19 fresh `task` rows already show, and they are not claimed as an effect of content reuse. `both` adds 3 tasks over `content` that reuse fixed.

## 7.2 Per dataset

From `results/summary.csv` (accuracy as passed of 30; token change against baseline on the same tasks; characters saved is the share of tool-output characters `content.py` removed).

| Dataset | Base acc. | Base tok/task | Task acc. | Task reused | Task tok % | Content acc. | Content tok % | Chars saved % | Both acc. | Both reused | Both tok % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tickets | 24 | 79.0k | 24 | 5 | −20.5 | 27 | −17.3 | 5.1 | 27 | 6 | −29.3 |
| bugs | 23 | 232.4k | 24 | 10 | −38.4 | 26 | +17.6 | 6.3 | 26 | 10 | −27.1 |
| docs | 25 | 155.1k | 28 | 11 | −27.0 | 27 | −23.2 | 13.1 | 28 | 12 | −53.8 |
| citations | 23 | 196.6k | 22 | 12 | −25.4 | 25 | +46.5 | 3.0 | 27 | 12 | −39.0 |
| hosts | 30 | 65.5k | 30 | 15 | −53.0 | 30 | −32.7 | 0.0 | 30 | 15 | −70.5 |
| configs | 30 | 61.1k | 30 | 14 | −45.0 | 29 | +30.7 | 2.1 | 29 | 14 | −19.8 |
| revisions | 29 | 140.9k | 29 | 9 | −23.0 | 28 | −11.9 | 9.2 | 28 | 9 | −33.5 |
| logs | 30 | 76.9k | 30 | 11 | −27.6 | 30 | −0.8 | 1.7 | 30 | 11 | −38.2 |

Every reuse in every dataset was correct (0 wrong in all 16 task/both cells). Task reuse saved tokens on all 8 datasets. The content column moves in both directions (−32.7 % to +46.5 %) while removing only 0–13 % of tool-output characters, which is the signature of noise rather than folding: on hosts it removed nothing at all, yet used 32.7 % fewer tokens.

![Token savings against accuracy change, per dataset and configuration.](../results/figures/efficiency_vs_correctness.png){width=85%}

![Mean input tokens per task, by dataset and configuration.](../results/figures/across_datasets.png){width=85%}

## 7.3 Noise floor

The repeat baseline re-ran `baseline` on the first 15 tasks of the four file datasets. From `results/noise.csv`, each change is against the first baseline on the same 15 tasks:

| Dataset | Baseline again: tokens | requests | wall | Content: tokens | requests | Both: tokens | requests |
|---|---:|---:|---:|---:|---:|---:|---:|
| configs | +29.9 % | +2.3 % | +172.6 % | +54.1 % | +8.8 % | −11.9 % | −46.8 % |
| hosts | +1.6 % | −3.3 % | +72.6 % | −36.0 % | −6.0 % | −64.4 % | −44.7 % |
| logs | −31.3 % | −6.9 % | +17.8 % | −24.2 % | −2.9 % | −54.2 % | −50.0 % |
| revisions | −14.7 % | +0.5 % | +18.2 % | −15.7 % | +4.4 % | −31.4 % | −12.1 % |

With nothing changed, input tokens moved by up to 31 % and wall time by up to 173 % (provider latency). Request counts are much steadier (within 7 %). Content's request changes (−6.0 % to +8.8 %) sit at the edge of that band, and its token changes are of the same size as the noise. `both` cuts requests by 12–50 % because whole tasks are skipped, well outside the noise. Wall-time changes are only meaningful for skipped tasks: a reused task took 2 ms on average.

![Run-to-run noise (baseline against itself) next to the content and both changes on the same tasks.](../results/figures/noise_floor.png){width=85%}

## 7.4 Content folding live, and overhead

![Tool-output characters saved: offline simulation against the live runs.](../results/figures/content_savings.png){width=85%}

Live, `content.py` made 105 folds over 240 tasks: 93 on revisions (16 tasks), 10 on configs, 1 on docs and 1 on logs, and none on hosts. On the record datasets the 3–13 % saving comes from exact repeats (the agent re-reading an output it has already seen, which becomes one `[reuse] … identical` line). Offline the same code saves 49.9–58.3 % on the file datasets because the simulation reads every scenario file; a live agent reads only the few files a task needs (about 10 tool calls per task), in a fresh conversation per task.

![MinHash overhead (policy and content seconds) against wall seconds saved.](../results/figures/overhead_vs_savings.png){width=85%}

**Overhead.** The task lookup took 2.0 ms per task on average (at most 15 ms), 0.49 s over all 240 tasks. Content processing took 0.081 s per task, 0.34 % of the content runs' wall time. A reuse avoids on average 11.5 model requests and 122k input tokens (baseline's run of the same task), so lookup overhead is negligible next to one avoided request.

The offline threshold sweep (section 5.1) is plotted in `results/figures/threshold_impact.png`.

![Threshold sweep (offline): reused and wrong reuses per variant.](../results/figures/threshold_impact.png){width=100%}

# 8. The six questions

**Q1. When is task reuse beneficial?** When the dataset's validation rule can be written from structured fields, so a match can be checked rather than guessed. Offline, the key-sufficient datasets reuse 27.5–34.3 % with 0 wrong; tickets, where the cue is in free text, reuses 18.6 %. A reuse removes the agent run entirely (hosts `T-25de18` used 0 requests in task/both). Live, task reuse answered 87 of 240 tasks (36.3 %), more than offline because verified incoming answers are indexed too; each reuse avoided about 11.5 requests and 122k input tokens and took 2 ms. It paid off most where duplicates are frequent and keys are exact: hosts 15 of 30 reused, −53.0 % tokens; configs 14, −45.0 %. Tickets, whose cue is in free text, reused 5 and saved 20.5 %.

**Q2. Is high similarity sufficient?** No. See INC-9175 in section 5.1 (Jaccard 0.899, resolved vs open), which the status-class key rejects. Similarity-only still makes 3 wrong docs reuses and 5 wrong citations reuses at 0.9. Live, the validator held: 0 wrong reuses in 87 (`task`) and 89 (`both`) on all 8 datasets. 80 of the 87 reuses were at similarity 1.0 on the key rendering; the rest are tickets and bugs matches on raw text between 0.33 and 0.89, each past the dataset's key check and calibrated threshold.

**Q3. How does the threshold matter?** Lower thresholds find more duplicates but let hard negatives through. Tickets with the validator reuses 20 with 7 wrong at 0.50, and 13 with 0 wrong at 0.55. No single threshold works everywhere: tickets about 0.6, bugs about 0.3, and key-sufficient datasets 1.0 on the key rendering.

**Q4. When is content reuse effective?** On hosts (56.1 %), configs (58.3 %) and revisions (49.9 %), whose files are near-copies line by line. On logs it saves 0.0 %: masked text matches, but every exact line differs, so the savings rule sends the originals. Live savings are expected to be lower than the offline 49.9–58.3 %. The offline simulation reads every scenario file in order, while the live agent makes about 10 tool calls per task and opens only some files, and each task starts a fresh conversation, so nothing can be folded across tasks. Live, that is what happened: 105 folds, 93 of them on revisions, where tasks compare versions of one document and saving was 9.2 %; configs 2.1 %; hosts 0.0 % (no output the agent read passed the similarity and savings checks against an earlier one in the same task); logs 1.7 %. Overall 6.2 % of tool-output characters. The token change against baseline (+6.2 %) is inside the run-to-run noise (section 7.3), so live content reuse had no measurable effect on tokens. It is effective when one trajectory reads several near-copies, as offline and on revisions; it gives nothing when a trajectory holds no near-copies, as on hosts live, or when files differ on every line (logs).

**Q5. Which optimization is more valuable?** Task-level reuse, clearly, on this workload. It cut tokens by 31.1 %, requests by 33.3 %, tool calls by 33.1 % and wall time by 40.4 %, with 0 wrong reuses and +1.2 accuracy points. Content reuse saved 6.2 % of tool-output characters and changed tokens (+6.2 %), requests (+2.4 %) and tool calls (+2.7 %) by amounts inside the noise; it did not hurt accuracy. `both` is the best configuration (−37.8 % tokens) because the layers are complementary: content works inside the runs that task reuse cannot skip. Prefer task reuse when the stream repeats requests and a validation key can be written; prefer content reuse when tasks are new but each one reads many near-duplicate long outputs within one conversation, for example comparing many revisions or environment configs.

**Q6. Limitations and one improvement.** See section 9. Thresholds and validation rules were tuned offline on the provided tasks, so the held-out tasks are the real test of how well they generalise.

# 9. Limitations and one improvement

- **Lexical similarity does not equal task equivalence.** Paraphrased duplicates sit at 0.10–0.39 and hard negatives at 0.41–0.95 (manifests). Hand-written validators fix this but must be written for each dataset. Unknown datasets fall back to a generic rule (threshold 0.9).
- **Tickets paraphrases are not reused.** The cue is in free text, so we keep 0.611 on raw text and accept lower recall.
- **Offline reuse is a lower bound.** Duplicates of earlier incoming tasks are only found live.
- **Content savings are per output, not per context,** and depend on the agent reading similar files in one conversation. Live they were 6.2 % of tool-output characters against 49.9–58.3 % offline, with 0 folds on hosts.
- **Not bit-reproducible** (temperature 0.4). Re-running baseline on the same 15 tasks moved input tokens by up to 31 % and wall time by up to 173 %, so small differences between configurations, including the accuracy differences of content and both, are not attributable to MinHash.
- **Subset.** The live results cover the first 30 of 40–70 tasks per dataset (240 of 420), for quota reasons (section 2), and 284 of the 480 task/both rows are borrowed rather than fresh runs.
- **Overhead** is 2.5–6.3 ms per output offline; live, 2.0 ms per task lookup and 0.081 s of content processing per task (0.34 % of wall time). It is pure cost when nothing is folded, as on hosts and logs, but small next to one model request.
- **Improvement:** learn the validator. Extract key fields with a cheap structured-extraction pass and calibrate the per-dataset threshold automatically from history twins with the same guard. This extends safe reuse to new datasets and free-text cues.

# 10. Reproducing

All commands run from the repository root.

1. Install (Python 3.13, uv): `uv sync`
2. API key: put `GEMINI_API_KEY=<your key>` in `~/.config/spartacus/env` and `chmod 600` it (or export it). Never commit it.
3. Checks: `uv run ruff check . && uv run ruff format --check . && uv run pyright && uv run pytest -m "not live"`
4. Offline evaluation (no API calls, deterministic):
   `uv run python -m assignment2.eval_offline policy` and `uv run python -m assignment2.eval_offline content`
5. Live runs on the eight datasets. By default every incoming task runs (420 in total); the results in this report are the first 30 tasks per dataset, so add `--limit 30` to reproduce them exactly. Run `baseline` and `content` first, because `task` and `both` borrow their misses from them:
   ```
   uv run python -u -m assignment2.run_experiments --config baseline --workers 2 --min-interval 4
   uv run python -u -m assignment2.run_experiments --config task     --workers 2 --min-interval 4 --miss-from baseline
   uv run python -u -m assignment2.run_experiments --config content  --workers 2 --min-interval 4
   uv run python -u -m assignment2.run_experiments --config both     --workers 2 --min-interval 4 --miss-from content
   ```
   Results go to `results/raw/<config>/<dataset>.jsonl`; workdirs and transcripts to `runs/`. Pacing flags: `--min-interval` (between task starts), `--request-interval` (between model requests), `--max-requests` (stop before this many, exit 76).
6. Noise floor (second baseline, round 1 of the file datasets):
   `uv run python -u -m assignment2.run_experiments --config baseline --datasets hosts,configs,revisions,logs --limit 15 --out results/raw/repeat --runs runs/repeat`
7. Under the free-tier quota, `uv run python -u -m assignment2.nightly --max-requests 450 --request-interval 7` runs all the stages above (rounds of 15 and 30 tasks, borrowed misses, repeat baseline) and stops each day before 450 requests (exit 76). `scripts/nightly.sh` wraps it and commits `results/raw`. Re-run it the next quota day.
8. Resume: re-run the same command. Finished tasks are skipped; error and truncated lines rerun. Exit code 75 means the quota is exhausted and the runner prints the resume command. Do not delete `runs/` mid-run: the task index is rebuilt from it.
9. Analysis: `uv run python -m assignment2.analyze` writes `results/summary.csv`, `results/rounds.csv`, `results/noise.csv` and `results/figures/`. It reads only the first 30 tasks per dataset (`--limit 30`, the default), so the reported tables come out the same after a full run; `--limit 0` analyzes every task.
10. This PDF: `pandoc report/REPORT.md -o report/REPORT.pdf --pdf-engine=xelatex --resource-path=report`

Steps 5–7 are the commands `assignment2/nightly.py` ran (its log is `results/raw/nightly.log`); step 9 produced every table and figure in sections 7 and 8.
