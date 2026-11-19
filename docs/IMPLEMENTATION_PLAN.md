# Implementation plan — Assignment 2: MinHash for efficient agent trajectories

Run with `/run-plan T0.1` (whole milestone) or `/run-plan next`. Each task runs in a fresh
subagent, so every task entry below is self-contained. Sources of truth: `README.md`,
`Assignment_2_480_580_Fall2026.pdf`, and each `assignment2/datasets/<name>/README.md` and
`env/INSTRUCTIONS.md`.

## 0. Rules (every task follows these)

### 0.1 Goal

Use MinHash to cut agent cost (tool calls, model requests, input tokens, wall time) while
keeping verified accuracy. A wrong answer caused by reuse is a failure; when unsure, do not
reuse. Deliverables: three small readable modules, a runner, results on 8 datasets in 4
configurations, plots, and a short report answering six questions.

### 0.2 Decisions already made (do not reopen)

- **Runner:** none is provided, so we build our own (`assignment2/run_experiments.py`).
- **Datasets reported (8):** `tickets`, `bugs`, `docs`, `citations`, `hosts`, `configs`,
  `revisions`, `logs`. `code` and `threads` are not run live. `policy.py` still supports all
  ten (the six corpus sets share one rule); `content.py` is generic.
- **Live scale:** full run, all incoming tasks, all four configs. No pilot gate; only a
  tiny smoke test (T4.2) to prove the wiring before spending.
- **Reuse policy:** per-dataset validators that encode each dataset's published validation
  rule, plus similarity thresholds where the fields are not sufficient.
- **Model:** `gemini-3.5-flash-lite` for every experiment. Same prompt, tools and settings
  in all four configs.

### 0.3 Hard constraints

1. Never modify anything under `assignment2/datasets/` (data, verifiers, generators, tests)
   and never modify Spartacus. `git diff main --stat -- assignment2/datasets` must stay empty.
2. `minhash.py`, `policy.py` and `content.py` import the standard library and each other
   only. They never import from `assignment2.datasets` and never open any path containing
   `hidden`. Only the runner and evaluation scripts call `verify.py`, and they pass back a
   boolean pass/fail and nothing else.
3. No hard-coded task ids, record ids or answers. Rules may depend on field names and on
   text published in `env/INSTRUCTIONS.md`, never on specific records.
4. MinHash logic (shingling, signatures, banding) is written by us. `hashlib`/`zlib` are
   allowed for base hashes. No `datasketch` or similar.
5. Fixed seeds: MinHash hash parameters come from `random.Random(SEED)` with `SEED = 480`.
6. Keep the three modules minimal and readable: target under 150 lines for `minhash.py`,
   under 300 for `policy.py`, under 200 for `content.py`, with docstrings that explain why.
7. Never print, log or commit an API key.

### 0.4 Layout

```
assignment2/minhash.py          T1.1
assignment2/policy.py           T2.1, T2.2
assignment2/content.py          T3.1
assignment2/run_experiments.py  T4.1
assignment2/eval_offline.py     T2.3, T3.2   (no API calls)
assignment2/analyze.py          T5.5
tests/                          one test file per module
results/raw/<config>/<dataset>.jsonl   committed, one line per task
results/offline/                committed CSVs from eval_offline.py
results/figures/                committed PNGs
report/REPORT.md                T6.1
runs/                           gitignored per-task working directories
```

### 0.5 Environment and definition of done

- Python 3.13 through `uv` (`/Users/fedeshih/.local/bin/uv`); virtualenv in `.venv`.
- Spartacus is installed, unmodified, pinned to commit `711db625b3513a34c6521010ea64a35635825b5a`
  of `https://github.com/sahiljoshi515/Spartacus`.
- Definition of done for every task:
  `uv run ruff check . && uv run ruff format --check . && uv run pyright && uv run pytest -m "not live"`
  plus the task's own acceptance lines. Ruff and pyright exclude `assignment2/datasets`.
- Tests that call the Gemini API are marked `@pytest.mark.live`.
- Live tasks need `GEMINI_API_KEY` in `~/.config/spartacus/env` (mode 600) or the
  environment. If it is missing, report `STATUS: blocked` with that reason; do not work
  around it.
- Long commands: a subagent shell call times out after 10 minutes. Start long runs with
  `nohup … > runs/<name>.log 2>&1 &` and poll the output file's line count. The runner is
  resumable, so a restart is always safe.

### 0.6 Facts about the provided code (verified, rely on them)

- `spartacus.Harness(workdir, model, extra_tools, on_event, max_turns, enable_subagents, persist)`.
  A tool in `extra_tools` whose name equals a core tool replaces it. Core tools come from
  `spartacus.tools.core_tools(workdir)` as `Tool(name, spec, run)` dataclasses.
- `on_event("assistant", reply)` fires once per model request and `reply["usage"]` is
  `{"input": int, "output": int}`. `on_event("tool_start", call)` fires once per tool call.
- `read_file` returns lines as `"<n>\t<text>"`. `bash` output is capped at 12,000 chars.
- With `persist=True` the harness writes `.spartacus/sessions/` inside the workdir, which
  `list_files` would show the agent. Use `persist=False`.
- Temperature is fixed at 0.4 inside the provider, so live runs are not bit-reproducible.
  Say so in the report; do not patch it.
- Each verifier exposes `grade(tid, answer) -> {label: (passed, detail)}`; a task passes
  when every check passes. Load by path with `importlib`, from the repo root on `sys.path`.
- Working directory the agent expects: `INSTRUCTIONS.md`, `history.jsonl`, `task.json`
  (one file from `env/incoming/`), `db.json` for citations, and for corpus datasets the
  contents of `env/scenarios/<SCENARIO-ID>/` copied to the workdir root (for example
  `inventory/`, `config/`, `policy/`, `logs/`). Scenario ids in tasks vary in spelling
  (`FLT1646`, `flt-1646`); normalise to the directory name.
- Tasks carry `seq`; process a dataset's tasks in ascending `seq`, because some duplicates
  are duplicates of earlier tasks, not of history.
- Verified answers in history: tickets `resolution_id`; bugs `component` + `root_cause`;
  docs `category` (the answer also needs `duplicate_of`); citations `verdict` (the whole
  object is the answer); corpus sets `answer`.
- Corpus `INSTRUCTIONS.md` files already tell the agent that tool results may be
  abbreviated and marked `[reuse]`. Record-set instructions do not.
- Published exact-Jaccard distributions per duplicate kind are in each `MANIFEST.json`
  under `similarity`. Paraphrased duplicates sit at 0.10–0.39; hard negatives at 0.41–0.95.

---

## Milestone 0 — Setup

**T0.1 Project tooling and pinned harness**
Depends on: none
Owns: `pyproject.toml`, `uv.lock`, `.gitignore`, `tests/__init__.py`, `tests/test_setup.py`

- Create `pyproject.toml`: project `minhash-optimizations`, `requires-python = ">=3.13"`,
  no runtime dependencies except `spartacus @ git+https://github.com/sahiljoshi515/Spartacus@711db625b3513a34c6521010ea64a35635825b5a`;
  dev group `pytest`, `ruff`, `pyright`, `matplotlib`.
- Ruff: line length 100, exclude `assignment2/datasets`. Pyright: basic mode, include
  `assignment2` and `tests`, exclude `assignment2/datasets`. Pytest: register marker `live`.
- `.gitignore`: add `.venv/`, `.scratch/`, `runs/`, `.ruff_cache/`, `.pytest_cache/`. Keep
  existing lines.
- `tests/test_setup.py`: asserts `import spartacus` works, `Harness` accepts `extra_tools`,
  and the provided suite still passes
  (`python -m unittest discover -s assignment2/datasets/tests -t .` run as a subprocess).
- Acceptance: `uv sync` succeeds; definition of done passes.

## Milestone 1 — MinHash and LSH

**T1.1 minhash.py: shingles, signatures, LSH index**
Depends on: T0.1
Owns: `assignment2/minhash.py`, `tests/test_minhash.py`

Public API (frozen contract for later tasks):

```python
NUM_HASHES = 128; SHINGLE_SIZE = 3; SEED = 480
def tokens(text: str, mask_numbers: bool = False) -> list[str]
def shingles(text: str, k: int = 3, mask_numbers: bool = False) -> frozenset[str]
def signature(shingle_set) -> tuple[int, ...]            # length 128
def estimate(sig_a, sig_b) -> float                      # fraction of equal components
def jaccard(set_a, set_b) -> float                       # exact, for final decisions
class LSHIndex:
    def __init__(self, bands: int = 64, rows: int = 2)   # bands * rows == 128
    def add(self, key, sig) -> None
    def query(self, sig) -> list[tuple[key, float]]      # candidates, best estimate first
```

- Tokens: lower-case runs of `[a-z0-9]+`. With `mask_numbers=True`, every digit run becomes
  `0`, and a token made only of hex digits that contains a digit becomes `0` (this is the
  content-layer normalisation described in the dataset READMEs).
- A text with fewer than 3 tokens yields one shingle of the joined tokens (never an empty
  set for non-empty text). Empty set: signature of all `2**61 - 1`; `estimate` of two empty
  signatures is 1.0.
- Signature: base hash of each shingle from `hashlib.blake2b(digest_size=8)`, then 128
  universal hashes `(a*x + b) mod (2**61 - 1)` with `a, b` drawn once from
  `random.Random(SEED)`; component `i` is the minimum over the set.
- LSH: split the signature into `bands` bands of `rows`; bucket key is `(band_index, band
  tuple)`. `query` returns the union of bucket members with their estimated Jaccard. The
  default 64×2 is chosen because true duplicates can be as low as Jaccard 0.2; document
  the S-curve `1 - (1 - s**rows)**bands` in the docstring.
- Tests: determinism across processes (run a subprocess and compare); estimator within
  0.12 of exact Jaccard on 200 random text pairs built from `tickets/env/history.jsonl`
  bodies; identical sets give 1.0; LSH recall of at least 0.95 for pairs with exact Jaccard
  at least 0.3 on that history; `bands * rows != 128` raises.

## Milestone 2 — Task-level reuse

**T2.1 policy.py: reuse engine and the corpus rule**
Depends on: T1.1
Owns: `assignment2/policy.py`, `tests/test_policy.py`

Public API (frozen):

```python
@dataclass
class Decision: reuse: bool; answer: dict | None; source_id: str | None; similarity: float; reason: str
class ReusePolicy:
    def __init__(self, dataset: str, history: list[dict], threshold: float | None = None)
    def lookup(self, task: dict) -> Decision
    def add_verified(self, task: dict, answer: dict) -> None   # call only after verify passed
```

Design:

- A dataset is described by a small `Rule`: `key(record) -> tuple | None` (the validation
  fields after normalisation; `None` means "cannot validate, never reuse"), `text(record)
  -> str` (what gets shingled), `answer(record) -> dict` (verified answer from a history
  record), `key_sufficient: bool`, and a default `threshold`.
- `lookup`: MinHash the task text, query the LSH index, keep candidates whose key equals
  the task's key, compute exact Jaccard on stored shingle sets for the survivors, pick the
  best, reuse only if it is at least the threshold. MinHash/LSH does retrieval; the
  validator and the exact check make the decision. Record the reason in every `Decision`
  (`no-candidate`, `key-mismatch`, `below-threshold`, `reused`).
- For key-sufficient rules, `text(record)` is a canonical rendering of the key itself
  (for example `scenario flt 1646 kind param_drift target none`), so a true duplicate has
  similarity 1.0 whatever its wording and the threshold is 1.0. This is how paraphrases
  (raw Jaccard near 0.2) are recovered safely.
- Corpus rule (hosts, configs, code, threads, revisions, logs): key is `(scenario, kind,
  target)` with scenario normalised to alphanumerics upper-cased, kind lower-cased, target
  lower-cased alphanumerics or `""` for null. Key-sufficient. Answer is `record["answer"]`.
- Unknown dataset names fall back to: corpus rule if the record has `scenario` and `kind`;
  otherwise a generic rule (key = every non-prose scalar field except ids and dates,
  text = the longest string fields, threshold 0.9, not key-sufficient).
- Calibration guard, computed from history only: for rules that are not key-sufficient,
  find the highest exact Jaccard among history pairs with equal keys and different
  answers; the effective threshold is `max(default, that + 0.08)`. Explain in the
  docstring that history twins are published hard negatives, so this needs no hidden data.
- `add_verified` indexes a solved task with its answer; ids of task-sourced entries are
  the `tid`.
- Tests: corpus duplicates with different wording are reused; same wording with another
  scenario is not; `add_verified` makes a later duplicate of a task reusable; an
  unparseable key never reuses; a static test greps the three modules for `hidden` and
  for imports from `assignment2.datasets` and fails if either appears.

**T2.2 policy.py: validators for tickets, bugs, docs, citations**
Depends on: T2.1
Owns: `assignment2/policy.py` (record rules only), `tests/test_policy_records.py`

Read each dataset's `README.md` and the Validation section of its `env/INSTRUCTIONS.md`
first; the rules below summarise them.

- **tickets** — key `(product lower, error_code as "E" + digits, platform lower)`. Not
  sufficient: the cue lives in the body. Text = `subject + body`. Default threshold 0.60
  (cue-flipped twins sit near 0.5 and reach 0.53; edited duplicates start at 0.65).
  Paraphrases are deliberately not reused here; the report explains why.
- **bugs** — key `(exception without module prefix, top frame normalised so
  `lattice.net.http.fetch` equals `lattice/net/http.py::fetch` with no line numbers,
  version series "major.minor")`. Not sufficient. Text = `title + body + stacktrace`.
  Default threshold 0.27 (same-key different-cue pairs reach 0.24; paraphrases start at
  0.29); the calibration guard from T2.1 may raise it.
- **docs** — key `(identifier upper-cased, status class)`. Identifier regex
  `\b(CHG|INC|POL)-\d{3,4}\b|\bREL-\d+\.\d+\b` on the title then the body. Status class
  from the stems and synonyms listed in `docs/env/INSTRUCTIONS.md`, scanned in the order
  approved, rejected, request, resolved, open, final, draft; release notes have class
  `release`. If the family needs a status and none is found, key is `None`.
  Key-sufficient. Answer from a history record is `{"category": rec["category"],
  "duplicate_of": rec["hid"]}`; from a verified task it is that task's answer unchanged.
- **citations** — key is the five normalised graded values from the structured `citation`
  object, following the field rules in `citations/env/INSTRUCTIONS.md`: DOI lower-cased
  without resolver prefix (empty when absent), title as alphanumeric tokens, authors as
  ordered `(surname, first initial)` pairs handling `First Last`, `F. Last`, `Last,First`
  and a trailing `et al.` marker, venue through the published abbreviation list, year as
  int. If any author cannot be parsed, key is `None`. Key-sufficient. Answer is
  `rec["verdict"]`.
- Tests, using only `env/` files: every history pair with equal keys under a
  key-sufficient rule has equal answers (docs: equal category); known spellings normalise
  together (`E-1042` / `e1042`, the two frame spellings, `chg-4412` / `CHG-4412`, DOI with
  and without `https://doi.org/`); a status-flipped docs twin and a one-year-off citation
  get different keys.

**T2.3 Offline policy evaluation and threshold sweep**
Depends on: T2.2
Owns: `assignment2/eval_offline.py` (policy part), `tests/test_eval_offline.py`,
`results/offline/policy_*.csv`

- `python -m assignment2.eval_offline policy [--datasets …]` replays each dataset's
  incoming stream in `seq` order with no model. A reused answer is graded with
  `verify.grade`. A non-reused task is not indexed, because no agent runs here to produce
  a verified answer; reused tasks that pass are indexed. Reuse counts are therefore a
  lower bound on the live run. Say so in a comment line at the top of each CSV.
- Output `results/offline/policy_summary.csv`: per dataset, tasks, reused, reused-correct,
  reused-wrong, reuse rate.
- Output `results/offline/policy_sweep.csv`: for thresholds 0.05 to 1.00 in steps of 0.05
  and three variants — `similarity-only` (raw text, no validator), `validator+similarity`
  (raw text plus key check), and `final` (the shipped rules) — the reused count and
  wrong-reuse count per dataset. This feeds the "impact of threshold" plot and report
  questions 2 and 3.
- Acceptance: with shipped defaults, reused-wrong is 0 on all ten datasets. If it is not,
  fix the rule or raise the threshold in `policy.py` (this task may edit thresholds only)
  and note it in the ledger. Report reuse rate per dataset in the ledger.

## Milestone 3 — Content-level reuse

**T3.1 content.py: fold near-duplicate tool outputs into exact diffs**
Depends on: T1.1
Owns: `assignment2/content.py`, `tests/test_content.py`

Public API (frozen):

```python
class ContentReuser:                      # one instance per agent trajectory
    def __init__(self, sim_threshold: float = 0.5, max_ratio: float = 0.7, min_lines: int = 12)
    def process(self, label: str, output: str) -> str
    stats: dict   # outputs_seen, folded, exact_repeats, chars_in, chars_out, seconds
def wrap_tools(tools: list, reuser: ContentReuser) -> list   # read_file, bash, grep wrapped
def reconstruct(reference: str, folded: str) -> str          # inverse of a fold, for tests
```

Algorithm for `process`:

1. Outputs shorter than `min_lines` lines, or starting with `ERROR`/`BLOCKED`, pass through.
2. Strip `read_file` line-number prefixes (`^\d+\t`) to get content lines.
3. Exact repeat of an earlier output (hash of content lines): return one line,
   `[reuse] <label>: identical to <earlier label>, shown in full earlier.`
4. Otherwise MinHash the number-masked shingles (`mask_numbers=True`) and query an
   `LSHIndex(bands=32, rows=4)` of earlier outputs. Only outputs that were passed through
   in full are indexed, so a reference is always text the model has really seen.
5. For the best candidate at or above `sim_threshold`, compute an exact line diff with
   `difflib.SequenceMatcher(autojunk=False)` on the raw, unmasked lines. Masking is used
   only to find candidates, never to decide what is shown.
6. Render the fold:
   ```
   [reuse] <label> repeats <reference label> (shown in full earlier). It is that text with exactly these differences:
   <n>\t<new or changed line, with its line number in this file>
   - <reference line number>\t<line present in the reference and absent here>
   [reuse] every other line is identical to <reference label>. <N> lines total.
   ```
   Changed and added lines are shown complete, so every number, identifier and
   configuration value that differs is visible verbatim. Deleted lines are shown with
   their text (a missing mount or missing key is an answer).
7. If `len(fold) > max_ratio * len(output)`, return the original output unchanged and
   index it as a new reference. This is what makes `logs` decline: every line differs in
   its exact text.
8. Accumulate `stats`, including time spent, with `time.perf_counter`.

`wrap_tools` returns new `Tool` objects with the same `name` and `spec` and a `run` that
calls the original and passes the string through `process`; the label is the tool name
plus its main argument (`read_file inventory/web-02.txt`). Other tools are not wrapped.

Tests: `reconstruct(reference, fold) == original` for every ordered pair of files in one
scenario each of hosts, configs and revisions (lossless by construction); folding
`hosts` file 2 against file 1 is under 35 % of its length; two `logs` files return the
original unchanged; an exact repeat folds to one line; short and error outputs pass
through; every digit run present in a changed line of the original appears in the fold.

**T3.2 Offline content evaluation**
Depends on: T3.1
Owns: `assignment2/eval_offline.py` (content part), `results/offline/content_*.csv`

- `python -m assignment2.eval_offline content` simulates, for every scenario of every
  corpus dataset, an agent that reads each file once in sorted order through a fresh
  `ContentReuser`. No model, no hidden data.
- Output `results/offline/content_summary.csv`: per dataset, files, folded, exact repeats,
  chars in, chars out, saving %, mean processing milliseconds per output.
- Output `results/offline/content_sweep.csv`: the same saving for `sim_threshold` in
  {0.3, 0.5, 0.7, 0.9} and `max_ratio` in {0.5, 0.7, 0.9}.
- Acceptance: saving is at least 40 % on hosts and at least 25 % on configs and
  revisions; saving on logs is under 5 %; round-trip holds for every fold produced
  (assert inside the script). This task may tune the three constructor defaults in
  `content.py`; record final values in the ledger.

## Milestone 4 — Runner

**T4.1 run_experiments.py: four configurations, metrics, resume**
Depends on: T2.2, T3.1
Owns: `assignment2/run_experiments.py`, `tests/test_runner.py`

CLI: `python -m assignment2.run_experiments --config {baseline,task,content,both}
--datasets tickets,bugs,… [--model gemini-3.5-flash-lite] [--out results/raw]
[--workers 4] [--limit N] [--max-turns 40]`.

- One stream per dataset; streams run in a thread pool of `--workers`; tasks inside a
  stream run strictly in `seq` order.
- Per task: build `runs/<config>/<dataset>/<tid>/` fresh (see 0.6 for its contents), then
  1. `task`/`both`: `policy.lookup(task)`. On reuse, write `answer.json` from the decision
     and skip the agent.
  2. Otherwise run `Harness(workdir, model=…, extra_tools=…, on_event=…, max_turns=…,
     enable_subagents=False, persist=False).run(PROMPT)` where `PROMPT` is one constant:
     `"Read INSTRUCTIONS.md and complete the task in task.json. Write your answer to answer.json."`
     `content`/`both`: `extra_tools = wrap_tools(core_tools(workdir), ContentReuser())`.
  3. Grade `answer.json` with the dataset's `verify.grade` (missing or invalid file fails).
  4. `task`/`both`: if it passed, `policy.add_verified(task, answer)`. A wrong reuse is
     recorded as a failure and is never retried with the agent (that would use the
     verifier as an oracle).
- Append one JSON line per task to `<out>/<config>/<dataset>.jsonl`: `dataset, config,
  tid, seq, passed, reused, reuse_source, similarity, model_requests, tool_calls,
  input_tokens, output_tokens, wall_s, policy_s, content_s, content_chars_in,
  content_chars_out, folds, error`. `wall_s` covers lookup, agent, and content processing;
  grading time is excluded. Also save the transcript to
  `runs/<config>/<dataset>/<tid>.transcript.jsonl`, outside the agent's workdir.
- Resume: tasks already present without `error` are skipped; for `task`/`both`, replay
  their `add_verified` from the saved answers so the index is rebuilt. An exception from
  the provider that is not a rate limit is caught, recorded in `error`, and the stream
  continues.
- Rate limits: Spartacus already retries HTTP 429/5xx five times (about 30 s in total)
  and then raises `RuntimeError("HTTP 429 from …")`. Treat a message containing
  `HTTP 429`, `RESOURCE_EXHAUSTED` or `quota` as a rate limit: write no result line,
  discard the partial workdir, sleep (60 s, doubling, capped at 15 min) and retry the
  same task, so `seq` order is never broken. All streams share one pause: when one
  stream is rate-limited, the others wait before starting their next task. After 6
  consecutive rate-limited attempts on one task, stop every stream cleanly, print the
  exact command to resume, and exit with code 75. Time spent sleeping is excluded from
  `wall_s`; a task's metrics come only from its successful attempt.
- `--min-interval SECONDS` (default 0) spaces task starts across all streams, as a
  simple throttle for low quota tiers.
- Tests (not live): monkeypatch `spartacus.provider.complete` with a scripted fake that
  reads a file then writes `answer.json`; assert the workdir contents for a record and a
  corpus dataset, metric counts, the JSONL schema, resume behaviour, that `task` config
  skips the agent on a duplicate, and that `content` config feeds a `[reuse]` result to
  the model on a second near-identical read. Also, with `time.sleep` patched: a fake
  raising `HTTP 429` twice is retried on the same task with no result line written; six
  in a row exit with code 75, and a later run resumes from that same task.

**T4.2 Live smoke test**
Depends on: T4.1
Owns: `tests/test_live_smoke.py`, `results/smoke/`

- Needs the API key (see 0.5). Run `--limit 3` on `tickets` and `hosts` in all four
  configs into `results/smoke/`. This is a wiring check, not a pilot.
- Acceptance: every line has non-zero `model_requests` and `input_tokens` unless `reused`;
  no `error` fields; at least one baseline task passes per dataset. If baseline accuracy
  is 0 on both, stop and report `failed` with two transcripts' worth of diagnosis.
- Write the measured mean input tokens and seconds per baseline task in the ledger, with
  an extrapolated total for the full run (8 datasets, 4 configs, 420 tasks per config).

## Milestone 5 — Experiments and analysis

Dataset list for all four tasks:
`tickets,bugs,docs,citations,hosts,configs,revisions,logs`. Each task runs the runner in
the background (see 0.5), re-runs it until no line has an `error`, commits the JSONL
files, and writes accuracy and totals per dataset in the ledger. If more than 5 % of
tasks still error after three passes, report `failed`. Exit code 75 means the quota is
exhausted, not that the run failed: commit the partial JSONL files, write the resume
command and the number of tasks left in the ledger, and report `blocked` with reason
"rate limit; re-run this task to resume". Re-running the task continues where it stopped.

**T5.1 Full run: baseline**
Depends on: T4.2
Owns: `results/raw/baseline/`

**T5.2 Full run: task-level reuse only**
Depends on: T4.2
Owns: `results/raw/task/`

**T5.3 Full run: content-level reuse only**
Depends on: T4.2
Owns: `results/raw/content/`

**T5.4 Full run: both**
Depends on: T4.2
Owns: `results/raw/both/`

**T5.5 analyze.py: tables and plots**
Depends on: T2.3, T3.2, T5.1, T5.2, T5.3, T5.4
Owns: `assignment2/analyze.py`, `tests/test_analyze.py`, `results/summary.csv`,
`results/figures/`

`python -m assignment2.analyze` reads `results/raw` and `results/offline` and writes:

- `results/summary.csv`: per dataset and config — tasks, accuracy, reuse rate, wrong
  reuses, total and mean model requests, tool calls, input tokens, wall seconds, policy
  seconds, content seconds — and the percentage change of each against baseline.
- Figures (matplotlib, one message each, direct labels, same config colours everywhere):
  1. `efficiency_vs_correctness.png` — input-token saving % against accuracy change, one
     point per dataset and config.
  2. `threshold_impact.png` — from `policy_sweep.csv`: reused and wrong-reuse counts
     against threshold for the three variants, small multiples for tickets, bugs, docs,
     citations.
  3. `across_datasets.png` — input tokens per task by config, grouped by dataset.
  4. `overhead_vs_savings.png` — MinHash seconds (policy + content) against wall seconds
     saved, per dataset, log scale.
  5. `content_savings.png` — offline and live fold savings per corpus dataset, with logs
     as the control.
- Tests run the script on a tiny synthetic `results/raw` fixture and check the CSV maths.

**How T5.1–T5.4 actually run (2026-11-12).** The Gemini free tier allows 500 requests per
day per project; the full set (420 tasks x 4 configs, about 12.5 requests per task) would need
about 36 quota days against 22 before the deadline. So the runs are a fixed subset, the same
tasks for every config, driven by `assignment2/nightly.py` from a daily cloud routine on the
private repo (branch `t5-runs`): first 15, then first 30 tasks per dataset; on a MinHash miss,
task and both take baseline's and content's measured run of that task (`--miss-from`).
The report must state all of this (T6.1).

**T5.6 Extra stages: content/both on all 8 datasets, and a noise floor**
Depends on: T5.0 (nightly driver)
Owns: `assignment2/nightly.py`, its tests

- After both rounds, run content then both on the record datasets (tickets, bugs, docs,
  citations), round 1 then round 2, so all four configs cover all 8 datasets, as the
  assignment text asks.
- Then run baseline a second time on round 1 of the file datasets into
  `results/raw/repeat/baseline/`. Baseline against baseline measures the model's run-to-run
  noise, the yardstick for content and both, whose live differences are small.
- Expected finish: about 2026-11-28 at 450 requests per night.

**T5.7 analyze.py: subset, borrowed runs and the noise floor**
Depends on: T5.5, T5.6
Owns: `assignment2/analyze.py`, `tests/test_analyze.py`, `results/summary.csv`,
`results/figures/`

- Report per round (first 15, first 30) and say which tasks each row covers.
- Count `miss_from` rows per config, and keep them out of any "fresh agent run" claim.
- Read `results/raw/repeat/`: per dataset, the baseline-against-baseline change in input
  tokens, requests and wall time. Show it as a band (or column) next to the content and
  both changes, so any change inside the noise is labelled as noise.
- Live against offline content saving per file dataset (figure 5 already plans it).

**T5.8 Watch the nightly runs until `results/raw/nightly.done` exists**
Depends on: T5.6
Owns: nothing (checks only)

- Each day, pull `t5-runs` from the `private` remote and check the log: exit 76 is normal,
  exit 75 means the quota failed early, and any `error` lines must be re-run.
- If the run misses two nights, or the forecast passes 2026-11-29, cut scope in this order:
  the repeat baseline, then round 2 of content/both on the record datasets.
- **Data freeze: 2026-11-29.** After that, use whatever is finished; the rounds are nested,
  so round 1 alone is complete. Then disable the routine (trig_01BGy8w4Hv7D85kLDn6mFrWd).

## Milestone 6 — Report

**T6.1 Report and reproduction instructions**
Depends on: T5.5
Owns: `report/REPORT.md`, `README.md` (append one "Reproducing our results" section only)

`report/REPORT.md`, about four pages, every number taken from `results/`:

1. Setup: the 8 datasets and why `code` and `threads` were left out, model, fixed prompt,
   harness settings, seed, the temperature caveat.
2. Methodology: MinHash and LSH parameters; the reuse policy (retrieve with LSH, validate
   fields, decide on exact Jaccard, calibrate from history twins, index only verified
   answers, no agent fallback after a wrong reuse); the content layer (masked MinHash to
   find candidates, exact unmasked diff to show, savings rule, references only to text
   shown in full).
3. Results: the summary table and the five figures.
4. The six questions from the assignment, each answered with numbers and one concrete
   example drawn from `env/` files and the result logs (for question 2, a docs
   status-flipped twin at Jaccard near 0.9; for question 4, hosts against logs).
5. Exact commands: `uv sync`, key setup, the four `run_experiments` commands, the two
   `eval_offline` commands, `analyze`.
6. Limitations and one improvement.

Acceptance: every figure referenced exists; every command in section 5 is copy-pasted
from a command that was actually run; no claim without a number from `results/`.

**T6.2 Final reproducibility check**
Depends on: T6.1
Owns: no source files (fixes go to the owning task's files only if trivial; otherwise report)

- Fresh clone into a temp directory, `uv sync`, definition of done, both `eval_offline`
  commands, `analyze`; confirm regenerated offline CSVs and figures match the committed
  ones.
- Confirm constraint checks: `git diff main --stat -- assignment2/datasets` is empty; the
  three modules contain no `hidden` and no dataset imports; line counts are within 0.3.6.
- List anything that does not reproduce, with the command and the difference.

**T6.3 Bring the experiment code into the submission branch**
Depends on: T5.6
Owns: `README.md` ("Reproducing our results" section), `report/REPORT.md` section 10 only

- `main` and `t6.1-report-draft` are ancestors of `t5-runs`, so the submission branch is
  `t6-submission`, cut from `t5-runs`. Later data commits on `t5-runs` touch only
  `results/raw/` and merge into it without conflicts (T6.4b).
- README and report section 10 list the exact commands, copied from the code's real flags:
  the four `run_experiments` commands with `--limit 30`, `--miss-from baseline` for task and
  `--miss-from content` for both, the pacing flags, the repeat baseline (`--out
  results/raw/repeat --runs runs/repeat`), and `python -m assignment2.nightly` (or
  `scripts/nightly.sh`) as the way to stay under the free-tier quota.
- Do not touch `results/raw/` (the nightly routine owns it).

**T6.4a Report: fixed content that needs no more live data**
Depends on: T6.3
Owns: `report/REPORT.md`

- Name the 8 datasets and why `code` and `threads` were left out (check the draft).
- Section "Experimental setup" (or the closest one): the subset (first 15, then first 30
  tasks per dataset; the same tasks for every config), why (free tier: 500 requests per day
  per project; measured 12.46 requests per task; the full 420 tasks x 4 configs needs about
  17,900 requests, about 36 quota days, against 22 before the deadline), and how it ran
  (`nightly.py`, 450 requests per night, 7 s spacing).
- State that on a MinHash miss, task and both take baseline's and content's measured run
  of the same task (`miss_from` in the records), why this is fair (on a miss the code path
  is identical), and what it changes (accuracy differences come only from reuse).
- State the repeat baseline (60 tasks) as the run-to-run noise yardstick; results Pending.
- Q6: thresholds and validation rules were tuned offline on the provided tasks; the
  held-out tasks are the real test of generalisation.
- Q4: keep the offline numbers and add the reason live savings are expected to be lower
  (the offline simulation reads every scenario file; the live agent makes about 10 tool
  calls per task, and a fresh conversation per task means nothing can be folded across
  tasks). Leave the live numbers Pending.
- Mark every number that still needs live data as *Pending*, as the draft does. No number
  may come from anywhere but a committed file or this plan.

**T6.4b Report: results and answers from the finished runs**
Depends on: T5.7, T6.4a
Owns: `report/REPORT.md`, `report/REPORT.pdf`

- Merge `t5-runs` into `t6-submission` after the data freeze (T5.8), run T5.7's analysis.
- Fill every *Pending*: summary table, headline, figures, Q1, Q2, Q4 (offline 56–58 % vs
  live; round 1 live: 5.4 % characters saved), Q5, the overhead bullet, and the noise floor.
- Build the PDF (`pandoc report/REPORT.md -o report/REPORT.pdf --pdf-engine=xelatex
  --resource-path=report`) and check that every figure renders.

**T6.5 Submit**
Depends on: T6.2, T6.4b
Owns: nothing

- The solution lives only in the private repo. Before 2026-12-04, either push the final
  `main` to the public fork or give the graders access to the private repo, and confirm
  the link opens for someone not logged in as the author.
- Fresh-clone check (T6.2) runs against exactly the commit being submitted.
- Submit the repository link and `report/REPORT.pdf` by 2026-12-04.
- Optional, for the author: email the instructor that the free tier forced a fixed task
  subset, with the numbers from T6.4a.
