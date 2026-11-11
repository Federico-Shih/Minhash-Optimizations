#!/usr/bin/env bash
# One quota day of live runs (assignment2.nightly), then commit the raw results.
# Runs locally (launchd) or in a cloud routine, at 02:10 US Central, just after the Gemini free-tier reset (00:00 PT).
set -u
cd "$(dirname "$0")/.." || exit 1
mkdir -p runs results/raw
log=results/raw/nightly.log  # committed: the progress record, locally and in the cloud
done_marker=results/raw/nightly.done
lock=runs/nightly.lock
if ! mkdir "$lock" 2>/dev/null; then
  echo "$(date '+%F %T') another run holds $lock; skipping" >> "$log"
  exit 0
fi
trap 'rmdir "$lock"' EXIT
if [[ -e "$done_marker" ]]; then
  echo "$(date '+%F %T') all stages already done" >> "$log"
  exit 0
fi
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
keep_awake=()
command -v caffeinate >/dev/null && keep_awake=(caffeinate -i)  # macOS only
"${keep_awake[@]}" uv run python -u -m assignment2.nightly --max-requests 450 --request-interval 7 \
  >> "$log" 2>&1
code=$?
echo "$(date '+%F %T') exit $code" >> "$log"
[[ $code -eq 0 ]] && touch "$done_marker"
git add results/raw >/dev/null 2>&1
git commit -q -m "data: nightly live results $(date +%F) (exit $code)" -- results/raw >/dev/null 2>&1
exit 0
