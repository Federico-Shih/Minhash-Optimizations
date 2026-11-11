#!/bin/zsh
# One quota day of live runs (assignment2.nightly), then commit the raw results.
# Meant for launchd at 02:10 local time, just after the Gemini free-tier reset (00:00 PT).
set -u
cd "$(dirname "$0")/.." || exit 1
mkdir -p runs
lock=runs/nightly.lock
if ! mkdir "$lock" 2>/dev/null; then
  echo "$(date '+%F %T') another run holds $lock; skipping" >> runs/nightly.log
  exit 0
fi
trap 'rmdir "$lock"' EXIT
if [[ -e runs/nightly.done ]]; then
  echo "$(date '+%F %T') all stages already done" >> runs/nightly.log
  exit 0
fi
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/bin:/bin"
caffeinate -i uv run python -u -m assignment2.nightly --max-requests 450 --request-interval 7 \
  >> runs/nightly.log 2>&1
code=$?
echo "$(date '+%F %T') exit $code" >> runs/nightly.log
[[ $code -eq 0 ]] && touch runs/nightly.done
git add results/raw >/dev/null 2>&1
git commit -q -m "data: nightly live results $(date +%F) (exit $code)" -- results/raw >/dev/null 2>&1
exit 0
