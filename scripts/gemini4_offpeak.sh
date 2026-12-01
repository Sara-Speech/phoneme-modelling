#!/usr/bin/env bash
# Run the Gemini 4 listeners (gemini_4_neon_listener, gemini_4_carbon_listener) only during off-peak hours, when
# Vertex AI's shared capacity rejects fewer requests. Repeats `--mode eval` for just those listeners until every clip
# has an answer: answers are cached in data/llm_listener_cache/, so each pass only sends the clips that failed before.
#
# Usage (from the repo root; leave it running, e.g. in tmux or with nohup):
#   scripts/gemini4_offpeak.sh
#   nohup scripts/gemini4_offpeak.sh > data/gemini4_offpeak.log 2>&1 &
#
# Settings (environment variables):
#   WINDOW_START=23 WINDOW_END=7   off-peak hours, in TZ's local time; the window may cross midnight
#   TZ=America/Los_Angeles         time zone for the window (Google's load follows US business hours)
#   WEEKENDS=1                     also run all day Saturday and Sunday (0 to turn off)
#   PAUSE_SECONDS=900              wait between passes that still left clips unanswered
#   CHECK_SECONDS=300              how often to check whether the window has opened
#   BASE_CONFIG=config/default.json
#
# It writes data/gemini4_results.csv and data/gemini4_summary.csv (the same files as the README example), so the
# main data/evaluation_results.csv is untouched. A pass still running when the window closes is stopped; its finished
# answers are already cached. Keeps the Mac awake with caffeinate (closing the lid still sleeps it).
set -euo pipefail

cd "$(dirname "$0")/.."

WINDOW_START=${WINDOW_START:-23}
WINDOW_END=${WINDOW_END:-7}
export TZ=${TZ:-America/Los_Angeles}
WEEKENDS=${WEEKENDS:-1}
PAUSE_SECONDS=${PAUSE_SECONDS:-900}
CHECK_SECONDS=${CHECK_SECONDS:-300}
BASE_CONFIG=${BASE_CONFIG:-config/default.json}

EVALUATORS=(gemini_4_neon_listener gemini_4_carbon_listener)
CONFIG=data/gemini4_config.json
RESULTS=data/gemini4_results.csv
SUMMARY=data/gemini4_summary.csv
export PYTHONPATH="$PWD/src"  # see Makefile: the .venv .pth file gets hidden on this synced folder

# Keep the machine awake for the whole job.
if [[ -z "${GEMINI4_CAFFEINATED:-}" ]] && command -v caffeinate > /dev/null; then
    export GEMINI4_CAFFEINATED=1
    exec caffeinate -i "$0" "$@"
fi

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] $*"; }

in_window() {
    local hour day
    hour=$((10#$(date +%H)))
    day=$(date +%u)  # 6 = Saturday, 7 = Sunday
    if [[ "$WEEKENDS" == 1 && ( "$day" == 6 || "$day" == 7 ) ]]; then
        return 0
    fi
    if (( WINDOW_START <= WINDOW_END )); then
        (( hour >= WINDOW_START && hour < WINDOW_END ))
    else
        (( hour >= WINDOW_START || hour < WINDOW_END ))
    fi
}

# The base config may not list the Gemini 4 listeners (they were taken out of config/default.json), so add them.
uv run python - "$BASE_CONFIG" "$CONFIG" <<'EOF'
import json, sys
base, out = sys.argv[1], sys.argv[2]
config = json.load(open(base))
listeners = config.setdefault("evaluator_configs", {})
for name, model in [("gemini_4_neon_listener", "gemini-4-neon"), ("gemini_4_carbon_listener", "gemini-4-carbon")]:
    listeners.setdefault(name, {"model": model, "location": "global", "max_concurrent_requests": 1})
json.dump(config, open(out, "w"), indent=4)
EOF
log "config: $CONFIG (from $BASE_CONFIG); window ${WINDOW_START}:00-${WINDOW_END}:00 $TZ, weekends=$WEEKENDS"

pass=0
while true; do
    if ! in_window; then
        log "outside the off-peak window; checking again in ${CHECK_SECONDS}s"
        sleep "$CHECK_SECONDS"
        continue
    fi

    pass=$((pass + 1))
    pass_log=$(mktemp -t gemini4_pass)
    log "pass $pass: starting"
    uv run python src/phoneme_modelling/generate_synthetic_audio.py --mode eval \
        --config_path "$CONFIG" \
        --evaluators "${EVALUATORS[@]}" \
        --evaluation_output_path "$RESULTS" \
        --evaluation_summary_path "$SUMMARY" \
        > >(tee "$pass_log") 2>&1 &
    pid=$!

    # Stop the pass if the window closes before it finishes.
    stopped=0
    while kill -0 "$pid" 2> /dev/null; do
        if ! in_window; then
            log "pass $pass: window closed, stopping (answers so far are cached)"
            kill -INT "$pid" 2> /dev/null || true
            sleep 10
            kill "$pid" 2> /dev/null || true
            stopped=1
            break
        fi
        sleep 30
    done
    status=0
    wait "$pid" || status=$?

    if (( stopped )); then
        rm -f "$pass_log"
        continue
    fi

    gave_up=$(grep -c "gave up after" "$pass_log" || true)
    rm -f "$pass_log"
    if (( status == 0 && gave_up == 0 )); then
        log "pass $pass: every clip answered; results in $RESULTS and $SUMMARY"
        exit 0
    fi
    log "pass $pass: exit status $status, $gave_up clip(s) unanswered; next pass in ${PAUSE_SECONDS}s"
    sleep "$PAUSE_SECONDS"
done
