#!/bin/bash
# LoRA step by step: a small Qwen learns from the work of the big one. Run on the PC, from the
# agents folder. What and why: lora/README.md
#
#   bash lora.sh exam                 the small Qwen (4B) takes the exam WITHOUT training: 49 claims, about
#                                     an hour. The first time it downloads the model (4.5 GB)
#   bash lora.sh exam 2B              the same with the 2B
#   bash lora.sh exam ~/x/tuned.gguf  the same with any other model file, for example the trained one
#
# Stop the big Qwen first (Ctrl+C in its window), the two do not fit on the card together. This script
# starts the small one, and stops it at the end or when you press Ctrl+C. Sets that are finished are saved.
cd "$(dirname "$0")" || exit 1
[ -f ~/.venvs/agents/bin/activate ] && source ~/.venvs/agents/bin/activate
mkdir -p runs
exec > >(tee -ia "runs/lora_$(date +%Y%m%d-%H%M).log") 2>&1
SERVER=""
bye() { [ -n "$SERVER" ] && kill -- "-$SERVER" 2>/dev/null; [ -n "$AWAKE" ] && kill "$AWAKE" 2>/dev/null; SERVER=""; AWAKE=""; }
trap bye EXIT
trap 'echo; echo "Stopped."; exit 130' INT TERM
if command -v systemd-inhibit >/dev/null; then
  systemd-inhibit --what=idle:sleep --who=agents --why="agents at work" sleep infinity &
  AWAKE=$!
fi
step() { echo; echo "== $(date +%H:%M)  $*"; "$@"; }

# starts the model file $1, or uses it if it already runs
serve() {
  local now; now="$(python lora/server.py)"
  if [ -n "$now" ] && [ "$(basename "$now")" != "$(basename "$1")" ]; then
    echo "Another model is running: $(basename "$now")"
    echo "Stop it first: Ctrl+C in its window. Then start this again."
    exit 1
  fi
  [ -n "$now" ] && { echo "It is already running."; return; }
  MODEL="$1" setsid bash servers/pc/start_small.sh > runs/small_server.log 2>&1 &
  SERVER=$!
  echo "Loading $(basename "$1") ..."
  python lora/server.py --wait 240 || { echo "The model did not start. The end of runs/small_server.log:"; tail -25 runs/small_server.log; exit 1; }
}

case "$1" in
  exam)
    shift
    WHO=4B
    case "$1" in ""|--*) ;; *) WHO="$1"; shift ;; esac
    if [ -f "$WHO" ]; then FILE="$(realpath "$WHO")"; NAME="$(basename "$WHO" .gguf)"
    else
      SIZE="$WHO" GET=1 bash servers/pc/start_small.sh || exit 1
      FILE="${SMALL_DIR:-$HOME/LLMs/models/small}/Qwen3.5-$WHO-Q8_0.gguf"; NAME="$WHO"
    fi
    serve "$FILE"
    step python machine.py
    for S in "hypotheses_v2 60" "movement_v1 120" "fractals_v1 60"; do
      set -- "$@"                                      # what follows the model goes to run_eval.py
      step python evals/run_eval.py --set "evals/${S% *}.json" --jobs 4 --timeout 900 --tag "small_$NAME" "$@" \
        -- --script-threads 4 --no-review --timeout "${S#* }"
    done
    bye
    step python tools/export_runs.py --write
    step python lora/exam.py
    ;;
  *) sed -n '2,13p' "$0" | cut -c3-; exit 1 ;;
esac
echo "== $(date +%H:%M)  done. Save it in git:"
echo "git add results && git commit -m 'LoRA: exam of $NAME' && git pull --rebase && git push"
