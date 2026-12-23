#!/bin/bash
# LoRA step by step: a small Qwen learns from the work of the big one. Run on the PC, from the
# agents folder. What and why: lora/README.md
#
#   bash lora.sh exam                 1. the small Qwen (4B) takes the exam WITHOUT training: 49 claims, about
#                                     an hour. The first time it downloads the model (4.5 GB)
#   bash lora.sh examples             2. the big Qwen solves training claims for 2 hours; start it again to go
#   bash lora.sh examples 1           on where it stopped (here: for 1 hour)
#   bash lora.sh train                3. the small one learns from them, 1 to 3 hours. The first time it downloads
#                                     the model once more, in the exact form that can be trained (9 GB)
#   bash lora.sh exam ~/x/tables.gguf 4. the exam again, now with the trained tables (step 3 prints this line)
#   bash lora.sh exam 2B              steps 1 and 3 also work with the 2B; the exam with any model file (.gguf)
#
# Steps 1, 3 and 4 need the whole graphics card: stop the big Qwen first (Ctrl+C in its window). Step 2 needs
# the big Qwen (~/LLMs/servers/start_qwen.sh). Steps 1 and 4 start the small one and stop it at the end or when
# you press Ctrl+C. Ctrl+C is fine in every step, what is finished is saved.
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

# starts the model file $1 (with the trained tables $2), or uses it if it already runs
serve() {
  local want now; now="$(python lora/server.py)"; want="$(basename "$1")${2:+ + $(basename "$(dirname "$2")")/$(basename "$2")}"
  if [ -n "$now" ]; then
    case "$now" in *"$(basename "$1")${2:+ + $2}") echo "It is already running."; return ;; esac
    echo "Another model is running: $(sed -E 's#(^| \+ )/[^+]*/#\1#g' <<< "$now")"
    echo "Stop it first: Ctrl+C in its window. Then start this again."
    exit 1
  fi
  MODEL="$1" TABLES="$2" setsid bash servers/pc/start_small.sh > runs/small_server.log 2>&1 &
  SERVER=$!
  echo "Loading $want ..."
  python lora/server.py --wait 240 || { echo "The model did not start. The end of runs/small_server.log:"; tail -25 runs/small_server.log; exit 1; }
}

base() {     # downloads the small model of size $1 if it is missing, and sets FILE
  SIZE="$1" GET=1 bash servers/pc/start_small.sh || exit 1
  FILE="${SMALL_DIR:-$HOME/LLMs/models/small}/Qwen3.5-$1-Q8_0.gguf"
}

STUDIO="${STUDIO:-$HOME/.unsloth/studio/unsloth_studio/bin/python}"
case "$1" in
  exam)
    shift
    WHO=4B
    case "$1" in ""|--*) ;; *) WHO="$1"; shift ;; esac
    TRAINED=""
    if [ "$(basename "$WHO")" = tables.gguf ]; then
      [ -f "$WHO" ] || { echo "No such file: $WHO"; exit 1; }
      TRAINED="$(realpath "$WHO")"; NAME="$(basename "$(dirname "$TRAINED")")"
      base "$(cat "$(dirname "$TRAINED")/size.txt" 2>/dev/null || echo 4B)"
    elif [ -f "$WHO" ]; then FILE="$(realpath "$WHO")"; NAME="$(basename "$WHO" .gguf)"
    else NAME="$WHO"; base "$WHO"; fi
    serve "$FILE" "$TRAINED"
    step python machine.py
    for S in "hypotheses_v2 60" "movement_v1 120" "fractals_v1 60"; do      # what follows the model goes to run_eval.py
      step python evals/run_eval.py --set "evals/${S% *}.json" --jobs 4 --timeout 900 --tag "small_$NAME" "$@" \
        -- --script-threads 4 --no-review --timeout "${S#* }"
    done
    bye
    step python tools/export_runs.py --write
    step python lora/exam.py
    SAY="LoRA: exam of $NAME"
    ;;
  examples)
    shift
    HOURS=2
    case "$1" in ""|--*) ;; *) HOURS="$1"; shift ;; esac
    NOW="$(python lora/server.py)"
    case "$NOW" in
      "") echo "The big Qwen is not running. Start it in another window: ~/LLMs/servers/start_qwen.sh"; exit 1 ;;
      *Qwen3.5-*) echo "The small Qwen is running, but step 2 needs the big one: ~/LLMs/servers/start_qwen.sh"; exit 1 ;;
    esac
    echo "The teacher: $(basename "$NOW")"
    step python machine.py
    trap 'echo' INT                                    # Ctrl+C ends the block, the examples are still written
    step python lora/examples.py --hours "$HOURS" "$@"
    SAY="LoRA: examples of the big Qwen"
    ;;
  train)
    shift
    WHO=4B
    case "$1" in ""|--*) ;; *) WHO="$1"; shift ;; esac
    NOW="$(python lora/server.py)"
    [ -n "$NOW" ] && { echo "A model is still on the card: $(basename "$NOW"). Stop it first: Ctrl+C in its window."; exit 1; }
    [ -x "$STUDIO" ] || { echo "Unsloth Studio was not found: $STUDIO"; exit 1; }
    base "$WHO"                                        # sets FILE: the training uses the chat template of the exam
    trap 'echo' INT                                    # Ctrl+C ends the training early, the best state is still saved
    step "$STUDIO" lora/train.py --base "unsloth/Qwen3.5-$WHO" --exam-file "$FILE" "$@" || exit 1
    SAY="LoRA: training"
    ;;
  *) awk 'NR > 1 { if (!/^#/) exit; sub(/^# ?/, ""); print }' "$0"; exit 1 ;;
esac
echo; echo "== $(date +%H:%M)  done. Save it in git:"
echo "git add results && git commit -m '$SAY' && git pull --rebase && git push"
sleep 0.3                                              # so that tee writes everything before the prompt comes back
