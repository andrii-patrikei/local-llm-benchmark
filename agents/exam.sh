#!/bin/bash
# The exams with one line: code exam (evals/code_exam.py), review exam (evals/review_exam.py), hard exam (evals/hard_exam.py) and the question
# if libraries help (evals/help_exam.py). Run on the PC, from the agents folder:
#
#   bash exam.sh check             first, about a minute, no model: do Python, R, Julia and C++ work in the sandbox?
#   bash exam.sh muse              starts Muse with its eyes, lets it write the 24 programs, stops it again
#   bash exam.sh qwen              the same with Qwen
#   bash exam.sh both              Muse, then Qwen
#   bash exam.sh muse --tries 1    what follows goes to evals/code_exam.py, here: only 8 programs
#
#   bash exam.sh review            Muse, then Qwen: each checks the same 57 programs, some with a hidden mistake
#   bash exam.sh review muse       only one of them
#
#   bash exam.sh hard check        first, about 2 minutes, no model: are the right programs of the hard exam accepted?
#   bash exam.sh hard              Muse writes 32 hard programs and checks them, then Qwen checks the same programs
#   bash exam.sh hard muse         only the first half, bash exam.sh hard qwen only the second
#
#   bash exam.sh libs check        no model: do Stack Overflow, Wikipedia and the manuals answer?
#   bash exam.sh libs easy         Muse writes the 24 programs of the code exam without and with these libraries
#   bash exam.sh libs hard         the four hardest tasks, 32 programs without and 32 with the libraries
#   EFFORT=high bash exam.sh libs hard --ways short      the same 32 programs, but Muse thinks longer (low, medium, high, xhigh)
#
#   bash exam.sh lines             Muse checks its 15 wrong hard programs. What is still wrong gets three more looks of Muse and three of Qwen
#
#   bash exam.sh real check        no model: do the right answers of the real test come out?
#   bash exam.sh real              the real test: Muse answers six questions about your own data with the two-language pipeline, each two times
#
# It needs the whole graphics card: stop any other model first (Ctrl+C in its window). Ctrl+C ends the exam at any
# time and stops the model too, the same line goes on where it stopped. Everything is also written to runs/exam_*.log,
# what the model server says to runs/muse_server.log and runs/qwen_server.log.
cd "$(dirname "$0")" || exit 1
[ -f ~/.venvs/agents/bin/activate ] && source ~/.venvs/agents/bin/activate
EXAM="${EXAM:-evals/code_exam.py}" REVIEW="${REVIEW:-evals/review_exam.py}" HARD="${HARD:-evals/hard_exam.py}" HELP="${HELP:-evals/help_exam.py}" LINES_EXAM="${LINES_EXAM:-evals/line_exam.py}" REAL="${REAL:-evals/real_exam.py}"
mkdir -p runs
exec > >(tee -ia "runs/exam_$(date +%Y%m%d-%H%M).log") 2>&1
SERVER="" AWAKE=""
stop_model() {
  [ -n "$SERVER" ] || return
  kill -- "-$SERVER" 2>/dev/null
  wait "$SERVER" 2>/dev/null
  for _ in $(seq 60); do kill -0 -- "-$SERVER" 2>/dev/null || break; sleep 0.5; done      # only then the card is free again
  kill -9 -- "-$SERVER" 2>/dev/null
  SERVER=""
}
bye() { stop_model; [ -n "$AWAKE" ] && kill "$AWAKE" 2>/dev/null; AWAKE=""; sleep 0.3; }     # so that tee writes everything
trap bye EXIT
trap 'exit 130' INT TERM
if command -v systemd-inhibit >/dev/null; then
  systemd-inhibit --what=idle:sleep --who=agents --why="agents at work" sleep infinity &
  AWAKE=$!
fi

take_exam() {                                   # muse or qwen, then the options of the exam
  local who="$1" now context="$MUSE_CHAT"; shift
  now="$(python lora/server.py)"
  if [ -n "$now" ]; then
    echo "A model is already running: $(basename "$now")"
    echo "Stop it first: Ctrl+C in its window. Then start this again."
    exit 1
  fi
  echo; echo "== $(date +%H:%M)  Loading $who ..."
  if [ "$who" = muse ]; then
    EYES=ram SLOTS=3 CTX="$MUSE_CTX" setsid bash servers/pc/start_glimmer.sh > runs/muse_server.log 2>&1 &
  else
    context=85000                               # Qwen thinks longer. Its server has 262,144 tokens for the three chats, Muse 196,608
    MTP=off setsid bash servers/pc/start_qwen.sh > runs/qwen_server.log 2>&1 &
  fi
  SERVER=$!
  until python lora/server.py --wait 5 > /dev/null; do
    if ! kill -0 "$SERVER" 2>/dev/null; then
      echo "$who did not start. The end of runs/${who}_server.log:"; tail -25 "runs/${who}_server.log"
      exit 1
    fi
  done
  python "$EXAM" --context "$context" "$@" || exit 1
  stop_model
}

MUSE_CTX="${MUSE_CTX:-196608}" MUSE_CHAT="${MUSE_CHAT:-60000}"      # tokens for all three chats of Muse together, and for one
WHO="$1"
[ $# -gt 0 ] && shift
if [ "$WHO" = review ] || [ "$WHO" = hard ] || [ "$WHO" = lines ]; then
  case "$WHO" in
    hard) EXAM="$HARD" ;;
    lines) EXAM="$LINES_EXAM" MUSE_CTX=262144 MUSE_CHAT=85000 ;;
    *) EXAM="$REVIEW" ;;
  esac
  WHO=both
  case "$1" in muse|qwen|both|check) WHO="$1"; shift ;; esac
fi
if [ "$WHO" = real ]; then
  EXAM="$REAL" WHO=muse MUSE_CTX=262144 MUSE_CHAT=85000
  case "$1" in check) WHO=check; shift ;; muse) shift ;; esac
fi
if [ "$WHO" = libs ]; then
  EXAM="$HELP" WHO=muse KIND="$1" MUSE_CTX=262144 MUSE_CHAT=85000      # about half a GB more on the card
  [ $# -gt 0 ] && shift
  case "$KIND" in
    check) WHO=check ;;
    easy) set -- --exam code --ways short short_library --steps 80 "$@" ;;
    hard) set -- --exam hard --ways short short_library --steps 80 --tasks deepzoom islands centres doubling --tries 4 "$@" ;;
    *) WHO=help ;;
  esac
fi
case "$WHO" in
  check) python "$EXAM" --check "$@" ;;
  muse|qwen) take_exam "$WHO" "$@" ;;
  both) take_exam muse "$@"; take_exam qwen "$@" ;;
  *) awk 'NR > 1 { if (!/^#/) exit; sub(/^# ?/, ""); print }' "$0"; exit 1 ;;
esac
