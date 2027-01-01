#!/bin/bash
# Can Nano on the laptop be the independent second voice next to Muse? First start start_nano_coder.bat on the laptop. Then on the PC, folder agents:
#
#   bash nano.sh check       first, about 5 minutes: does the laptop answer, do its tool calls work?
#   bash nano.sh             the exam: up to 8 hard programs, it ends early if Nano cannot pass any more
#   bash nano.sh report      only the comparison with Muse and Qwen
#
# It does not need the graphics card, so Muse can work at the same time. Ctrl+C at any time, the same line goes on where it stopped.
# The rules are in evals/nano_exam.py, fixed before the first run. Everything is also in runs/nano_*.log.
cd "$(dirname "$0")" || exit 1
[ -f ~/.venvs/agents/bin/activate ] && source ~/.venvs/agents/bin/activate
mkdir -p runs
exec > >(tee -ia "runs/nano_$(date +%Y%m%d-%H%M).log") 2>&1
AWAKE=""
if command -v systemd-inhibit >/dev/null; then
  systemd-inhibit --what=idle:sleep --who=agents --why="Exam of Nano" sleep infinity &
  AWAKE=$!
fi
trap '[ -n "$AWAKE" ] && kill "$AWAKE" 2>/dev/null; sleep 0.3' EXIT
trap ':' INT
[ $# -eq 0 ] && set -- exam
python evals/nano_exam.py "$@"
