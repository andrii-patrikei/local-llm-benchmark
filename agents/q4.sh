#!/bin/bash
# Does the bigger file of Muse (Q4) write better programs than the small one (Q3)? Run on the PC, from the agents folder:
#
#   bash q4.sh split             first, about 3 minutes: where are the layers of Q4 really, card or DDR5, and how fast is it?
#   bash q4.sh split --ram 10    the same with 10 layers forced into the DDR5 memory, to see the difference
#   bash q4.sh                   the exam: Q3 writes 32 hard programs, then Q4 the same. Then the comparison
#   bash q4.sh report            only the comparison
#
# It needs the whole graphics card, and evals/two_gpu.py next to evals/q3_q4.py. Ctrl+C at any time: the model stops too, and the same
# line goes on where it stopped. The rules are in evals/q3_q4.py, fixed before the first run. Everything is also in runs/q4_*.log.
cd "$(dirname "$0")" || exit 1
[ -f ~/.venvs/agents/bin/activate ] && source ~/.venvs/agents/bin/activate
mkdir -p runs results/bench
exec > >(tee -ia "runs/q4_$(date +%Y%m%d-%H%M).log") 2>&1
AWAKE=""
if command -v systemd-inhibit >/dev/null; then
  systemd-inhibit --what=idle:sleep --who=agents --why="Q3 against Q4" sleep infinity &
  AWAKE=$!
fi
trap '[ -n "$AWAKE" ] && kill "$AWAKE" 2>/dev/null; sleep 0.3' EXIT
trap ':' INT                                   # Ctrl+C is for the exam, it stops the model
[ $# -eq 0 ] && set -- exam
python evals/q3_q4.py "$@"
