#!/bin/bash
# One block of work by day. Run on the PC, from the agents folder:
#
#   bash day.sh                   2 hours of step 10: experts and the general writer take turns
#   bash day.sh 1                 the same for 1 hour
#   bash day.sh 2 --agents 4      what follows the hours goes to step10_improve.py
#   bash day.sh tests             the two role tests (about 30 minutes), dice on the processor meanwhile.
#                                 A test that is already done is left out
#
# Ctrl+C ends a block early: the ideas in work are finished first (a few minutes), everything is
# saved, and the next block goes on from there. Ctrl+C twice stops at once.
#
# Before the first block of the day: start Qwen (~/LLMs/servers/start_qwen.sh) and set the clock
# limit (python machine.py --limit 4.6, a restart removes it). The laptop is not needed. The
# scripts run at low priority, so the PC can be used meanwhile, and it does not fall asleep.
# Everything is also written to runs/day_*.log.
cd "$(dirname "$0")" || exit 1
[ -f ~/.venvs/agents/bin/activate ] && source ~/.venvs/agents/bin/activate
mkdir -p runs
STOP=0
trap 'STOP=1' INT                            # Ctrl+C is for the program that runs, this script still saves the results
exec > >(tee -ia "runs/day_$(date +%Y%m%d-%H%M).log") 2>&1
if command -v systemd-inhibit >/dev/null; then
  systemd-inhibit --what=idle:sleep --who=agents --why="agents at work" sleep infinity &
  AWAKE=$!
  trap 'kill $AWAKE 2>/dev/null' EXIT
fi
step() { echo; echo "== $(date +%H:%M)  $*"; "$@"; }
is_done() { ls runs/roles/*_"$1"/summary.md >/dev/null 2>&1 && echo && echo "== The test '$1' is already done: $(ls -td runs/roles/*_"$1"/ | head -1)summary.md"; }

step python som_core.py || { echo "The fast loops do not work here. Stopped."; exit 1; }
step python machine.py
if [ "$1" = tests ]; then
  python step10_improve.py --agents 0 --hours 3 --judge-threads "$(python -c 'import machine; print(machine.cores())')" &
  DICE=$!
  is_done write || step python step11_roles.py write
  [ $STOP = 1 ] || is_done rate || step python step11_roles.py rate --task movement
  while kill -INT $DICE 2>/dev/null; do sleep 3; done      # end the dice, what they have finished is saved
else
  HOURS="${1:-2}"
  [ $# -gt 0 ] && shift
  # Once, about 5 minutes: may the model throw out the ideas that it judges worst? See sieve.py
  [ -f results/improve/sieve_check.json ] || step python step11_roles.py sieve
  [ $STOP = 1 ] || step python step10_improve.py --hours "$HOURS" --agents 3 --roles all --ideas-from coder "$@"
fi
step python tools/export_runs.py --write
echo
echo "== $(date +%H:%M)  done. Save the evidence in git:"
echo "git add results && git commit -m 'Evidence of a block by day' && git pull --rebase && git push"
