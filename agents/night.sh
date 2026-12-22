#!/bin/bash
# One night of work for both machines. Run on the PC, from the agents folder:
#
#   bash night.sh                   about an hour of evals and dice, then 8 hours of the loop
#   bash night.sh 2                 the same with 2 hours of the loop
#   bash night.sh 8 --roles all     only the loop, 8 hours; what follows the hours goes to step 10
#
# First the GPU answers the harder claim sets, while the CPU tries out the settings of the
# current method (step 10 without a model). So the models start from a well tuned method and
# have to find something really better.
#
# Before you start: Qwen on the PC (~/LLMs/servers/start_qwen.sh), NemoChonk on the laptop
# (start_nemochonk.bat). NemoChonk writes the ideas; if it is not running, Qwen does it too.
# The PC cannot fall asleep while this runs. Everything is also written to runs/night_*.log.
if [ -z "$AGENTS_NIGHT" ] && command -v systemd-inhibit >/dev/null; then
  AGENTS_NIGHT=1 exec systemd-inhibit --what=idle:sleep --who=agents --why="agents at work" bash "$0" "$@"
fi
HOURS="${1:-8}"
[ $# -gt 0 ] && shift
cd "$(dirname "$0")" || exit 1
[ -f ~/.venvs/agents/bin/activate ] && source ~/.venvs/agents/bin/activate
mkdir -p runs
exec > >(tee -a "runs/night_$(date +%Y%m%d-%H%M).log") 2>&1
step() { echo; echo "== $(date +%H:%M)  $*"; "$@"; }

step python som_core.py || { echo "The fast loops do not work here. Stopped."; exit 1; }
if [ $# -eq 0 ]; then
  python step10_improve.py --agents 0 --hours 1 &
  DICE=$!
  step python evals/run_eval.py --set evals/hypotheses_v2.json --jobs 4 --tag night -- --script-threads 4
  step python evals/run_eval.py --set evals/movement_v1.json --jobs 4 --tag night -- --script-threads 4 --timeout 120
  wait $DICE
fi
step python step10_improve.py --hours "$HOURS" --agents 3 "$@"
step python tools/export_runs.py --write
echo
echo "== $(date +%H:%M)  done. The result: $(ls -td runs/improve/2*/ | head -1)summary.md. Then save the evidence:"
echo "git add results && git commit -m 'Evidence of the night run' && git pull --rebase && git push"
