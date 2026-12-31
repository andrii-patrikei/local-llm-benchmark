#!/bin/bash
# Seven very hard tasks: Muse on xhigh writes each one 3 times, then Muse on xhigh and Nano on max check every program. On the PC, from the agents folder:
#
#   bash seven.sh check              first, a few minutes: does the test accept right programs on this PC?
#   bash seven.sh                    everything, roughly an hour for each task
#   bash seven.sh ship energies      only these tasks. There are: centres orbits sponge discs recurrence ship energies
#   bash seven.sh report             only the tables
#
# It needs the whole card, and with Nano about 22 GB of free DDR5. Ctrl+C at any time, the same line goes on where it stopped.
cd "$(dirname "$0")" || exit 1
[ -f ~/.venvs/agents/bin/activate ] && source ~/.venvs/agents/bin/activate
case "${1:-}" in check|report) exec python evals/seven_exam.py "$1" ;; esac
for t in "$@"; do case "$t" in centres|orbits|sponge|discs|recurrence|ship|energies) ;; *) echo "There is no task $t"; exit 1 ;; esac; done
mkdir -p runs
exec > >(tee -ia "runs/seven_$(date +%Y%m%d-%H%M).log") 2>&1
now="$(python lora/server.py)"
[ -n "$now" ] && { echo "A model is already running: $(basename "$now"). Stop it first: Ctrl+C in its window."; exit 1; }
SERVER="" AWAKE=""
stop_server() {
  [ -n "$SERVER" ] || return
  kill -- "-$SERVER" 2>/dev/null
  for _ in $(seq 60); do kill -0 -- "-$SERVER" 2>/dev/null || break; sleep 0.5; done
  kill -9 -- "-$SERVER" 2>/dev/null
  SERVER=""
}
bye() { stop_server; [ -n "$AWAKE" ] && kill "$AWAKE" 2>/dev/null; AWAKE=""; sleep 0.3; }
trap bye EXIT
trap 'exit 130' INT TERM
if command -v systemd-inhibit >/dev/null; then
  systemd-inhibit --what=idle:sleep --who=agents --why="Seven hard tasks" sleep infinity &
  AWAKE=$!
fi
load() {   # name of the log, script
  echo; echo "== $(date +%H:%M)  Loading $1 ($EFFORT) ..."
  SLOTS=3 CTX=360448 THINK=24576 setsid bash "$2" > "runs/seven_server_$1.log" 2>&1 &
  SERVER=$!
  until python lora/server.py --wait 5 > /dev/null; do
    kill -0 "$SERVER" 2>/dev/null || { echo "It did not start. The end of runs/seven_server_$1.log:"; tail -25 "runs/seven_server_$1.log"; exit 1; }
  done
}
export EFFORT=xhigh
load muse servers/pc/start_glimmer.sh
python evals/seven_exam.py write "$@" || exit 1
echo; echo "== $(date +%H:%M)  Muse checks"
python evals/seven_exam.py review "$@" || exit 1
stop_server; sleep 2
free=$(awk '/MemAvailable/ {print int($2 / 1000000)}' /proc/meminfo)
[ "$free" -lt "${NEED_GB:-22}" ] && { echo "Only $free GB of DDR5 are free, Nano needs about ${NEED_GB:-22}. Close the browser and other programs and start the same line again."; exit 1; }
export EFFORT=max
load nano servers/pc/start_nano.sh
python evals/seven_exam.py review "$@"
