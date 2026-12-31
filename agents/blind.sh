#!/bin/bash
# Does Nano cover blind spots of Muse? 12 new tasks that are easy to misread. On the PC, from the agents folder:
#
#   bash blind.sh check      first, a few seconds: are the answers right on this PC?
#   bash blind.sh            Muse on xhigh, Muse on medium, then Nano if there is something to cover. Starts and stops the models itself
#   bash blind.sh nano       only Nano. Also possible: xhigh, medium
#   bash blind.sh report     only the table
#
# It needs the whole card, and with Nano about 22 GB of free DDR5. Ctrl+C at any time, the same line goes on where it stopped.
cd "$(dirname "$0")" || exit 1
[ -f ~/.venvs/agents/bin/activate ] && source ~/.venvs/agents/bin/activate
case "${1:-all}" in
  check|report) exec python evals/blind_exam.py "$1" ;;
  all) PARTS=(xhigh medium nano) ;;
  xhigh|medium|nano) PARTS=("$1") ;;
  *) echo "check, report, xhigh, medium, nano, or nothing for all"; exit 1 ;;
esac
mkdir -p runs
exec > >(tee -ia "runs/blind_$(date +%Y%m%d-%H%M).log") 2>&1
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
  systemd-inhibit --what=idle:sleep --who=agents --why="Blind spot exam" sleep infinity &
  AWAKE=$!
fi
for part in "${PARTS[@]}"; do
  if [ "$part" = nano ]; then
    if [ "${#PARTS[@]}" -gt 1 ] && ! python evals/blind_exam.py needed; then
      echo; echo "Muse has hardly any blind spots here, so Nano has nothing to cover and does not start. If you want it anyway: bash blind.sh nano"
      break
    fi
    free=$(awk '/MemAvailable/ {print int($2 / 1000000)}' /proc/meminfo)
    [ "$free" -lt "${NEED_GB:-22}" ] && { echo "Only $free GB of DDR5 are free, about ${NEED_GB:-22} are needed. Close the browser and other programs, then: bash blind.sh nano"; exit 1; }
    export EFFORT=high
    script="servers/pc/start_nano.sh"
  else
    export EFFORT="$part"
    script="servers/pc/start_glimmer.sh"
  fi
  echo; echo "== $(date +%H:%M)  Loading $([ "$part" = nano ] && echo Nano || echo "Muse, $part") ..."
  SLOTS=3 CTX=262144 setsid bash "$script" > "runs/blind_server_$part.log" 2>&1 &
  SERVER=$!
  until python lora/server.py --wait 5 > /dev/null; do
    kill -0 "$SERVER" 2>/dev/null || { echo "It did not start. The end of runs/blind_server_$part.log:"; tail -25 "runs/blind_server_$part.log"; exit 1; }
  done
  python evals/blind_exam.py run || exit 1
  stop_server
  sleep 2
done
