#!/bin/bash
# Does Nano find what Muse has missed? On the PC, from the agents folder:
#
#   bash nano_finds.sh           starts Nano, lets it check the 9 programs that Muse wrongly called right, stops it again
#   bash nano_finds.sh muse      the same with Muse, for comparison
#   EFFORT=xhigh bash nano_finds.sh muse     Muse with much more thinking
#   bash nano_finds.sh nano right            9 programs that ARE right: does Nano leave them alone? Also with muse
#   bash nano_finds.sh report    only the tables
#
# It needs the whole card, and with Nano about 22 GB of free DDR5. Ctrl+C at any time, the same line goes on where it stopped.
cd "$(dirname "$0")" || exit 1
[ -f ~/.venvs/agents/bin/activate ] && source ~/.venvs/agents/bin/activate
WHO="${1:-nano}"
[ "$WHO" = report ] && exec python evals/nano_finds.py --report
case "$WHO" in nano|muse) ;; *) echo "nano, muse or report"; exit 1 ;; esac
PART=()
case "${2:-}" in "") ;; right) PART=(--right) ;; *) echo "The second word can only be: right"; exit 1 ;; esac
mkdir -p runs
exec > >(tee -ia "runs/nano_finds_$(date +%Y%m%d-%H%M).log") 2>&1
now="$(python lora/server.py)"
[ -n "$now" ] && { echo "A model is already running: $(basename "$now"). Stop it first: Ctrl+C in its window."; exit 1; }
SERVER="" AWAKE=""
bye() {
  if [ -n "$SERVER" ]; then
    kill -- "-$SERVER" 2>/dev/null
    for _ in $(seq 60); do kill -0 -- "-$SERVER" 2>/dev/null || break; sleep 0.5; done
    kill -9 -- "-$SERVER" 2>/dev/null
    SERVER=""
  fi
  [ -n "$AWAKE" ] && kill "$AWAKE" 2>/dev/null
  AWAKE=""; sleep 0.3
}
trap bye EXIT
trap 'exit 130' INT TERM
if command -v systemd-inhibit >/dev/null; then
  systemd-inhibit --what=idle:sleep --who=agents --why="Nano checks Muse" sleep infinity &
  AWAKE=$!
fi
if [ "$WHO" = nano ]; then
  free=$(awk '/MemAvailable/ {print int($2 / 1000000)}' /proc/meminfo)
  echo "Free DDR5: $free GB"
  [ "$free" -lt "${NEED_GB:-22}" ] && { echo "About ${NEED_GB:-22} GB are needed. Close the browser and other programs."; exit 1; }
fi
echo "== $(date +%H:%M)  Loading $WHO ..."
if [ "$WHO" = nano ]; then
  setsid bash servers/pc/start_nano.sh > runs/nano_server.log 2>&1 &
else
  SLOTS=3 CTX=262144 setsid bash servers/pc/start_glimmer.sh > runs/muse_server.log 2>&1 &
fi
SERVER=$!
until python lora/server.py --wait 5 > /dev/null; do
  if ! kill -0 "$SERVER" 2>/dev/null; then
    echo "$WHO did not start. The end of runs/${WHO}_server.log:"; tail -25 "runs/${WHO}_server.log"
    exit 1
  fi
done
echo "== $(date +%H:%M)  Ready"
python evals/nano_finds.py "${PART[@]}"
