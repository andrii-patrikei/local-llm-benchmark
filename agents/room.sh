#!/bin/bash
# Is more room the answer for the hardest task? One chat with everything the card can hold: 320,000 tokens and 1,000 tool calls
# (seven.sh: 3 chats, 120,000 and 120). On the PC, from the agents folder:
#
#   bash room.sh             Muse on xhigh writes "centres" once
#   bash room.sh nano        the same with Nano on max
#   bash room.sh muse ship   another task. There are: centres orbits sponge discs recurrence ship energies
#
# Result of Dec 30, with an older version of this file (3 tries, 200,000 tokens, 300 calls): Muse 3 of 3 right, before 0 of 3. The rule, fixed before,
# was: more room is the answer if at least 2 of 3 are right. Nano: 1 right, 1 not finished. Ctrl+C at any time, the same line goes on where it stopped.
cd "$(dirname "$0")" || exit 1
[ -f ~/.venvs/agents/bin/activate ] && source ~/.venvs/agents/bin/activate
export BIG="${1:-muse}"
TASK="${2:-centres}"
case "$BIG" in
  muse) export EFFORT=xhigh; script=servers/pc/start_glimmer.sh ;;
  nano) export EFFORT=max; script=servers/pc/start_nano.sh ;;
  *) echo "muse or nano"; exit 1 ;;
esac
mkdir -p runs
exec > >(tee -ia "runs/room_$(date +%Y%m%d-%H%M).log") 2>&1
now="$(python lora/server.py)"
[ -n "$now" ] && { echo "A model is already running: $(basename "$now"). Stop it first: Ctrl+C in its window."; exit 1; }
if [ "$BIG" = nano ]; then
  free=$(awk '/MemAvailable/ {print int($2 / 1000000)}' /proc/meminfo)
  [ "$free" -lt "${NEED_GB:-22}" ] && { echo "Only $free GB of DDR5 are free, Nano needs about ${NEED_GB:-22}. Close the browser and other programs."; exit 1; }
fi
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
  systemd-inhibit --what=idle:sleep --who=agents --why="Hard task with more room" sleep infinity &
  AWAKE=$!
fi
echo "== $(date +%H:%M)  Loading $BIG ($EFFORT), one chat ..."
SLOTS=1 CTX=360448 THINK=24576 setsid bash "$script" > "runs/room_server_$BIG.log" 2>&1 &
SERVER=$!
until python lora/server.py --wait 5 > /dev/null; do
  kill -0 "$SERVER" 2>/dev/null || { echo "It did not start. The end of runs/room_server_$BIG.log:"; tail -25 "runs/room_server_$BIG.log"; exit 1; }
done
python evals/seven_exam.py write "$TASK" --jobs 1
