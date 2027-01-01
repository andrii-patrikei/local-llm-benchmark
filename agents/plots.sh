#!/bin/bash
# Who draws better, Muse or Nano? Six pictures each, from the data of the seven hard tasks. On the PC, from the agents folder:
#
#   bash plots.sh check              first, about a minute: does the test work on this PC?
#   bash plots.sh muse               Muse on xhigh draws all six
#   bash plots.sh nano               Nano on max draws all six. It needs about 24 GB of free DDR5: close the browser
#   bash plots.sh nano ship discs    only these. There are: centres orbits discs recurrence energies ship
#   bash plots.sh report             the tables, and the pairs A | B to look at
#   bash plots.sh pick A B A = B A   your six picks, then it says who is who
#
# Ctrl+C at any time, the same line goes on with what is missing.
cd "$(dirname "$0")" || exit 1
[ -f ~/.venvs/agents/bin/activate ] && source ~/.venvs/agents/bin/activate
WHO="${1:-}"; shift
case "$WHO" in
  check|report|pick) exec python evals/draw_exam.py "$WHO" "$@" ;;
  muse) export EFFORT=xhigh; script=servers/pc/start_glimmer.sh; eyes=~/LLMs/models/glimmer; repo=Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF; kind=BF16 ;;
  nano) export EFFORT=max; script=servers/pc/start_nano.sh; eyes=~/LLMs/models/nemochonk; repo=NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF; kind=Q8_0 ;;
  *) echo "check, muse, nano, report or pick"; exit 1 ;;
esac
for t in "$@"; do case "$t" in centres|orbits|discs|recurrence|energies|ship) ;; *) echo "There is no picture $t"; exit 1 ;; esac; done
ls $eyes/mmproj*.gguf > /dev/null 2>&1 || { echo "$WHO has no eyes yet. Get them with this line:"; echo "  hf download ISTA-DASLab/$repo --include \"mmproj-*$kind.gguf\" --local-dir $eyes"; exit 1; }
mkdir -p runs
exec > >(tee -ia "runs/plots_$(date +%Y%m%d-%H%M).log") 2>&1
now="$(python lora/server.py)"
[ -n "$now" ] && { echo "A model is already running: $(basename "$now"). Let it finish, or stop it first with Ctrl+C in its window."; exit 1; }
if [ "$WHO" = nano ]; then
  free=$(awk '/MemAvailable/ {print int($2 / 1000000)}' /proc/meminfo)
  [ "$free" -lt "${NEED_GB:-24}" ] && { echo "Only $free GB of DDR5 are free, Nano with eyes needs about ${NEED_GB:-24}. Close the browser and other programs."; exit 1; }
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
  systemd-inhibit --what=idle:sleep --who=agents --why="Drawing test" sleep infinity &
  AWAKE=$!
fi
echo "== $(date +%H:%M)  Loading $WHO ($EFFORT) with eyes ..."
EYES=ram SLOTS=3 CTX=262144 THINK=16384 CACHE=512 setsid bash "$script" > "runs/plots_server_$WHO.log" 2>&1 &
SERVER=$!
until python lora/server.py --wait 5 > /dev/null; do
  kill -0 "$SERVER" 2>/dev/null || { echo "It did not start. The end of runs/plots_server_$WHO.log:"; tail -25 "runs/plots_server_$WHO.log"; exit 1; }
done
python evals/draw_exam.py draw "$@"
