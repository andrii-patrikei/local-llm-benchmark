#!/bin/bash
# Would a second graphics card help? The processor and the DDR5 memory play the second card (evals/two_gpu.py).
# Run on the PC, from the agents folder:
#
#   bash two_gpu.sh get      once: downloads the bigger Muse (Q4, 15.7 GB) for the step "big"
#   bash two_gpu.sh check    first, about a minute, no model: is everything there? Draws a deep zoom picture
#   bash two_gpu.sh          the test: Muse alone, with a fractal, with a second Muse, split, the big file, 4 to 6 chats
#   bash two_gpu.sh power    extra: how much speed does Muse lose with less power? Asks for the sudo password
#   bash two_gpu.sh split big      only these steps
#
# It needs the whole graphics card: stop any other model first (Ctrl+C in its window). Ctrl+C ends the test at any time and stops
# the models too, the finished steps are saved. Everything is also written to runs/two_gpu_*.log.
cd "$(dirname "$0")" || exit 1
[ -f ~/.venvs/agents/bin/activate ] && source ~/.venvs/agents/bin/activate
mkdir -p runs
if [ "$1" = get ]; then
  command -v hf >/dev/null || { echo "The program hf is missing. Install it with: pip install -U huggingface_hub"; exit 1; }
  exec hf download unsloth/Muse-Glimmer-1.5-30B-GGUF Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf --local-dir ~/LLMs/models/glimmer_big
fi
exec > >(tee -ia "runs/two_gpu_$(date +%Y%m%d-%H%M).log") 2>&1
AWAKE=""
if command -v systemd-inhibit >/dev/null; then
  systemd-inhibit --what=idle:sleep --who=agents --why="two card test" sleep infinity &
  AWAKE=$!
fi
trap '[ -n "$AWAKE" ] && kill "$AWAKE" 2>/dev/null; sleep 0.3' EXIT
trap ':' INT                                   # Ctrl+C is for the test, it stops the models and saves
if [ "$1" = check ]; then shift; set -- --check "$@"; fi
python evals/two_gpu.py "$@"
