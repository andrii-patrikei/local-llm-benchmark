#!/bin/bash
# Machine: PC (Ubuntu, RTX 4070 Ti SUPER). Run from the agents folder: bash servers/pc/start_nano.sh
# Starts Nano (NemoChonk 95B, ISTA IQ2_S, 34 GB) on port 8081 with the same room as Muse: 3 chats, 262,144 tokens together. It does not fit on the
# card, so llama.cpp puts what fits there and the rest into the DDR5 memory. Stop Muse first, and close the browser: about 22 GB have to be free.
#   EFFORT   low, high (normal) or max. There is no medium
#   EYES     ram: Nano can look at pictures, the picture part stays in the DDR5 memory (about 2 GB more). One more file (1.8 GB):
#            hf download ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF --include "mmproj-*Q8_0.gguf" --local-dir ~/LLMs/models/nemochonk
#   CACHE    MB of DDR5 for older chats (normal 2048)
#   THINK    so many tokens of thinking for one answer, then the server ends it (-1 = no limit)
LLAMA="${LLAMA:-$HOME/.unsloth/llama.cpp}"
MODEL="${MODEL:-$HOME/LLMs/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf}"
EFFORT="${EFFORT:-high}" SLOTS="${SLOTS:-3}" CTX="${CTX:-262144}" THINK="${THINK:-8192}"
export LD_LIBRARY_PATH="$HOME/.unsloth/studio/unsloth_studio/lib/python3.13/site-packages/nvidia/cu13/lib:$LD_LIBRARY_PATH"
case "$EFFORT" in low|high|max) ;; *) echo "Nano knows only low, high and max, not $EFFORT"; exit 1 ;; esac
[ -f "$MODEL" ] || { echo "The file is not there: $MODEL"; exit 1; }
SEE=()
if [ "${EYES:-off}" != off ]; then
  MMPROJ=$(ls "$(dirname "$MODEL")"/mmproj*.gguf 2>/dev/null | head -1)
  [ -n "$MMPROJ" ] || { echo "No picture file (mmproj). See the download line in servers/pc/start_nano.sh"; exit 1; }
  SEE=(--mmproj "$MMPROJ" --no-mmproj-offload)
  echo "eyes: $MMPROJ, on the processor and in the RAM"
fi
echo "effort: $EFFORT   slots: $SLOTS   context: $CTX   thinking: $THINK"
exec "$LLAMA/llama-server" \
  -m "$MODEL" "${SEE[@]}" \
  --host 0.0.0.0 --port "${PORT:-8081}" --alias nemochonk \
  --api-key "$(cat ~/LLMs/servers/llm_key.txt)" \
  --parallel "$SLOTS" --kv-unified -c "$CTX" \
  --fit on --fit-target 700 \
  --flash-attn on --no-context-shift \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --cache-ram "${CACHE:-2048}" --ctx-checkpoints 5 \
  --temp 1.0 --top-p 1.0 --min-p 0.005 \
  --jinja --reasoning-effort "$EFFORT" \
  --reasoning-budget "$THINK" --reasoning-budget-message "Thinking time is over. Now act and use a tool." \
  --metrics
