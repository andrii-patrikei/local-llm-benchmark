#!/bin/bash
# Machine: PC (Ubuntu, RTX 4070 Ti SUPER 16 GB). Run from the agents folder or from anywhere.
# Starts a small Qwen INSTEAD of the big one: same port 8081, same API, so the agents and evals
# run on it without any change. Stop start_qwen.sh first, the two do not fit on the card together.
#
#   bash servers/pc/start_small.sh                 Qwen3.5-4B, 8 bit (4.5 GB), downloaded if missing
#   SIZE=2B bash servers/pc/start_small.sh         the 2B
#   MODEL=~/LLMs/models/small/x.gguf bash ...      any other file
#   REPO=name/of-repository FILE=x.gguf bash ...   any other model of Hugging Face, downloaded if missing. Give it an own name with
#                                                  ALIAS=x, and look at the free memory of the card: CTX=65536 needs less than the 262144 here
#   EYES=ram bash ...                              it can look at pictures (one more file, EYE_FILE). ram: the picture part stays in the
#                                                  normal memory, card: on the graphics card, faster
#   TABLES=~/.../lora_x/tables.gguf bash ...       the same model with the small tables that we trained (LoRA)
#   GET=1 bash servers/pc/start_small.sh           only download, do not start
#
# lora.sh starts and stops it by itself. Settings: thinking is off by default in the small models,
# so it is switched on. A turn may think for 4,096 tokens at most (the big Qwen needs about 1,000),
# because small models sometimes think in circles. Sampling as advised for code: temperature 0.6.
SIZE="${SIZE:-4B}"
DIR="${SMALL_DIR:-$HOME/LLMs/models/small}"
LLAMA="${LLAMA:-$HOME/.unsloth/llama.cpp}"
REPO="${REPO:-unsloth/Qwen3.5-$SIZE-GGUF}"
get() {      # downloads file $1 of the repository as $2, if it is missing
  [ -f "$2" ] && return
  mkdir -p "$DIR"
  echo "Downloading $1 (goes on where it stopped if you start it again) ..."
  curl -L --fail -C - -o "$2.part" "https://huggingface.co/$REPO/resolve/main/$1" && mv "$2.part" "$2" \
    || { echo "The download did not finish. Start it again."; exit 1; }
}
if [ -z "$MODEL" ]; then
  FILE="${FILE:-Qwen3.5-$SIZE-Q8_0.gguf}"
  MODEL="$DIR/$FILE"
  get "$FILE" "$MODEL"
fi
SEE=()
if [ "${EYES:-off}" != off ]; then
  MMPROJ="${MMPROJ:-$DIR/eyes_$(basename "$MODEL")}"
  get "${EYE_FILE:-mmproj-BF16.gguf}" "$MMPROJ"
  SEE=(--mmproj "$MMPROJ")
  [ "$EYES" = card ] || SEE+=(--no-mmproj-offload)
fi
[ -f "$MODEL" ] || { echo "No such file: $MODEL"; exit 1; }
[ -n "$GET" ] && { echo "$MODEL is there."; exit 0; }
export LD_LIBRARY_PATH="$HOME/.unsloth/studio/unsloth_studio/lib/python3.13/site-packages/nvidia/cu13/lib:$LD_LIBRARY_PATH"
KEY=$(cat ~/LLMs/servers/llm_key.txt)
echo "engine: $("$LLAMA/llama-server" --version 2>&1 | head -1)   model: $MODEL"

LORA=()
[ -n "$TABLES" ] && LORA=(--lora "$TABLES") && echo "with our own tables: $TABLES"

exec "$LLAMA/llama-server" \
  -m "$MODEL" "${LORA[@]}" "${SEE[@]}" \
  --host 0.0.0.0 --port "${PORT:-8081}" --alias "${ALIAS:-small}" \
  --api-key "$KEY" \
  -ngl 99 --parallel 4 --kv-unified -c "${CTX:-262144}" \
  --flash-attn on --no-context-shift \
  --cache-type-k q8_0 --cache-type-v q8_0 --cache-ram 2048 \
  --jinja --reasoning on --reasoning-budget 4096 \
  --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0 \
  --metrics
