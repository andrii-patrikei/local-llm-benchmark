#!/bin/bash
# Machine: PC (Ubuntu, RTX 4070 Ti SUPER 16 GB). Copy to ~/LLMs/servers/ and run from there.
# Starts Muse Glimmer 1.5 30B (ISTA GSQ-RCO IQ3_XXS) INSTEAD of Qwen: same port 8081, same
# API, so the agents and evals run on it without any change. Stop start_qwen.sh first, the
# two do not fit on the card together. Every record.json notes which model file answered.
#
# Why: a different model family for the same job, and it fits completely on the GPU (dense
# 30B: 9.9 GB of weights + 1.65 GB draft model; the token table stays in RAM). Files (14.3 GB):
#   hf download ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF \
#     --include "*IQ3_XXS.gguf" "dflash-*" --local-dir ~/LLMs/models/glimmer
# QUANT=IQ3_S ./start_glimmer.sh starts the next bigger file instead (10.75 GB on the GPU).
# Needs a llama.cpp with Muse Glimmer 1.5 support (others report build 13526 or newer; ours on
# Dec 18 were 13146 and 13171). Keep a copy of the old engine for Qwen before updating:
#   cp -r ~/.unsloth/llama.cpp ~/LLMs/llama.cpp-b13146
#
# EFFORT: low, medium, high or xhigh (the model's default, long). Compare at least two.
# CTX is shared by all SLOTS. Measured on Dec 23 with SLOTS=4 CTX=131072: 14.0 of 16.4 GB used.
#
# EYES=ram ./start_glimmer.sh lets Muse look at pictures, for the plots of the agents (step 5 with
# --vision) and evals/plot_exam.py. The picture part stays in the normal RAM, so the card keeps its
# free memory. EYES=card puts it on the card (faster, 3.9 GB). One more file:
#   hf download ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF \
#     --include "mmproj-*BF16.gguf" --local-dir ~/LLMs/models/glimmer
LLAMA="${LLAMA:-$HOME/.unsloth/llama.cpp}"
DIR="${GLIMMER_DIR:-$HOME/LLMs/models/glimmer}"
EFFORT="${EFFORT:-medium}"
SLOTS="${SLOTS:-2}"
CTX="${CTX:-98304}"
export LD_LIBRARY_PATH="$HOME/.unsloth/studio/unsloth_studio/lib/python3.13/site-packages/nvidia/cu13/lib:$LD_LIBRARY_PATH"
KEY=$(cat ~/LLMs/servers/llm_key.txt)
QUANT="${QUANT:-IQ3_XXS}"
MODEL=$(ls "$DIR"/Muse*"$QUANT".gguf 2>/dev/null | head -1)
DRAFT=$(ls "$DIR"/dflash-*.gguf 2>/dev/null | head -1)
if [ -z "$MODEL" ]; then echo "No $QUANT file in $DIR (see the download command in this file)"; exit 1; fi
SPEC=()
if [ -n "$DRAFT" ]; then SPEC=(--model-draft "$DRAFT" -ngld 99 --spec-type draft-dflash --spec-draft-n-max 15); echo "draft model: $DRAFT"; fi
SEE=()
if [ "${EYES:-off}" != off ]; then
  MMPROJ=$(ls "$DIR"/mmproj*.gguf 2>/dev/null | head -1)
  if [ -z "$MMPROJ" ]; then echo "No picture file (mmproj) in $DIR (see the download command in this file)"; exit 1; fi
  SEE=(--mmproj "$MMPROJ")
  if [ "$EYES" != card ]; then SEE+=(--no-mmproj-offload); fi
  echo "eyes: $MMPROJ, on the $([ "$EYES" = card ] && echo card || echo "processor and in the RAM")"
fi
echo "engine: $("$LLAMA/llama-server" --version 2>&1 | head -1)   effort: $EFFORT   slots: $SLOTS   context: $CTX"

"$LLAMA/llama-server" \
  -m "$MODEL" "${SPEC[@]}" "${SEE[@]}" \
  --host 0.0.0.0 --port "${PORT:-8081}" --alias glimmer \
  --api-key "$KEY" \
  -ngl 99 --parallel "$SLOTS" --kv-unified -c "$CTX" \
  --flash-attn on --no-context-shift \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --jinja --reasoning-effort "$EFFORT" \
  --temp 1.0 --top-p 0.95 --top-k 64 \
  --metrics
