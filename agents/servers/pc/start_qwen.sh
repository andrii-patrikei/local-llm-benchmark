#!/bin/bash
# Machine: PC (Ubuntu, RTX 4070 Ti SUPER). Copy to ~/LLMs/servers/ and run from there.
# Starts the Qwen coder server on the PC (Ubuntu). Flags copied from Unsloth Studio,
# plus network access and an API key. Key is read from ~/LLMs/servers/llm_key.txt.
# Unsloth's llama-server is a CUDA build but does not bundle the CUDA runtime;
# Studio adds its own copy to the library path, so we do the same here.
# LLAMA=~/LLMs/llama.cpp-b13146 ./start_qwen.sh starts Qwen with a saved older engine, so that
# speeds and eval results stay comparable after an update.
# MTP=off ./start_qwen.sh starts it without drafting. That is faster for the agents: four chats write
# 263 instead of 220 tokens per second. A single chat is faster with drafting (SPEED.md).
LLAMA="${LLAMA:-$HOME/.unsloth/llama.cpp}"
export LD_LIBRARY_PATH="$HOME/.unsloth/studio/unsloth_studio/lib/python3.13/site-packages/nvidia/cu13/lib:$LD_LIBRARY_PATH"
KEY=$(cat ~/LLMs/servers/llm_key.txt)
QWEN="$HOME/.cache/huggingface/hub/models--ISTA-DASLab--Qwen4-35B-A3B-GSQ-RCO-GGUF/snapshots/5ad37d0645bfce69cab202c1077fad1243e25bed/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
# Vision (lets the agent look at its plots with --vision): an mmproj*.gguf file next to
# the model. Found automatically if it is in the same folder; or set MMPROJ=/path/to/file.
MMPROJ="${MMPROJ:-$(ls "$(dirname "$QWEN")"/mmproj*.gguf 2>/dev/null | head -1)}"
VISION=()
if [ -n "$MMPROJ" ]; then VISION=(--mmproj "$MMPROJ"); echo "vision on: $MMPROJ"; else echo "vision off (no mmproj file found)"; fi

DRAFT=(--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-sampling probabilistic)
if [ "${MTP:-on}" = off ]; then DRAFT=(--spec-type none); fi
echo "drafting (MTP) ${MTP:-on}"

"$LLAMA/llama-server" \
  -m "$QWEN" "${VISION[@]}" "${DRAFT[@]}" \
  --host 0.0.0.0 --port "${PORT:-8081}" --alias qwen \
  --api-key "$KEY" \
  --parallel 4 --kv-unified -c 262144 \
  --flash-attn on --no-context-shift \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --fit on --fit-ctx 262144 --fit-target 992 \
  --moe-cache-mib auto --cache-ram 3452 --ctx-checkpoints 5 \
  --jinja --reasoning on \
  --chat-template-kwargs '{"preserve_thinking": true}' \
  --metrics
