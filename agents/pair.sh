#!/bin/bash
# Two languages: Muse solves a task in two languages, plain code compares the numbers. See pair.py. On the PC:
#   bash pair.sh examples/precision.md                     C++ and Python
#   bash pair.sh my_task.md data.csv --languages julia r   with a file, in other languages
#   bash pair.sh --log                                     where did the languages disagree so far? Needs no model
# It starts Muse and stops it at the end, so stop any other model first. Ctrl+C ends it, the same line goes on.
here="$(cd "$(dirname "$0")" && pwd)"
if [ "$1" = --log ] || [ ! -f "$1" ]; then
  [ -f ~/.venvs/agents/bin/activate ] && source ~/.venvs/agents/bin/activate
  exec python "$here/pair.py" "$@"
fi
args=()
for a in "$@"; do [ -f "$a" ] && a="$(realpath "$a")"; args+=("$a"); done
EXAM="${PAIR:-pair.py}" MUSE_CTX=262144 MUSE_CHAT=85000 exec bash "$here/exam.sh" muse "${args[@]}"
