#!/bin/bash
# The PC on the phone: type a prompt there, and the PC builds the program, runs it and shows what came out (phone/README.md).
# Run on the PC, from the agents folder, and leave the window open:
#
#   bash phone.sh
#
# It prints the address for the phone. Ctrl+C ends it and stops the model too.
cd "$(dirname "$0")" || exit 1
[ -f ~/.venvs/agents/bin/activate ] && source ~/.venvs/agents/bin/activate
exec python phone/server.py "$@"
