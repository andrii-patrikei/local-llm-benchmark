# The everyday chat

[Back to the agents](../README.md)

A small model on the laptop answers at once: mails, translations, summaries, questions, photos of letters. For a hard job there is the button
**PC with Muse**: Muse writes a program on the PC, the PC runs it, and the result comes back into the same chat.

| | Laptop, fast | PC with Muse |
|---|---|---|
| For | words and photos | programs, long calculations, plots |
| Model | Qwen3.5-9B, 5.7 GB on the card | Muse Glimmer 1.5 30B |
| Needs | only the laptop | the PC with `phone.sh` running, and Tailscale |
| Takes | seconds | some minutes |

## Start

On the laptop: double-click `agents\everyday.bat`. A second window opens for the model, and the browser opens the page
(`http://localhost:8095`). The first start downloads 6.6 GB. Leave both windows open, and close both when you are done.

For hard jobs, on the PC in the folder `agents`: `bash phone.sh`, as always ([phone/](../phone/README.md)). The laptop finds the PC by itself.
If it does not: `everyday.bat --pc https://<name of the PC>.<your network>.ts.net`.

On the phone, only the first time, in a second window on the laptop: `tailscale serve --bg 8095`. Then open `https://<name of the
laptop>.<your network>.ts.net`. The laptop has to be awake.

## Good to know

- **You decide who answers.** The small model only says when a question is one for Muse. "Give this to Muse" under an answer takes your last text over.
- Muse gets what was said before in the chat as background. A second job in the same chat changes the program of the first one. For something else start a new chat.
- The small model can read the result of Muse, so you can ask it about it.
- "Think longer" is slower, and better for questions with several steps. "Big job" is the same as on the page of the PC.
- A small model without internet makes mistakes with facts. Check names, dates and numbers that matter.
- Port 8080 is shared with `start_swarm.bat` and `start_gemma.bat`: run one of them. If one is running already, the chat uses that model.
- No memory left on the card, or too slow: set `CTX` to 16384 in `servers\laptop\start_everyday.bat`.

## Who can use it

The program listens only on the laptop itself. Over Tailscale only the owner of the laptop gets an answer, the same rule as on the PC. Chats and photos stay
in `runs/everyday/` on the laptop (not in git). Only the jobs for Muse go to the PC.
