# The PC on the phone

[Back to the agents](../README.md)

Type a prompt on the phone. The PC loads the model that you picked, the model writes the program, runs it and repairs it, and the
phone shows the pictures, the numbers and the code. The evals of this repository have buttons too.

## Start

On the PC, in the folder `agents`. Leave the window open:

```bash
bash phone.sh
```

Only the first time, in a second window. It hands the page to your own devices, and it is still there after a restart:

```bash
sudo tailscale serve --bg 8090
```

If this prints a link, open it and allow HTTPS for your network. Then open the address that `phone.sh` has printed
(`https://<name of the PC>.<your network>.ts.net`) on the phone, with Tailscale switched on. "Add to Home Screen" in the browser
makes it look like an app.

Ctrl+C or closing the window ends it and takes the model off the card. The PC does not go to sleep while it runs.

## What happens with a prompt

1. **Load.** One model at a time fits on the card. If you pick another one, the first one is stopped. After 30 minutes without
   work the card is freed.
2. **Build.** The model gets an empty folder, a shell and, if it has them, its eyes ([builder.py](../builder.py), the same as in
   the code exam, [prompt](../prompts/builder_free_v2.md)). You see every step live, and Stop ends it at once.
3. **Run from zero.** Plain code copies only the program files into a new folder and starts `run.sh` there. What the page shows
   comes from this run. If it fails, the job counts as failed, no matter what the model says.

**Change it** goes on with the program: the model gets the files, everything that was asked before, and the last error.
With **several models** every one gets the same prompt, to compare them.

## Another model: one entry

[models.json](models.json) is the list. An entry has a name and the line that starts the server. Any GGUF file on Hugging Face works, as far as the
llama.cpp on the PC knows the model:

```json
"new": {
  "name": "New 9B", "about": "shown above the buttons", "alias": "new", "ram_gb": 20,
  "start": "ALIAS=new REPO=somebody/New-9B-GGUF FILE=New-9B-Q4_K_M.gguf EYE_FILE=mmproj-BF16.gguf EYES=ram CTX=65536 bash servers/pc/start_small.sh"
}
```

- `alias` must be the same as in the start line, so the program knows who answers. `ram_gb` is what a big job may take next to this model,
  `context` the length of one chat (60,000 tokens if nothing is said).
- **A model on the laptop** has no start line but a `part`: the part of `config.json` with its address. Start it on the laptop
  yourself. Its programs still run on the PC, in the sandbox, and it can work while the card of the PC is busy.

## Big jobs

| | While the model works | Last run | Last run of a big job |
|---|---|---|---|
| Memory | 4 GB | 4 GB | what is free minus 2 GB, at most `ram_gb` |
| Threads | 8 | 8 | 16 |
| Time for one command | 5 minutes | 5 minutes | 60 minutes |

For a big job the model builds and tests a small version (`bash run.sh small`), and only the last run makes the full size. Set the
clock limit before (`python machine.py --limit 4.6`), the page says when it is missing.

## Tests

| Button | Starts |
|---|---|
| Code exam | `evals/code_exam.py --tries 1`: 8 programs. Results that are already there stay |
| Review exam | `evals/review_exam.py`: 57 programs to check, 24 of them with one hidden mistake |
| Hard exam | `evals/hard_exam.py`: eight hard tasks in C++ and Julia. With Muse it writes 32 programs and checks them, after that with Qwen it only checks them |
| Libraries, easy tasks | `evals/help_exam.py --exam code --ways short short_library`: do Stack Overflow, Wikipedia and the manuals help? 24 programs without and 24 with them |
| Libraries, hard tasks | the same with the 32 programs of the hard exam. The hard exam has to be done first |
| Eye test | `evals/plot_exam.py`: 48 pictures, half of them with a mistake |

They run as always, only with the picked model in the place of the coder. The results are in `results/evals`, save them in git on the PC.

## Other programs can use it too

The page has a small API. On the PC, or over Tailscale with the address of the phone:

```bash
curl localhost:8090/api/jobs -H 'X-Phone: 1' -d '{"text": "Draw a sine curve", "models": ["muse"]}'     # {"ids": ["20261224-101500"]}
curl localhost:8090/api/jobs/20261224-101500                                                          # state, steps, result, files
curl localhost:8090/files/20261224-101500/again/sine.png -o sine.png
```

## Who can use it

- The program listens only on the PC itself (`127.0.0.1`). `tailscale serve` passes on what comes from your network and adds who is
  asking. Only the owner of the PC gets an answer, so there is no password to type. Guests and requests from the internet get nothing.
- What a model has written runs in the [sandbox](../README.md#safety): no network, no home folder. Without the sandbox the program does not start.
- Pages and drawings that a model has made are shown in a locked frame: they cannot reach this program or the internet.

Everything about a job is in `runs/phone/<time>/` (not in git): `job.json`, `transcript.md`, `work/` and `again/`. Delete old folders whenever you like.

## Not there yet

A message on the phone when a job is done, a start by itself after a restart of the PC, building three times and comparing the results.
