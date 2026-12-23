"""Step 3: the small Qwen learns from the examples (LoRA).

Runs with the Python of Unsloth Studio, which has everything (lora.sh does that):

  bash lora.sh train                 # or: bash lora.sh train 2B, bash lora.sh train --epochs 3

What happens, in this order:
  1. The model is loaded and gets small extra tables (rank 16) in the attention and in the feed-forward
     parts. Only these are trained, the model itself stays as it is. Saving them is tried at once.
  2. One example in ten is put aside. They show whether it learns something that also helps on claims it
     has not seen, or only knows its examples by heart.
  3. The longest example is tried first. If the card is too small for it, the longest ones are left out.
  4. Training. After every half epoch the loss on the examples put aside is measured, and the best state is
     kept. Ctrl+C ends the training early, the best state so far is saved.
  5. The tables are saved for llama.cpp, so the exam runs the same base file with and without them.

--plain uses only transformers and peft (slower, more memory): the way out if Unsloth makes trouble.
"""
import argparse
import datetime as dt
import gc
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")          # examples of any length: fewer gaps in the memory
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", os.environ["PYTORCH_ALLOC_CONF"])
os.environ.setdefault("UNSLOTH_BLOCK_COMPILE", "0")          # compiling pays off in long trainings, not in a hundred steps of all lengths
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = os.path.dirname(HERE)
sys.path.insert(0, AGENTS)
from lora.text import SKIP, tokens  # noqa: E402

TABLES = ["q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "gate_proj", "up_proj", "down_proj"]


def load(a):
    if a.plain:
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.base)
        model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32)
        model = model.to("cuda" if torch.cuda.is_available() else "cpu")
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.rank, target_modules=TABLES, task_type="CAUSAL_LM"))
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()                  # the small tables need the exact numbers
        return model, tok
    from unsloth import FastLanguageModel                # before anything else touches transformers
    model, tok = FastLanguageModel.from_pretrained(a.base, max_seq_length=a.max_tokens, load_in_4bit=False, dtype=None)
    model = FastLanguageModel.get_peft_model(model, r=a.rank, lora_alpha=a.rank, lora_dropout=0, bias="none", target_modules=TABLES,
                                             use_gradient_checkpointing="unsloth", random_state=a.seed)
    FastLanguageModel.for_training(model)
    return model, tok


def loss_of(model, ids, labels, piece=512):
    """Mean loss over the tokens that the model writes itself. The word scores are computed in small
    pieces and only for these tokens: a table of 14,000 tokens x 248,000 words would not fit."""
    dev = next(model.parameters()).device
    x, y = torch.tensor([ids], device=dev), torch.tensor(labels[1:], device=dev)
    core = model.get_base_model()
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):              # as every Trainer does it
        h = core.model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).last_hidden_state[0, :-1]
    own = y != SKIP
    h, y = h[own], y[own]
    head = core.get_output_embeddings().weight

    def part(h, y):
        return F.cross_entropy(F.linear(h.to(head.dtype), head).float(), y, reduction="sum")
    total = 0
    for k in range(0, len(y), piece):
        total = total + (checkpoint(part, h[k:k + piece], y[k:k + piece], use_reentrant=False) if torch.is_grad_enabled() else part(h[k:k + piece], y[k:k + piece]))
    return total / len(y)


def card(peak=False):
    if not torch.cuda.is_available():
        return ""
    return f"{(torch.cuda.max_memory_reserved() if peak else torch.cuda.memory_reserved()) / 2 ** 30:.1f} GB on the card"


def fits(model, data):
    """Leaves out the longest examples until one training step fits on the card."""
    data = sorted(data, key=lambda d: len(d["ids"]))
    while data:
        try:
            loss_of(model, data[-1]["ids"], data[-1]["labels"]).backward()
            silent = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
            if silent:
                sys.exit(f"{len(silent)} tables would not learn anything, for example {silent[0]}")
            model.zero_grad(set_to_none=True)
            print(f"The longest example ({len(data[-1]['ids']):,} tokens) fits: at most {card(True) or 'no card here'}.", flush=True)
            return data
        except torch.OutOfMemoryError:
            n = len(data[-1]["ids"])
            print(f"{n:,} tokens are too long for the card.", flush=True)
            data = [d for d in data if len(d["ids"]) < 0.9 * n]
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
    sys.exit("Not even a short example fits. Is another model still on the card? See nvidia-smi.")


@torch.no_grad()
def mean_loss(model, data):
    return sum(loss_of(model, d["ids"], d["labels"]).item() for d in data) / max(1, len(data))


def tables_of(model):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def llama_source(folder):
    """The scripts of llama.cpp that write its file format. A few MB, downloaded once."""
    folder = os.path.expanduser(folder)
    if not os.path.isfile(os.path.join(folder, "convert_lora_to_gguf.py")):
        print("Getting the scripts of llama.cpp (once, a few MB) ...", flush=True)
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse", "https://github.com/ggml-org/llama.cpp", folder], check=True)
        subprocess.run(["git", "-C", folder, "sparse-checkout", "set", "conversion", "gguf-py"], check=True)
    sys.path.insert(0, os.path.join(folder, "gguf-py"))
    return folder


def template_of(file):
    """The chat template inside a model file: how the server turns a conversation into one text."""
    from gguf import GGUFReader
    field = GGUFReader(file).fields["tokenizer.chat_template"]
    return bytes(field.parts[field.data[0]]).decode("utf-8")


def for_llama(model, tok, a, source, folder):
    """Saves the tables twice: for Python, and as one file for llama.cpp. Returns the second."""
    from gguf import GGUFReader
    os.makedirs(folder, exist_ok=True)
    model.save_pretrained(folder)
    tok.save_pretrained(folder)
    size = re.search(r"(\d+(\.\d+)?B)\b", os.path.basename(a.base.rstrip("/")))
    with open(os.path.join(folder, "size.txt"), "w") as f:            # lora.sh loads the right base model
        f.write((size.group(1) if size else "4B") + "\n")
    if os.path.isdir(a.base):
        config = os.path.join(a.base, "config.json")
    else:
        from huggingface_hub import hf_hub_download
        config = hf_hub_download(a.base, "config.json")
    target = os.path.join(folder, "tables.gguf")
    with tempfile.TemporaryDirectory() as base:                       # the script needs nothing else of the model
        shutil.copyfile(config, os.path.join(base, "config.json"))
        done = subprocess.run([sys.executable, os.path.join(source, "convert_lora_to_gguf.py"), folder, "--base", base, "--outfile", target, "--outtype", "f16"],
                              capture_output=True, text=True, encoding="utf-8", errors="replace")
    if done.returncode:
        sys.exit("The tables could not be written for llama.cpp:\n" + (done.stdout + done.stderr)[-3000:])
    inside, trained = len(GGUFReader(target).tensors), sum(p.requires_grad for p in model.parameters())
    if inside != trained:
        sys.exit(f"Only {inside} of {trained} tables arrived in {target}.")
    return target


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--examples", default=os.path.join(AGENTS, "runs", "lora", "examples.jsonl"))
    ap.add_argument("--base", default="unsloth/Qwen3.5-4B")
    ap.add_argument("--out", default="", help="folder of the result")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--rate", type=float, default=2e-4, help="learning rate at its highest")
    ap.add_argument("--batch", type=int, default=4, help="examples per step")
    ap.add_argument("--max-tokens", type=int, default=15000)
    ap.add_argument("--aside", type=float, default=0.1, help="share of the examples that is only used to check")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--try-only", action="store_true", help="load everything, try the longest example, train nothing")
    ap.add_argument("--plain", action="store_true")
    ap.add_argument("--exam-file", default="", help="the model file of the exam (.gguf): its chat template is used for the training too")
    ap.add_argument("--llama-source", default="~/LLMs/llama.cpp-source", help="where the scripts of llama.cpp are or will be")
    a = ap.parse_args()
    start, stamp = time.time(), dt.datetime.now().strftime("%Y%m%d-%H%M")
    a.out = os.path.expanduser(a.out or f"~/LLMs/models/small/lora_{stamp}")
    with open(a.examples, encoding="utf-8") as f:
        raw = [json.loads(x) for x in f]
    if len(raw) < 2:
        sys.exit("There are not enough examples yet: bash lora.sh examples")
    source = llama_source(a.llama_source)                # what could go wrong at the end is tried now
    model, tok = load(a)
    tok = getattr(tok, "tokenizer", tok)                 # models that can see come with a processor around it
    if a.exam_file:
        tok.chat_template = template_of(os.path.expanduser(a.exam_file))
    size = sum(p.numel() for p in model.parameters() if p.requires_grad), sum(p.numel() for p in model.parameters())
    print(f"{a.base}: {size[0] / 1e6:.1f} million numbers are trained, {size[0] / size[1]:.1%} of the model. {card()}", flush=True)
    with tempfile.TemporaryDirectory() as trial:
        for_llama(model, tok, a, source, trial)
    print("Writing the tables for llama.cpp works.", flush=True)
    data = []
    for e in raw:
        ids, labels = tokens(e, tok)
        data.append({"id": e["id"], "verdict": e["verdict"], "ids": ids, "labels": labels})
    data = [d for d in data if len(d["ids"]) <= a.max_tokens]
    rng = random.Random(a.seed)
    rng.shuffle(data)
    n = max(1, round(a.aside * len(data)))
    aside, data = data[:n], data[n:]
    model.train()
    data = fits(model, data)
    longest = len(data[-1]["ids"])
    aside = [d for d in aside if len(d["ids"]) <= longest] or data[:1]
    own = sum(y != SKIP for d in data for y in d["labels"]) / sum(len(d["ids"]) for d in data)
    print(f"{len(data)} examples to learn from, {len(aside)} put aside, {sum(len(d['ids']) for d in data):,} tokens, {own:.0%} of them written by the big Qwen.", flush=True)
    if a.try_only:
        return
    steps = max(1, math.ceil(a.epochs * len(data) / a.batch))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.rate, weight_decay=0.01)
    warm = min(5, max(1, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    log = {"started": stamp, "settings": {k: v for k, v in vars(a).items() if k not in ("examples", "out", "llama_source", "exam_file")}, "trained_numbers": size[0],
           "examples": [d["id"] for d in data], "aside": [d["id"] for d in aside], "longest": longest, "steps": [], "checks": []}
    best = (mean_loss(model, aside), 0, tables_of(model))
    log["checks"].append([0, round(best[0], 4)])
    print(f"Before the training: loss {best[0]:.3f} on the examples put aside. {steps} steps follow.", flush=True)
    check, order, t0 = max(1, round(len(data) / a.batch / 2)), [], time.time()
    try:
        for s in range(1, steps + 1):
            loss = 0
            for _ in range(a.batch):
                if not order:
                    order = rng.sample(range(len(data)), len(data))
                d = data[order.pop()]
                try:
                    part = loss_of(model, d["ids"], d["labels"]) / a.batch
                    part.backward()
                    loss += part.item()
                except torch.OutOfMemoryError:           # rare: it fitted before, but memory got fragmented
                    print(f"   {d['id']} did not fit this time, left out of this step", flush=True)
                    gc.collect()
                    torch.cuda.empty_cache()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            log["steps"].append(round(loss, 4))
            print(f"step {s} of {steps}: loss {loss:.3f}, {(time.time() - t0) / s * (steps - s) / 60:.0f} min left", flush=True)
            if s % check == 0 or s == steps:
                now = mean_loss(model, aside)
                log["checks"].append([s, round(now, 4)])
                print(f"   on the examples put aside: {now:.3f}{'  (best so far)' if now < best[0] else ''}", flush=True)
                if now < best[0]:
                    best = (now, s, tables_of(model))
    except KeyboardInterrupt:
        print("\nStopped early.", flush=True)
        log["stopped"] = True
        if not best[1]:
            sys.exit("Nothing was better than the untrained model yet, so nothing is saved.")
    for n_, p in model.named_parameters():
        if n_ in best[2]:
            p.data.copy_(best[2][n_])
    log.update(best_step=best[1], minutes=round((time.time() - start) / 60, 1), card=card(True), torch=torch.__version__)
    file = for_llama(model, tok, a, source, a.out)
    out = os.path.join(AGENTS, "results", "lora")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"train_{stamp}.json"), "w", encoding="utf-8", newline="\n") as f:
        f.write("{\n" + ",\n".join(f" {json.dumps(k)}: {json.dumps(v)}" for k, v in log.items()) + "\n}\n")
    print(f"\nLoss on the examples put aside: {log['checks'][0][1]:.3f} before, {best[0]:.3f} after (step {best[1]}). {log['minutes']} minutes, {card(True)}")
    print(f"Saved: {file}\nThe exam: bash lora.sh exam {file}")


if __name__ == "__main__":
    main()
