"""From a solved claim to training text: exactly what the server shows the small model, and which part of it
the model has to write by itself.

Only the parts that the model writes are learned (its thoughts, its scripts, its verdict). The task, the
outputs of the scripts and the rules are only read. The text comes from the chat template of the small
model itself, the same one that llama-server uses, so training and exam look the same.
"""
SKIP = -100                                          # PyTorch's sign for "do not learn this token"


def pieces(example, render):
    """[(text, learn it?)] of one example. render(messages, tools, add_generation_prompt) -> text."""
    m, tools = example["messages"], example["tools"]
    out, done = [], ""
    for k, msg in enumerate(m):
        if msg["role"] != "assistant":
            continue
        before = render(m[:k], tools, True)                       # ends where the model starts to write
        after = render(m[:k + 1], tools, False)
        if not before.startswith(done) or not after.startswith(before):
            raise ValueError(f"{example['id']}: the template rewrites earlier turns, so this cannot be one text")
        own = after[len(before):].rstrip("\n")                     # up to the end sign of the turn
        out += [(before[len(done):], False), (own, True)]
        done = before + own
    return out


def tokens(example, tok):
    """(input_ids, labels) of one example for the tokenizer of the small model."""
    def render(messages, tools, start):
        return tok.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=start, **({"enable_thinking": True} if start else {}))
    ids, labels = [], []
    for text, learn in pieces(example, render):
        t = tok(text, add_special_tokens=False)["input_ids"]
        ids += t
        labels += t if learn else [SKIP] * len(t)
    return ids, labels
