# Cloud models in the place of Qwen: the plan, written before the first idea (Dec 22, 2026)

Question (Andrii): how do Haiku, Sonnet and Opus generate ideas and test them, compared with the local setup?

Same for all: the start (method and history right before block 3 of Dec 22, commit 5a6632e), the prompts (made by the same
functions), the order of the expert roles (block 3), two ideas per call, 14 tool calls and three looks per idea, the judge, the
search seeds, the fresh seeds and the rule for keeping an idea.

Different: one agent writes the ideas and builds them (locally one Qwen writes, three others build). Ideas are built one after the
other, so every idea sees the results of all earlier ones. Repeats in other words are not filtered out (locally Qwen did that), only
nearly equal texts.

Each model: 10 calls, 20 ideas. Compared with the first 20 ideas of Qwen in block 3 (the same 10 prompts) and with all 90.

What is counted
1. Main result: the last method that each model has kept, against the start, on ten seeds that nobody has used (9200 to 9209),
   all five feature sets, 54 children.
2. The same methods once on the 27 locked children (look 6, written into the log), next to the last method of the local loop.
3. Hits (better on the search seeds and on fresh seeds by more than two standard errors) and kept ideas (three).
4. Ideas that were dropped, crashed or came out worse; repeats; tokens and time.

Twenty ideas are few. A difference in the number of hits counts only if it would be rare by luck.
Tue Dec 22 17:46:05 -08 2026

## Added at 19:10, before it was run: is it the idea or the building?

The first four ideas of Opus, only their texts, are built by Sonnet and by Haiku, each on the same method that Opus had at that moment, with
the same limits and the same fresh seeds. If they reach the same gains, a smaller builder (such as the local Qwen) is enough and only the ideas
have to come from a large model.

Time: Opus needs about 15 to 20 minutes per idea, so it will not reach 20 ideas tonight. The models are then compared at the same number of
ideas, too.

## Notes while it ran

- 19:42: idea 117 of Haiku trained its maps in pure Python (17 s per child split instead of 0.4 s). Its second test was run with a compiled
  twin that gives the same bits (`engine/fast/check.py`), otherwise it would have blocked one of the two cores for hours.
- 19:58: the judge got a compiled k-means, 260 of 260 random cases and one stored look equal to the last bit (`engine/fastlab`). The models still
  see the lab as it is.
- 20:22: a restart of the computer behind the session stopped the agents that were working. They went on from their saved state.
- 20:35: Haiku and Sonnet wrote different programs for the ideas of Opus, but the same method: the same groups in 10 of 10 splits for the
  first three ideas.
21:04 look 6 at the 27 locked children: start, haiku, sonnet, opus (idea 109), qwen (idea 380), seeds 301 to 320
