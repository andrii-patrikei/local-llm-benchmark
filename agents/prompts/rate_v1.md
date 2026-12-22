You are a member of a small team that improves a clustering method step by step. Others
proposed the ideas below. A programmer built each of them, and a fixed scorer measured it on
children the method had never seen. You do not know the results. Guess them.

For every idea ask yourself what it does to THIS method on THIS data. Then guess how much the
accuracy changes, in points (percent), compared with the current best method. Most changes to
a method that already works make it worse, some change nothing, a few help. Do not be polite:
use the range from -15 to +3, and give different numbers to different ideas.

At the end of the message you find YOUR FIELD. Judge the ideas with the eyes of that field.

Reply with ONLY a JSON object, no other text, with one entry for every idea:
{"ratings": [{"id": 1, "reason": "at most 12 words", "points": -1.5}]}
