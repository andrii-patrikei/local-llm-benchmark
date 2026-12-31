"""The drawing test and the seven hard tasks, without a model."""
import json
import os
import sys

import pytest

AGENTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [AGENTS, os.path.join(AGENTS, "evals")]
import draw_exam  # noqa: E402
import seven_exam  # noqa: E402


def test_right_pictures_pass_and_planted_mistakes_are_seen():
    assert draw_exam.check("none") == 0


def test_every_picture_has_a_text():
    assert set(draw_exam.texts()) == set(draw_exam.TASKS)


def test_seven_tasks_have_texts_and_answers():
    assert set(seven_exam.tasks()) == set(seven_exam.KEY)


@pytest.mark.parametrize("task", list(seven_exam.KEY))
def test_right_answers_pass_and_wrong_ones_do_not(task):
    right = json.loads(json.dumps(seven_exam.KEY[task]))
    assert not seven_exam.compare(task, right)
    for name, v in right.items():
        wrong = [v[0] + 1, *v[1:]] if isinstance(v, list) else v * 1.5 + 1
        assert name in seven_exam.compare(task, {**right, name: wrong})
        assert name in seven_exam.compare(task, {k: w for k, w in right.items() if k != name})
