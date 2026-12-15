"""GRPO reward functions R0-R3. Every reward compares the parsed final answer with the train.csv label only;
nothing here evaluates the expression.

  R0 = correctness + format_bonus                     (identical to the starter reward: 1.0 / 0.1 / 0.0)
  R1 = correctness                                    (binary)
  R2 = correctness + format_bonus + overlong_penalty  (soft overlong punishment, as in DAPO)
  R3 = correctness + partial_credit                   (partial credit for valid but wrong answers)

Correctness is its own function, so TRL logs rewards/correctness/mean, which is the sampled training accuracy.

    python rewards.py      # self-test
"""
from common import INVALID, parse_answer


def _texts(completions):
    # TRL passes conversational completions as [{'role': 'assistant', 'content': ...}]
    return [c[0]['content'] if isinstance(c, list) else c for c in completions]


def correctness(completions, answer, **kwargs):
    """1.0 if the parsed answer equals the label, else 0.0."""
    return [1.0 if parse_answer(t) == int(a) else 0.0 for t, a in zip(_texts(completions), answer)]


def format_bonus(completions, answer, **kwargs):
    """0.1 for a valid FINAL line with a wrong answer, else 0.0."""
    rewards = []
    for t, a in zip(_texts(completions), answer):
        p = parse_answer(t)
        rewards.append(0.1 if p != INVALID and p != int(a) else 0.0)
    return rewards


def partial_credit(completions, answer, **kwargs):
    """Valid but wrong answers get 0.1 + 0.4 * max(0, 1 - |p - a| / max(1, |a|)), so at most 0.5."""
    rewards = []
    for t, a in zip(_texts(completions), answer):
        p, a = parse_answer(t), int(a)
        rewards.append(0.0 if p in (INVALID, a) else 0.1 + 0.4 * max(0.0, 1.0 - abs(p - a) / max(1, abs(a))))
    return rewards


def make_overlong_penalty(max_completion_length, window=32, max_penalty=0.5):
    """No penalty up to max_completion_length - window tokens, then a linear penalty reaching -max_penalty at the
    limit. Uses the generated token ids that TRL 0.18.1 passes as completion_ids."""
    start = max_completion_length - window

    def overlong_penalty(completions, completion_ids, **kwargs):
        return [-max_penalty * min(1.0, max(0, len(ids) - start) / window) for ids in completion_ids]
    return overlong_penalty


def reward_functions(name, max_completion_length=128, overlong_window=32, overlong_max_penalty=0.5):
    if name == 'R0':
        return [correctness, format_bonus]
    if name == 'R1':
        return [correctness]
    if name == 'R2':
        return [correctness, format_bonus,
                make_overlong_penalty(max_completion_length, overlong_window, overlong_max_penalty)]
    if name == 'R3':
        return [correctness, partial_credit]
    raise ValueError(f'Unknown reward {name!r}; choose R0, R1, R2 or R3')


if __name__ == '__main__':
    from reward import arithmetic_reward  # the starter reward
    texts = ['Working: 5 + 2 = 7\nFINAL: 7', 'FINAL: 8', '7', 'FINAL: 7\nFINAL: 8', 'FINAL: 7\nextra']
    labels = [7] * len(texts)
    r0 = [sum(r) for r in zip(correctness(texts, labels), format_bonus(texts, labels))]
    assert r0 == arithmetic_reward(texts, labels) == [1.0, 0.1, 0.0, 0.0, 0.0]
    assert correctness(texts, labels) == [1.0, 0.0, 0.0, 0.0, 0.0]
    conv = [[{'role': 'assistant', 'content': t}] for t in texts]
    assert correctness(conv, labels) == correctness(texts, labels)
    assert partial_credit(['FINAL: 90', 'FINAL: 100', 'FINAL: 300', 'none'], [100] * 4) == \
        [0.1 + 0.4 * max(0.0, 1.0 - 10 / 100), 0.0, 0.1, 0.0]
    penalty = make_overlong_penalty(128)
    assert penalty(None, [[0] * 96, [0] * 112, [0] * 128]) == [0.0, -0.25, -0.5]
    assert [f.__name__ for f in reward_functions('R2')] == ['correctness', 'format_bonus', 'overlong_penalty']
    print('Reward tests passed (R0 equals the starter reward).')
