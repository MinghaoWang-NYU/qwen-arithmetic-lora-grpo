"""Fixed prompt templates P0-P3. The chosen template is used both for GRPO training and for inference, and only the
expression is filled in (never the row id or the difficulty label).

    python prompts.py      # prints every template for one example question
"""

# P0: the starter template from reward.py (the baseline and the control in prompt screening)
P0 = ('Calculate {expression}. Use standard order of operations. Show brief working if helpful. '
      'End with a separate line FINAL: followed by the integer answer. For example: FINAL: 42')

# P1: fixes how each step is written
P1 = ('Calculate {expression}.\n'
      'Work inside parentheses first, then multiplication, then addition and subtraction from left to right.\n'
      'Write one step per line in the form "a op b = c".\n'
      'End with a separate last line FINAL: followed by the integer answer, and write nothing after it. '
      'For example: FINAL: 42')

# P2: P1 plus a way to split two-digit multiplications (aimed at the nn * nn - nn questions)
P2 = P1.replace('right.\n', 'right.\nTo multiply by a two-digit number, split it into tens and ones, '
                            'multiply each part, then add the two products.\n', 1)

# P3: P1 with a custom system message (without one, Qwen's chat template adds its default system prompt)
SYSTEM_P3 = 'You are a careful arithmetic assistant. Keep the working short.'

PROMPTS = {'P0': (None, P0), 'P1': (None, P1), 'P2': (None, P2), 'P3': (SYSTEM_P3, P1)}


def messages(expression, prompt='P0'):
    if prompt not in PROMPTS:
        raise ValueError(f'Unknown prompt {prompt!r}; choose one of {sorted(PROMPTS)}')
    system, user = PROMPTS[prompt]
    head = [{'role': 'system', 'content': system}] if system else []
    return head + [{'role': 'user', 'content': user.format(expression=expression)}]


if __name__ == '__main__':
    from common import STARTER  # noqa: F401  (makes the starter reward.py importable)
    import reward
    assert messages('47 + 38', 'P0') == reward.messages('47 + 38'), 'P0 must equal the starter template'
    for name in PROMPTS:
        print(f'===== {name} =====')
        for m in messages('(43 - 17) * 6', name):
            print(f"[{m['role']}]\n{m['content']}")
    print('P0 matches the starter template.')
