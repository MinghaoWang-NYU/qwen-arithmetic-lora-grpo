"""Sample k completions per training question, with the frozen base model or with an adapter.

Used for prompt screening (step P1), pass rates before stage 2 (PR1) and the optional SFT data (S1). Sampling uses
the GRPO training settings of TRL 0.18.1 (temperature 0.9 by default, top_p 1.0, no top-k, no repetition penalty).
Only training questions and training labels are used.

    python sample.py --prompt P1 --per-template 50 --k 8 --greedy --output runs/p1_screen/P1
    python sample.py --adapter runs/m1/adapter --k 8 --output runs/pr1

Writes samples.jsonl (every sample), counts.csv (correct samples per question), greedy.jsonl (with --greedy) and
summary.json, whose learnable_fraction is the share of questions with some but not all samples correct: the only
questions that give GRPO a gradient.
"""
import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path

from common import (DIFFICULTIES, INVALID, chat_texts, data_file, generate, load_model, load_tokenizer,
                    parse_answer, pick_prompt, read_csv, template_of, write_csv, write_json, write_jsonl)
from evaluate import metrics


def stratified(rows, per_template, seed):
    """per_template questions from each template (all of them if a template has fewer), in file order."""
    groups = defaultdict(list)
    for r in rows:
        groups[template_of(r['expression'])].append(r)
    rng = random.Random(seed)
    keep = set()
    for items in groups.values():
        keep.update(r['id'] for r in rng.sample(items, min(per_template, len(items))))
    return [r for r in rows if r['id'] in keep]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, default=data_file('train.csv'))
    p.add_argument('--output', type=Path, required=True, help='output folder')
    p.add_argument('--adapter', type=Path)
    p.add_argument('--prompt', help="P0-P3 or @prompt; default: the adapter's training prompt, else decisions.json")
    p.add_argument('--per-template', type=int, default=0, help='use N questions per template (0 = all questions)')
    p.add_argument('--k', type=int, default=8, help='samples per question')
    p.add_argument('--temperature', type=float, default=0.9)
    p.add_argument('--max-new-tokens', type=int, default=128)
    p.add_argument('--batch', type=int, default=8, help='questions per generate call (k sequences each)')
    p.add_argument('--greedy', action='store_true', help='also run one greedy pass (prompt screening)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--dtype', default='auto', choices=['auto', 'bf16', 'fp16', 'fp32'])
    p.add_argument('--limit', type=int, default=0, help='only the first N selected questions (debugging)')
    a = p.parse_args()

    import torch
    prompt = pick_prompt(a.prompt, a.adapter)
    rows = read_csv(a.data)
    if a.per_template:
        rows = stratified(rows, a.per_template, a.seed)
    if a.limit:
        rows = rows[:a.limit]
    tok = load_tokenizer()
    model, dtype = load_model(a.dtype, a.adapter)
    model.eval()
    texts = chat_texts(tok, [r['expression'] for r in rows], prompt)
    prompt_tokens = [len(t) for t in tok(texts, add_special_tokens=False)['input_ids']]
    print(f'{len(rows)} questions | adapter: {a.adapter or "none (frozen base)"} | prompt {prompt} | k={a.k} | '
          f'temperature {a.temperature} | max_new_tokens {a.max_new_tokens} | longest prompt {max(prompt_tokens)} tokens')
    a.output.mkdir(parents=True, exist_ok=True)
    summary = {'prompt': prompt, 'adapter': a.adapter.as_posix() if a.adapter else None, 'n_questions': len(rows),
               'k': a.k, 'temperature': a.temperature, 'max_new_tokens': a.max_new_tokens, 'seed': a.seed,
               'prompt_tokens_max': max(prompt_tokens)}

    if a.greedy:
        print('Greedy pass')
        outs = generate(model, tok, texts, a.max_new_tokens, a.batch * a.k)
        traces = {r['id']: {'id': r['id'], 'prediction': parse_answer(o['completion']), **o} for r, o in zip(rows, outs)}
        write_jsonl(a.output / 'greedy.jsonl', [traces[r['id']] for r in rows])
        summary['greedy'] = metrics(rows, traces)

    print(f'Sampling {a.k} completions per question')
    torch.manual_seed(a.seed)
    outs = generate(model, tok, texts, a.max_new_tokens, a.batch, sample=True, temperature=a.temperature, k=a.k)
    samples, counts = [], []
    for qi, r in enumerate(rows):
        n_ok = n_valid = 0
        for i in range(a.k):
            o = outs[qi * a.k + i]
            pred = parse_answer(o['completion'])
            ok = pred == int(r['answer'])
            n_ok += ok
            n_valid += pred != INVALID
            samples.append({'id': r['id'], 'expression': r['expression'], 'difficulty': r['difficulty'],
                            'answer': int(r['answer']), 'i': i, 'prediction': pred, 'correct': ok, **o})
        counts.append({'id': r['id'], 'difficulty': r['difficulty'], 'template': template_of(r['expression']),
                       'k': a.k, 'correct': n_ok, 'valid': n_valid})
    write_jsonl(a.output / 'samples.jsonl', samples)
    write_csv(a.output / 'counts.csv', counts, ['id', 'difficulty', 'template', 'k', 'correct', 'valid'])

    def shares(items):
        n = max(1, len(items))
        return {'learnable': sum(0 < c['correct'] < a.k for c in items) / n,
                'mastered': sum(c['correct'] == a.k for c in items) / n,
                'unsolved': sum(c['correct'] == 0 for c in items) / n,
                'sample_accuracy': sum(c['correct'] for c in items) / (n * a.k)}
    all_shares = shares(counts)
    summary.update({
        'sampled': {'accuracy': sum(s['correct'] for s in samples) / len(samples),
                    'invalid_rate': sum(s['prediction'] == INVALID for s in samples) / len(samples),
                    'truncated_rate': sum(s['truncated'] for s in samples) / len(samples),
                    'mean_tokens': sum(s['num_tokens'] for s in samples) / len(samples)},
        'learnable_fraction': all_shares['learnable'], 'mastered_fraction': all_shares['mastered'],
        'unsolved_fraction': all_shares['unsolved'],
        'pass_counts': {str(c): n for c, n in sorted(Counter(c['correct'] for c in counts).items())},
        'by_difficulty': {d: shares([c for c in counts if c['difficulty'] == d]) for d in DIFFICULTIES},
    })
    write_json(a.output / 'summary.json', summary)

    if a.greedy:
        g = summary['greedy']
        print(f"Greedy: accuracy {g['all']['accuracy']:.2%} | invalid {g['invalid_rate']:.2%} | "
              f"at token limit {g['truncated_rate']:.2%} | mean tokens {g['mean_tokens']:.1f}")
    s = summary['sampled']
    print(f"Samples: accuracy {s['accuracy']:.2%} | invalid {s['invalid_rate']:.2%} | at token limit "
          f"{s['truncated_rate']:.2%} | mean tokens {s['mean_tokens']:.1f}")
    print(f"Questions: learnable {summary['learnable_fraction']:.2%} | mastered {summary['mastered_fraction']:.2%} | "
          f"unsolved {summary['unsolved_fraction']:.2%}")
    for d, v in summary['by_difficulty'].items():
        print(f"  {d:<6} learnable {v['learnable']:.2%} | mastered {v['mastered']:.2%} | unsolved {v['unsolved']:.2%}")
    print(f'Saved samples, counts and summary in {a.output}')


if __name__ == '__main__':
    main()
