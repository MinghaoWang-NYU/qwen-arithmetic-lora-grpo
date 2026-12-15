"""Validation metrics, error analysis (step D1), paired comparison of two models and submission checks.

    python evaluate.py metrics --pred runs/a0/val_preds.jsonl --max-new-tokens 64 --show 3
    python evaluate.py compare --a runs/m1/val_preds.csv --b runs/b0/val_preds.csv
    python evaluate.py check --submission runs/m1/submission.csv

metrics works on the .jsonl written next to the predictions by predict.py or by the starter's baseline.py.
baseline.py does not record token counts; with --max-new-tokens they are recounted with the tokenizer, so its
truncation rate is approximate.
"""
import argparse
import math
from collections import defaultdict
from pathlib import Path

from common import DIFFICULTIES, INVALID, data_file, md5, read_csv, read_jsonl, template_of, write_json


def metrics(rows, traces):
    """Accuracy overall, per difficulty and per template, plus diagnostics. rows: labelled questions;
    traces: id -> dict(prediction, completion[, num_tokens, truncated]). Rows without a prediction are skipped."""
    rows = [r for r in rows if r['id'] in traces]
    ok = {r['id']: int(traces[r['id']]['prediction']) == int(r['answer']) for r in rows}
    out = {'n': len(rows)}
    for name in ('all',) + DIFFICULTIES:
        items = [r for r in rows if name == 'all' or r['difficulty'] == name]
        if items:
            correct = sum(ok[r['id']] for r in items)
            out[name] = {'accuracy': correct / len(items), 'correct': correct, 'n': len(items)}
    preds = [traces[r['id']] for r in rows]
    out['invalid_rate'] = sum(int(t['prediction']) == INVALID for t in preds) / len(rows)
    if all(t.get('num_tokens') is not None for t in preds):
        out['truncated_rate'] = sum(bool(t['truncated']) for t in preds) / len(rows)
        out['mean_tokens'] = sum(t['num_tokens'] for t in preds) / len(rows)
    by_template = defaultdict(list)
    for r in rows:
        by_template[template_of(r['expression'])].append(ok[r['id']])
    out['by_template'] = {k: {'accuracy': sum(v) / len(v), 'n': len(v)} for k, v in sorted(by_template.items())}
    return out


def print_metrics(m):
    a = m['all']
    print(f"Validation accuracy: {a['accuracy']:.2%} ({a['correct']}/{a['n']})")
    for d in DIFFICULTIES:
        if d in m:
            print(f"  {d:<6}: {m[d]['accuracy']:.2%} ({m[d]['correct']}/{m[d]['n']})")
    print(f"Invalid or missing FINAL line: {m['invalid_rate']:.2%}")
    if 'truncated_rate' in m:
        print(f"Stopped at the token limit: {m['truncated_rate']:.2%} | mean completion tokens: {m['mean_tokens']:.1f}")
    print('Accuracy by template:')
    for template, v in m['by_template'].items():
        print(f"  {template:<15} {v['accuracy']:.2%} (n={v['n']})")


def show_examples(rows, traces, n):
    """Print n failures and n successes, hardest questions first (used for D1 and for the report examples)."""
    rows = [r for r in rows if r['id'] in traces]
    order = sorted(rows, key=lambda r: -DIFFICULTIES.index(r['difficulty']))
    for title, want in (('Failures', False), ('Successes', True)):
        items = [r for r in order if (int(traces[r['id']]['prediction']) == int(r['answer'])) == want]
        print(f'----- {title}: {min(n, len(items))} of {len(items)} -----')
        for r in items[:n]:
            t = traces[r['id']]
            print(f"[{r['id']}] {r['difficulty']}: {r['expression']} = {r['answer']} | predicted {t['prediction']}")
            print('    ' + t['completion'].strip().replace('\n', '\n    '))


def add_token_counts(traces, max_new_tokens):
    """For baseline.py outputs: recount completion tokens; a completion that reaches the limit counts as truncated."""
    from common import load_tokenizer
    tok = load_tokenizer()
    for t in traces.values():
        n = len(tok(t['completion'], add_special_tokens=False)['input_ids'])
        t['num_tokens'], t['truncated'] = n, n >= max_new_tokens - 1


def compare(a_csv, b_csv, data_csv):
    """Paired comparison on the same questions. A counts as better only if (A right, B wrong) minus
    (A wrong, B right) is at least max(3, 2 * sqrt(sum of both)), an approximation of McNemar's test."""
    gold = {r['id']: int(r['answer']) for r in read_csv(data_csv)}
    a = {r['id']: int(r['answer']) for r in read_csv(a_csv)}
    b = {r['id']: int(r['answer']) for r in read_csv(b_csv)}
    ids = [i for i in gold if i in a and i in b]
    only_a = sum(a[i] == gold[i] and b[i] != gold[i] for i in ids)
    only_b = sum(b[i] == gold[i] and a[i] != gold[i] for i in ids)
    need = max(3.0, 2 * math.sqrt(only_a + only_b))
    if only_a - only_b >= need:
        verdict = 'A is better'
    elif only_b - only_a >= need:
        verdict = 'B is better'
    else:
        verdict = 'no clear difference (within noise)'
    print(f'A = {a_csv}: {sum(a[i] == gold[i] for i in ids)}/{len(ids)} correct')
    print(f'B = {b_csv}: {sum(b[i] == gold[i] for i in ids)}/{len(ids)} correct')
    print(f'A right & B wrong: {only_a} | A wrong & B right: {only_b} | margin needed: {need:.1f} -> {verdict}')
    return {'a_only': only_a, 'b_only': only_b, 'needed': need, 'verdict': verdict}


def check_submission(path, sample=None):
    """Kaggle format: columns id,answer; the ids and their order match sample_submission.csv; integer answers."""
    sample = Path(sample) if sample else data_file('sample_submission.csv')
    with open(path, encoding='utf-8') as f:
        header = f.readline().strip()
    assert header == 'id,answer', f'header must be id,answer, got {header!r}'
    sub, ref = read_csv(path), read_csv(sample)
    assert [r['id'] for r in sub] == [r['id'] for r in ref], f'ids or their order differ from {sample.name}'
    answers = [int(r['answer']) for r in sub]  # raises if any answer is not an integer
    invalid = sum(a == INVALID for a in answers)
    digest = md5(path)
    print(f'Submission OK: {len(sub)} rows, ids match {sample.name}, {invalid} invalid answers (-999999), md5 {digest}')
    return {'rows': len(sub), 'invalid': invalid, 'md5': digest}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    m = sub.add_parser('metrics', help='accuracy and diagnostics of a .jsonl prediction file')
    m.add_argument('--pred', type=Path, required=True)
    m.add_argument('--data', type=Path, default=data_file('validation.csv'))
    m.add_argument('--max-new-tokens', type=int, help='recount tokens for files without token counts (baseline.py)')
    m.add_argument('--show', type=int, default=0, help='print this many failures and successes')
    m.add_argument('--out', type=Path, help='default: <pred stem>_eval.json next to the predictions')
    c = sub.add_parser('compare', help='paired comparison of two prediction CSVs')
    c.add_argument('--a', type=Path, required=True)
    c.add_argument('--b', type=Path, required=True)
    c.add_argument('--data', type=Path, default=data_file('validation.csv'))
    k = sub.add_parser('check', help='check a submission CSV against sample_submission.csv')
    k.add_argument('--submission', type=Path, required=True)
    k.add_argument('--sample', type=Path)
    a = p.parse_args()

    if a.cmd == 'metrics':
        rows = read_csv(a.data)
        traces = {t['id']: t for t in read_jsonl(a.pred)}
        if a.max_new_tokens and any(t.get('num_tokens') is None for t in traces.values()):
            add_token_counts(traces, a.max_new_tokens)
        result = metrics(rows, traces)
        if result['n'] < len(rows):
            print(f"Evaluated {result['n']} of {len(rows)} questions (the others have no prediction).")
        print_metrics(result)
        if a.show:
            show_examples(rows, traces, a.show)
        write_json(a.out or a.pred.with_name(a.pred.stem + '_eval.json'), result)
    elif a.cmd == 'compare':
        compare(a.a, a.b, a.data)
    else:
        check_submission(a.submission, a.sample)


if __name__ == '__main__':
    main()
