"""Training list for the second GRPO stage (curriculum C2), from the pass counts written by sample.py.

Keeps every question the adapter has not mastered (fewer than k of k samples correct) and a random share of the
mastered ones, so that they are not forgotten. Only training questions are involved.

    python make_subset.py --counts runs/pr1/counts.csv --output runs/pr1/stage2_ids.txt
"""
import argparse
import random
from pathlib import Path

from common import DIFFICULTIES, read_csv


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--counts', type=Path, required=True, help='counts.csv from sample.py')
    p.add_argument('--output', type=Path, required=True, help='text file, one question id per line')
    p.add_argument('--keep-mastered', type=float, default=0.1, help='share of mastered questions to keep')
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()

    rows = read_csv(a.counts)
    status = {}
    for r in rows:
        c, k = int(r['correct']), int(r['k'])
        status[r['id']] = 'mastered' if c == k else 'unsolved' if c == 0 else 'learning'
    mastered = [r['id'] for r in rows if status[r['id']] == 'mastered']
    kept_mastered = set(random.Random(a.seed).sample(mastered, round(len(mastered) * a.keep_mastered)))
    keep = [r['id'] for r in rows if status[r['id']] != 'mastered' or r['id'] in kept_mastered]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(''.join(i + '\n' for i in keep), encoding='utf-8')

    print(f"{'difficulty':<10} {'mastered':>9} {'learning':>9} {'unsolved':>9} {'kept':>6}")
    keep_set = set(keep)
    for d in DIFFICULTIES + ('all',):
        items = [r for r in rows if d == 'all' or r['difficulty'] == d]
        n = {s: sum(status[r['id']] == s for r in items) for s in ('mastered', 'learning', 'unsolved')}
        print(f"{d:<10} {n['mastered']:>9} {n['learning']:>9} {n['unsolved']:>9} "
              f"{sum(r['id'] in keep_set for r in items):>6}")
    print(f'Wrote {len(keep)} question ids to {a.output} (kept {len(kept_mastered)} of {len(mastered)} mastered)')


if __name__ == '__main__':
    main()
