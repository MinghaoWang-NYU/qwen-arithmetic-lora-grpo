"""Results table, training-reward plots and run-time estimates.

    python report.py table                                      # results/results_table.md and .csv
    python report.py rewards --runs runs/lr1 runs/lr2 --out runs/lr_rewards.png
    python report.py rewards --pipeline runs/m2 --out final/reward_curve.png   # M1 then M2, steps chained
    python report.py estimate --stats runs/t1/stats.json         # hours per planned run from the measured s/step
"""
import argparse
from pathlib import Path

from common import CONFIGS, RESULTS, ROOT, RUNS, load_config, read_json, write_csv

ORDER = ['a0', 'b0', 'a1', 't1', 'lr1', 'lr2', 'lr3', 'lr4', 'm1', 'v1_l0_a', 'v1_l0_b', 'm2', 'f2_m1', 'f2_m2',
         'v3', 'v2', 'l2', 's1_sft', 's1_m1', 's1_m2']
DESCRIPTIONS = {'a0': 'A0: frozen base, starter prompt, 64 tokens (baseline.py)',
                'b0': 'B0: supplied GRPO baseline as is (baseline.py, 150 steps)',
                'a1': 'A1: frozen base, chosen prompt, 128 tokens'}
LABELS = {'reward': 'Mean sampled reward', 'rewards/correctness/mean': 'Sampled training accuracy',
          'frac_reward_zero_std': 'Share of groups with identical rewards'}
ALL_LINEAR = {'q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'}
PRIORITIES = ['required', 'high', 'medium', 'low', 'conditional']


def pipeline(run):
    """The run preceded by the runs whose adapter it continued (init_adapter in config.json)."""
    runs = [Path(run)]
    while True:
        init = read_json(runs[0] / 'config.json', {}).get('init_adapter')
        if not init:
            return runs
        previous = ROOT / Path(init).parent
        if previous in runs or not previous.is_dir():
            return runs
        runs.insert(0, previous)


def lora_text(run):
    lora = read_json(run / 'stats.json', {}).get('lora')
    if not lora:
        adapter = read_json(run / 'adapter' / 'adapter_config.json')
        if not adapter:
            return '-'
        lora = {'r': adapter['r'], 'lora_alpha': adapter['lora_alpha'], 'target_modules': adapter['target_modules'],
                'rank_pattern': adapter.get('rank_pattern') or {}}
    targets = lora['target_modules']
    targets = [targets] if isinstance(targets, str) else targets
    names = 'all linear' if set(targets) >= ALL_LINEAR or targets == ['all-linear'] else \
        ','.join(t.replace('_proj', '') for t in sorted(targets))
    extra = ''.join(f", {k.replace('_proj', '')} r={v}" for k, v in (lora.get('rank_pattern') or {}).items())
    return f"{names}, r={lora['r']}{extra}, alpha={lora['lora_alpha']}"


def train_seconds(run):
    stats = read_json(run / 'stats.json', {})
    return stats.get('train_seconds_total', stats.get('seconds'))  # baseline.py writes 'seconds'


def cmd_table(a):
    kaggle = read_json(RESULTS / 'kaggle_scores.json', {})
    dirs = [d for d in RUNS.iterdir() if d.is_dir() and (d / 'val_preds_eval.json').is_file()] if RUNS.is_dir() else []
    dirs = [d for d in dirs if not d.name.startswith('r00')]
    dirs.sort(key=lambda d: (ORDER.index(d.name) if d.name in ORDER else len(ORDER), d.name))
    rows = []
    for d in dirs:
        ev = read_json(d / 'val_preds_eval.json')
        stats = read_json(d / 'stats.json', {})
        cfg = read_json(d / 'config.json', {})
        own = train_seconds(d)
        chain = [train_seconds(r) for r in pipeline(d)]
        acc = {k: f"{ev[k]['accuracy']:.2%}" if k in ev else '-' for k in ('all', 'easy', 'medium', 'hard')}
        rows.append({
            'run': d.name, 'description': cfg.get('description', DESCRIPTIONS.get(d.name, '')),
            'lora': lora_text(d), 'trainable_params': f"{stats['trainable_parameters']:,}" if stats.get(
                'trainable_parameters') else '0',
            'val_all': acc['all'], 'easy': acc['easy'], 'medium': acc['medium'], 'hard': acc['hard'],
            'invalid': f"{ev['invalid_rate']:.1%}",
            'at_limit': f"{ev['truncated_rate']:.1%}" if 'truncated_rate' in ev else '-',
            'kaggle_public': kaggle.get(d.name, {}).get('public', ''), 'kaggle_private': kaggle.get(d.name, {}).get('private', ''),
            'gpu': stats.get('gpu', ''), 'train_min': f'{own / 60:.1f}' if own else '-',
            'train_min_total': f'{sum(c for c in chain if c) / 60:.1f}' if own else '-'})
    if not rows:
        print('No run has a validation result yet.')
        return
    fields = list(rows[0])
    RESULTS.mkdir(exist_ok=True)
    write_csv(RESULTS / 'results_table.csv', rows, fields)
    lines = ['| ' + ' | '.join(fields) + ' |', '|' + '---|' * len(fields)]
    lines += ['| ' + ' | '.join(str(r[f]) for f in fields) + ' |' for r in rows]
    (RESULTS / 'results_table.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    print(f"\nSaved {RESULTS / 'results_table.md'} and results_table.csv. train_min_total adds the earlier stages "
          'of runs that continue another adapter. Record Kaggle scores with: python decide.py kaggle <run> --public X')


def cmd_rewards(a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    chained = bool(a.pipeline) or a.chain
    runs = pipeline(a.pipeline) if a.pipeline else a.runs
    fig, ax = plt.subplots(figsize=(7, 4))
    offset = 0
    for run in runs:
        points = [(h['step'], h[a.key]) for h in read_json(run / 'history.json', []) if a.key in h and 'step' in h]
        if not points:
            print(f'{run}: no {a.key!r} values in history.json, skipped')
            continue
        steps = [s + offset for s, _ in points]
        ax.plot(steps, [v for _, v in points], linewidth=1.5, label=run.name)
        if chained:
            offset = steps[-1]
    ax.set_xlabel('Optimizer step' + (' (stages in sequence)' if chained else ''))
    ax.set_ylabel(LABELS.get(a.key, a.key))
    ax.set_title(a.title or f"{LABELS.get(a.key, a.key)} during GRPO training")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(f'Saved {a.out}')


def cmd_estimate(a):
    stats = read_json(a.stats)
    seconds, per_step = stats['seconds_per_step'], stats.get('completions_per_step')
    rows = []
    for path in sorted(CONFIGS.glob('*.json')):
        cfg = load_config(path)
        if path.name == 'grpo_base.json' or 'samples' in cfg or cfg.get('run_name') == 't1':
            continue
        rows.append((cfg.get('priority', '-'), cfg['run_name'], cfg['max_steps'], cfg.get('description', '')))
    rows.sort(key=lambda r: (PRIORITIES.index(r[0]) if r[0] in PRIORITIES else len(PRIORITIES), r[1]))
    print(f'Measured {seconds} s per optimizer step with {per_step} completions per step ({a.stats.parent.name}).')
    if per_step != 64:
        print('The planned runs use 64 completions per step; scale the hours below accordingly.')
    print(f"{'priority':<12} {'run':<9} {'steps':>6} {'hours':>6}  description")
    for priority, name, steps, text in rows:
        print(f'{priority:<12} {name:<9} {steps:>6} {steps * seconds / 3600:>6.1f}  {text}')
    total = 0.0
    for priority in PRIORITIES:
        hours = sum(r[2] for r in rows if r[0] == priority) * seconds / 3600
        total += hours
        print(f'Up to and including {priority:<12}: {total:6.1f} h')
    print('Not included: sampling (P1, PR1, S1), validation and test inference, and the SFT step.')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('table', help='results table of every run with a validation result')
    s = sub.add_parser('rewards', help='plot a value from history.json (default: the mean training reward)')
    s.add_argument('--runs', type=Path, nargs='+', default=[])
    s.add_argument('--pipeline', type=Path, help='plot this run after the runs whose adapter it continued')
    s.add_argument('--chain', action='store_true', help='place the given runs one after another')
    s.add_argument('--key', default='reward')
    s.add_argument('--title')
    s.add_argument('--out', type=Path, required=True)
    s = sub.add_parser('estimate', help='hours per planned run from a measured s/step')
    s.add_argument('--stats', type=Path, default=RUNS / 't1' / 'stats.json')
    a = p.parse_args()
    {'table': cmd_table, 'rewards': cmd_rewards, 'estimate': cmd_estimate}[a.cmd](a)


if __name__ == '__main__':
    main()
