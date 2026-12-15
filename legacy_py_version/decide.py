"""Selection rules of the implementation plan. Each rule prints its table and stores the choice in decisions.json,
which the configs read as '@key' (e.g. "learning_rate": "@lr"). Any choice can be overridden by hand with `set`.

    python decide.py prompt --screen-dir runs/p1_screen                          # step P1  -> prompt
    python decide.py lr --runs runs/lr1 runs/lr2 runs/lr3 runs/lr4 --ref runs/a1  # LR sweep -> lr, lr_second
    python decide.py sft-trigger                                                 # is the SFT branch needed?
    python decide.py final                                                       # -> final_run, hedge_run
    python decide.py kaggle m1 --public 0.95       # record a Kaggle score in results/kaggle_scores.json
    python decide.py set lr 5e-5                   # manual override
    python decide.py show
"""
import argparse
import sys
from pathlib import Path

from common import RESULTS, RUNS, data_file, load_decisions, parse_value, read_json, set_decision, write_json
from evaluate import compare


def cmd_prompt(a):
    """Drop candidates whose invalid rate is clearly above P0's (by more than 5 points); keep those within
    `tolerance` questions of the best greedy accuracy, then of the most learnable questions; pick the shortest."""
    rows = []
    for name in a.prompts:
        s = read_json(a.screen_dir / name / 'summary.json')
        if not s or 'greedy' not in s:
            print(f'{name}: no screening results in {a.screen_dir / name}, skipped')
            continue
        g = s['greedy']
        rows.append({'prompt': name, 'correct': g['all']['correct'], 'n': g['all']['n'], 'invalid': g['invalid_rate'],
                     'truncated': g['truncated_rate'], 'tokens': g['mean_tokens'],
                     'learnable': round(s['learnable_fraction'] * s['n_questions']), 'prompt_tokens': s['prompt_tokens_max']})
    if not rows:
        sys.exit('No screening results found.')
    print(f"{'prompt':<7} {'greedy correct':>15} {'invalid':>8} {'at limit':>9} {'mean tokens':>12} "
          f"{'learnable q.':>13} {'prompt tokens':>14}")
    for r in rows:
        print(f"{r['prompt']:<7} {r['correct']:>9}/{r['n']:<5} {r['invalid']:>8.1%} {r['truncated']:>9.1%} "
              f"{r['tokens']:>12.1f} {r['learnable']:>13} {r['prompt_tokens']:>14}")
    ref = next((r for r in rows if r['prompt'] == 'P0'), None)
    ok = [r for r in rows if ref is None or r['invalid'] <= ref['invalid'] + a.invalid_margin]
    dropped = [r['prompt'] for r in rows if r not in ok]
    if dropped:
        print(f"Dropped (invalid rate more than {a.invalid_margin:.0%} above P0): {', '.join(dropped)}")
    best = max(r['correct'] for r in ok)
    near = [r for r in ok if r['correct'] >= best - a.tolerance]
    best_learnable = max(r['learnable'] for r in near)
    near = [r for r in near if r['learnable'] >= best_learnable - a.tolerance]
    choice = min(near, key=lambda r: r['prompt_tokens'])
    print(f"Within {a.tolerance} questions of the best greedy accuracy and of the most learnable questions: "
          f"{', '.join(r['prompt'] for r in near)} -> shortest: {choice['prompt']}")
    set_decision('prompt', choice['prompt'])


def run_summary(run, ref=None):
    """Validation result, training reward and stability flags of one run (None if it has no validation result)."""
    ev = read_json(run / 'val_preds_eval.json')
    if ev is None:
        return None
    cfg = read_json(run / 'config.json', {})
    hist = read_json(run / 'history.json', [])
    rewards = [h['reward'] for h in hist if 'reward' in h]
    kls = [h['kl'] for h in hist if 'kl' in h]
    flags = []
    if ref:
        if ev['invalid_rate'] > ref['invalid_rate'] + 0.05:
            flags.append('more invalid FINAL lines than the frozen base')
        if ev.get('mean_tokens') and ref.get('mean_tokens') and ev['mean_tokens'] < 0.5 * ref['mean_tokens']:
            flags.append('completions collapsed to under half the length')
    if len(kls) >= 4:
        median = sorted(kls)[len(kls) // 2]
        if max(kls) > 0.05 and max(kls) > 10 * max(median, 1e-8):
            flags.append('KL spike')
    tail = rewards[-max(1, len(rewards) // 4):] if rewards else [0.0]
    return {'run': run.name, 'lr': cfg.get('learning_rate'), 'correct': ev['all']['correct'], 'n': ev['all']['n'],
            'hard': ev.get('hard', {}).get('correct', 0), 'invalid': ev['invalid_rate'],
            'tokens': ev.get('mean_tokens'), 'kl_max': max(kls) if kls else None,
            'tail_reward': sum(tail) / len(tail), 'flags': flags}


def cmd_lr(a):
    """Drop unstable runs; take the best validation accuracy; within `tolerance` questions prefer the higher
    mean training reward over the last quarter of the run. Saves lr and lr_second."""
    ref = read_json(a.ref / 'val_preds_eval.json') if a.ref else None
    rows = [s for s in (run_summary(r, ref) for r in a.runs) if s]
    if not rows:
        sys.exit('None of the runs has a validation result yet.')
    print(f"{'run':<8} {'lr':>8} {'val correct':>12} {'hard':>5} {'invalid':>8} {'tokens':>7} {'max KL':>8} "
          f"{'late reward':>12}  flags")
    for r in rows:
        kl = f"{r['kl_max']:.4f}" if r['kl_max'] is not None else '-'
        tokens = f"{r['tokens']:.1f}" if r['tokens'] is not None else '-'
        print(f"{r['run']:<8} {r['lr']:>8} {r['correct']:>7}/{r['n']:<4} {r['hard']:>5} {r['invalid']:>8.1%} "
              f"{tokens:>7} {kl:>8} {r['tail_reward']:>12.3f}  {'; '.join(r['flags'])}")
    stable = [r for r in rows if not r['flags']]
    if not stable:
        print('WARNING: every run is flagged; choosing among all of them.')
        stable = rows
    best = max(r['correct'] for r in stable)
    near = [r for r in stable if r['correct'] >= best - a.tolerance]
    pick = max(near, key=lambda r: r['tail_reward'])
    rest = sorted((r for r in stable if r is not pick), key=lambda r: (-r['correct'], -r['tail_reward']))
    print(f"Best validation accuracy {best}/{pick['n']}; within {a.tolerance} questions: "
          f"{', '.join(r['run'] for r in near)} -> highest late training reward: {pick['run']}")
    set_decision('lr', pick['lr'])
    if rest:
        set_decision('lr_second', rest[0]['lr'])


def cmd_final(a):
    """Best validation accuracy (ties: more hard questions right, then fewer invalid lines); runner-up = hedge."""
    if a.candidates:
        runs = a.candidates
    else:
        runs = [d for d in sorted(RUNS.iterdir()) if d.is_dir() and (d / 'adapter').is_dir()
                and d.name not in ('b0', 't1') and not d.name.startswith('r00')]
    rows = [s for s in (run_summary(r) for r in runs) if s]
    if not rows:
        sys.exit('No candidate run has a validation result.')
    rows.sort(key=lambda r: (-r['correct'], -r['hard'], r['invalid']))
    print(f"{'run':<12} {'val correct':>12} {'hard':>5} {'invalid':>8}")
    for r in rows:
        print(f"{r['run']:<12} {r['correct']:>7}/{r['n']:<4} {r['hard']:>5} {r['invalid']:>8.1%}")
    set_decision('final_run', rows[0]['run'])
    if len(rows) > 1:
        set_decision('hedge_run', rows[1]['run'])
        compare(RUNS / rows[0]['run'] / 'val_preds.csv', RUNS / rows[1]['run'] / 'val_preds.csv',
                data_file('validation.csv'))


def cmd_sft_trigger(a):
    """The plan's triggers: the chosen prompt leaves > 20% invalid FINAL lines on the frozen base model, or
    frac_reward_zero_std stays above 0.8 during M1's first 50 steps."""
    reasons = []
    prompt = load_decisions().get('prompt')
    s = read_json(a.screen_dir / prompt / 'summary.json') if prompt else None
    if s:
        invalid = s['greedy']['invalid_rate']
        print(f'Frozen base with {prompt}: {invalid:.1%} invalid FINAL lines (trigger: above 20%)')
        if invalid > 0.20:
            reasons.append('too many invalid FINAL lines with the chosen prompt')
    else:
        print('No prompt screening result yet (notebook 02).')
    hist = read_json(a.m1 / 'history.json')
    early = [h['frac_reward_zero_std'] for h in hist or [] if 'frac_reward_zero_std' in h and h.get('step', 0) <= 50]
    if early:
        print(f'M1, first 50 steps: lowest frac_reward_zero_std {min(early):.2f} (trigger: always above 0.8)')
        if min(early) > 0.8:
            reasons.append('GRPO gets almost no learning signal at the start of M1')
    else:
        print('M1 has not been trained yet (notebook 04); check again afterwards.')
    print('SFT branch: ' + ('TRIGGERED, ' + '; '.join(reasons) if reasons else 'not triggered, skip notebook 11'))


def cmd_kaggle(a):
    path = RESULTS / 'kaggle_scores.json'
    scores = read_json(path, {})
    entry = scores.setdefault(a.run, {})
    if a.public is not None:
        entry['public'] = a.public
    if a.private is not None:
        entry['private'] = a.private
    write_json(path, scores)
    print(f'{a.run}: {entry} saved in {path}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('prompt', help='choose the prompt template from the screening results')
    s.add_argument('--screen-dir', type=Path, default=RUNS / 'p1_screen')
    s.add_argument('--prompts', nargs='+', default=['P0', 'P1', 'P2', 'P3'])
    s.add_argument('--invalid-margin', type=float, default=0.05)
    s.add_argument('--tolerance', type=int, default=3)
    s = sub.add_parser('lr', help='choose the learning rate from the sweep')
    s.add_argument('--runs', type=Path, nargs='+', required=True)
    s.add_argument('--ref', type=Path, help='run of the frozen base with the same prompt (A1)')
    s.add_argument('--tolerance', type=int, default=3)
    s = sub.add_parser('final', help='choose the final and hedge runs by validation accuracy')
    s.add_argument('--candidates', type=Path, nargs='+')
    s = sub.add_parser('sft-trigger', help='check whether the optional SFT branch is needed')
    s.add_argument('--screen-dir', type=Path, default=RUNS / 'p1_screen')
    s.add_argument('--m1', type=Path, default=RUNS / 'm1')
    s = sub.add_parser('kaggle', help='record a Kaggle score')
    s.add_argument('run')
    s.add_argument('--public', type=float)
    s.add_argument('--private', type=float)
    s = sub.add_parser('set', help='set a decision by hand')
    s.add_argument('key')
    s.add_argument('value')
    sub.add_parser('show', help='print decisions.json')
    a = p.parse_args()
    if a.cmd == 'set':
        set_decision(a.key, parse_value(a.value))
    elif a.cmd == 'show':
        print(load_decisions() or 'No decisions yet.')
    else:
        {'prompt': cmd_prompt, 'lr': cmd_lr, 'final': cmd_final, 'sft-trigger': cmd_sft_trigger,
         'kaggle': cmd_kaggle}[a.cmd](a)


if __name__ == '__main__':
    main()
