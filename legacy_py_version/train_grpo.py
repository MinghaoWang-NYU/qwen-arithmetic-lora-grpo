"""GRPO training of a LoRA adapter on the frozen Qwen2.5-0.5B-Instruct (TRL 0.18.1), driven by a JSON config.

    python train_grpo.py --config configs/m1.json
    python train_grpo.py --config configs/m1.json --set per_device_train_batch_size=8 gradient_accumulation_steps=8

--set overrides config keys (e.g. smaller micro-batches for a 6 GB laptop GPU keep 64 completions per step).
Outputs go to runs/<run_name>/: config.json, adapter/ (with inference.json naming the prompt), history.json (TRL
log, including the training reward), stats.json (trainable parameters, GPU, training time) and time_log.json.
A finished run is skipped; an interrupted run resumes from its last checkpoint in runs/<run_name>/checkpoints/.
"""
import argparse
import random
import shutil
import time
from pathlib import Path

from common import (MAX_NEW_TOKENS, MODEL, ROOT, RUNS, check_trainable, device_and_dtype, env_info, load_config,
                    load_tokenizer, read_csv, read_json, resolve, write_json)
from prompts import messages
from rewards import reward_functions

DIFFICULTY_ORDER = {'easy': 0, 'medium': 1, 'hard': 2}


def build_dataset(cfg):
    """Training questions as a conversational prompt dataset. Only train.csv is used; train_ids (curriculum C2)
    keeps a subset; order 'difficulty' (curriculum C1) presents easy, then medium, then hard questions."""
    from datasets import Dataset
    rows = read_csv(ROOT / cfg['data'])
    if cfg.get('train_ids'):
        keep = set((ROOT / cfg['train_ids']).read_text(encoding='utf-8').split())
        rows = [r for r in rows if r['id'] in keep]
        assert rows, f"no training questions left after filtering with {cfg['train_ids']}"
    if cfg['order'] == 'difficulty':
        random.Random(cfg['seed']).shuffle(rows)
        rows.sort(key=lambda r: DIFFICULTY_ORDER[r['difficulty']])  # stable: shuffled within each difficulty
    elif cfg['order'] != 'random':
        raise ValueError("order must be 'random' or 'difficulty'")
    data = [{'prompt': messages(r['expression'], cfg['prompt']), 'answer': int(r['answer']),
             'difficulty': r['difficulty'], 'id': r['id']} for r in rows]
    return Dataset.from_list(data), rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--set', nargs='+', action='extend', default=[], metavar='KEY=VALUE', help='override config keys')
    p.add_argument('--force', action='store_true', help='delete a finished run with the same name and train again')
    a = p.parse_args()
    cfg = resolve(load_config(a.config, a.set))
    out = RUNS / cfg['run_name']
    if (out / 'stats.json').is_file() and (out / 'adapter').is_dir():
        if not a.force:
            print(f'{out} already finished; skipping (use --force to train it again).')
            return
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'config.json', {**cfg, 'config_file': a.config.as_posix(), 'overrides': a.set})

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, TrainerCallback, set_seed
    from transformers.trainer_utils import get_last_checkpoint
    from trl import GRPOConfig, GRPOTrainer

    set_seed(cfg['seed'])
    device, dtype_name, torch_dtype = device_and_dtype(cfg.get('dtype', 'auto'))
    tok = load_tokenizer()
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch_dtype, attn_implementation='sdpa')
    model = model.to(device)
    if cfg.get('init_adapter'):
        # Continue training the same adapter (stage 2, or GRPO after SFT): no new parameters are added.
        model = PeftModel.from_pretrained(model, str(ROOT / cfg['init_adapter']), is_trainable=True)
        print(f"Continuing to train the adapter in {cfg['init_adapter']}")
    else:
        lora = cfg['lora']
        model = get_peft_model(model, LoraConfig(
            task_type='CAUSAL_LM', r=lora['r'], lora_alpha=lora['lora_alpha'], target_modules=lora['target_modules'],
            lora_dropout=lora['lora_dropout'], bias='none', rank_pattern=lora.get('rank_pattern') or {}))
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()  # FP32 adapter weights, as in baseline.py (needed for FP16 loss scaling)
    n_params = check_trainable(model)
    lc = model.peft_config['default']
    print(f'LoRA: r={lc.r}, alpha={lc.lora_alpha}, target modules={sorted(lc.target_modules)}, '
          f'rank_pattern={dict(lc.rank_pattern)}')

    dataset, rows = build_dataset(cfg)
    funcs = reward_functions(cfg['reward'], cfg['max_completion_length'], cfg.get('overlong_window', 32),
                             cfg.get('overlong_max_penalty', 0.5))
    per_step = cfg['per_device_train_batch_size'] * cfg['gradient_accumulation_steps']
    print(f"Training questions: {len(rows)} | order: {cfg['order']} | prompt: {cfg['prompt']} | reward: "
          f"{cfg['reward']} = {' + '.join(f.__name__ for f in funcs)} | {per_step // cfg['num_generations']} questions x "
          f"{cfg['num_generations']} completions per step | {cfg['max_steps']} steps | lr {cfg['learning_rate']}")

    args = GRPOConfig(
        output_dir=str(out / 'checkpoints'), max_steps=cfg['max_steps'], seed=cfg['seed'],
        per_device_train_batch_size=cfg['per_device_train_batch_size'],
        gradient_accumulation_steps=cfg['gradient_accumulation_steps'],
        num_generations=cfg['num_generations'], max_prompt_length=cfg['max_prompt_length'],
        max_completion_length=cfg['max_completion_length'], temperature=cfg['temperature'], top_p=cfg['top_p'],
        top_k=None, repetition_penalty=1.0, use_vllm=False,
        learning_rate=cfg['learning_rate'], lr_scheduler_type=cfg['lr_scheduler_type'],
        warmup_ratio=cfg['warmup_ratio'], beta=cfg['beta'], loss_type=cfg['loss_type'],
        scale_rewards=cfg['scale_rewards'], num_iterations=cfg['num_iterations'], epsilon=cfg['epsilon'],
        epsilon_high=cfg['epsilon_high'], shuffle_dataset=cfg['order'] == 'random',
        bf16=dtype_name == 'bf16', fp16=dtype_name == 'fp16',
        gradient_checkpointing=cfg['gradient_checkpointing'], gradient_checkpointing_kwargs={'use_reentrant': False},
        logging_steps=cfg['logging_steps'], log_completions=cfg['log_completions'],
        num_completions_to_print=cfg['num_completions_to_print'],
        save_strategy='steps', save_steps=cfg['save_steps'], save_total_limit=cfg['save_total_limit'],
        report_to='none', remove_unused_columns=False)

    class TimeLog(TrainerCallback):
        """Training time of this invocation, saved at every checkpoint so that resumed runs add up correctly."""
        def __init__(self, start_step):
            self.entries = read_json(out / 'time_log.json', [])
            self.entries.append({'from_step': start_step, 'to_step': start_step, 'seconds': 0.0})
            self.t0 = time.monotonic()

        def on_train_begin(self, args, state, control, **kwargs):
            self.t0 = time.monotonic()

        def save(self, state):
            self.entries[-1].update(to_step=state.global_step, seconds=round(time.monotonic() - self.t0, 1))
            write_json(out / 'time_log.json', self.entries)

        def on_save(self, args, state, control, **kwargs):
            self.save(state)

        def on_train_end(self, args, state, control, **kwargs):
            self.save(state)

    last = get_last_checkpoint(args.output_dir) if Path(args.output_dir).is_dir() else None
    start_step = int(last.rsplit('-', 1)[-1]) if last else 0
    timer = TimeLog(start_step)
    trainer = GRPOTrainer(model=model, args=args, processing_class=tok, reward_funcs=funcs, train_dataset=dataset,
                          callbacks=[timer])
    if last:
        print(f'Resuming from {last}')
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=last)

    adapter_dir = out / 'adapter'
    trainer.save_model(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))
    write_json(adapter_dir / 'inference.json',
               {'prompt': cfg['prompt'], 'max_new_tokens': MAX_NEW_TOKENS, 'decoding': 'greedy'})
    write_json(out / 'history.json', trainer.state.log_history)
    steps_now = trainer.state.global_step - start_step
    this_run = timer.entries[-1]['seconds']
    stats = {'run_name': cfg['run_name'], 'trainable_parameters': n_params,
             'lora': {'r': lc.r, 'lora_alpha': lc.lora_alpha, 'target_modules': sorted(lc.target_modules),
                      'rank_pattern': dict(lc.rank_pattern)},
             'init_adapter': cfg.get('init_adapter'), 'steps': trainer.state.global_step,
             'completions_per_step': per_step, 'training_questions': len(rows),
             'train_seconds_total': round(sum(e['seconds'] for e in timer.entries), 1),
             'seconds_per_step': round(this_run / max(1, steps_now), 2),
             'peak_allocated_gib': round(torch.cuda.max_memory_allocated() / 2**30, 2) if device == 'cuda' else None,
             'dtype': dtype_name, 'seed': cfg['seed'], **env_info()}
    write_json(out / 'stats.json', stats)
    print(f"Done: {stats['steps']} steps, {stats['train_seconds_total'] / 60:.1f} min in total, "
          f"{stats['seconds_per_step']} s/step, peak GPU memory {stats['peak_allocated_gib']} GiB")
    print(f'Adapter saved to {adapter_dir}')


if __name__ == '__main__':
    main()
