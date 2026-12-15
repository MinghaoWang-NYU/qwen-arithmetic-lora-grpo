"""Optional SFT warm start (step S1) by rejection sampling: fine-tune the LoRA adapter on the base model's own
correct answers to training questions (STaR / RFT style). The texts come from the permitted base model and the
training labels are only used to keep the correct ones, as in the GRPO reward. GRPO then continues training this
same adapter (configs/s1_m1.json sets init_adapter), so no parameters are added.

    python sample.py --k 8 --output runs/s1_samples          # base model, all training questions
    python train_sft.py --config configs/s1_sft.json

Outputs in runs/<run_name>/: sft_data.jsonl (the selected answers), adapter/, history.json, stats.json.
"""
import argparse
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

from common import (DIFFICULTIES, MAX_NEW_TOKENS, MODEL, ROOT, RUNS, check_trainable, device_and_dtype, env_info,
                    load_config, load_tokenizer, read_jsonl, resolve, write_json, write_jsonl)
from prompts import messages


def select(samples, max_per_question, min_correct):
    """Per question, up to max_per_question distinct correct answers, shortest first; questions with fewer than
    min_correct correct samples are left out."""
    by_question = defaultdict(list)
    for s in samples:
        by_question[s['id']].append(s)
    chosen = []
    for items in by_question.values():
        correct = sorted((s for s in items if s['correct']), key=lambda s: (s['num_tokens'], s['i']))
        if len(correct) < max(1, min_correct):
            continue
        seen = set()
        for s in correct:
            text = s['completion'].strip()
            if text not in seen:
                seen.add(text)
                chosen.append({**s, 'completion': text})
            if len(seen) == max_per_question:
                break
    return chosen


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

    pairs = select(read_jsonl(ROOT / cfg['samples']), cfg['max_per_question'], cfg['min_correct'])
    if not pairs:
        raise SystemExit('No correct samples to train on; check the sampling step (runs/s1_samples).')
    write_jsonl(out / 'sft_data.jsonl', pairs)
    questions = {s['id']: s['difficulty'] for s in pairs}
    coverage = Counter(questions.values())
    print(f'SFT data: {len(pairs)} answers for {len(questions)} questions | ' +
          ', '.join(f'{d} {coverage.get(d, 0)}' for d in DIFFICULTIES))

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, set_seed
    from trl import SFTConfig, SFTTrainer

    set_seed(cfg['seed'])
    device, dtype_name, torch_dtype = device_and_dtype(cfg.get('dtype', 'auto'))
    tok = load_tokenizer()
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch_dtype, attn_implementation='sdpa')
    lora = cfg['lora']
    model = get_peft_model(model.to(device), LoraConfig(
        task_type='CAUSAL_LM', r=lora['r'], lora_alpha=lora['lora_alpha'], target_modules=lora['target_modules'],
        lora_dropout=lora['lora_dropout'], bias='none', rank_pattern=lora.get('rank_pattern') or {}))
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    n_params = check_trainable(model)

    # Conversational prompt-completion data: TRL 0.18.1 applies the chat template and, because there is a prompt
    # column, computes the loss on the completion only.
    dataset = Dataset.from_list([{'prompt': messages(s['expression'], cfg['prompt']),
                                  'completion': [{'role': 'assistant', 'content': s['completion']}]} for s in pairs])
    args = SFTConfig(
        output_dir=str(out / 'checkpoints'), num_train_epochs=cfg['num_train_epochs'], seed=cfg['seed'],
        per_device_train_batch_size=cfg['per_device_train_batch_size'],
        gradient_accumulation_steps=cfg['gradient_accumulation_steps'], learning_rate=cfg['learning_rate'],
        lr_scheduler_type=cfg['lr_scheduler_type'], warmup_ratio=cfg['warmup_ratio'], max_length=cfg['max_length'],
        completion_only_loss=True, packing=False, bf16=dtype_name == 'bf16', fp16=dtype_name == 'fp16',
        gradient_checkpointing=cfg['gradient_checkpointing'], gradient_checkpointing_kwargs={'use_reentrant': False},
        logging_steps=cfg['logging_steps'], save_strategy='no', report_to='none')
    trainer = SFTTrainer(model=model, args=args, train_dataset=dataset, processing_class=tok)
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    trainer.train()
    seconds = time.monotonic() - start

    adapter_dir = out / 'adapter'
    trainer.save_model(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))
    write_json(adapter_dir / 'inference.json',
               {'prompt': cfg['prompt'], 'max_new_tokens': MAX_NEW_TOKENS, 'decoding': 'greedy'})
    write_json(out / 'history.json', trainer.state.log_history)
    stats = {'run_name': cfg['run_name'], 'trainable_parameters': n_params,
             'lora': {'r': lora['r'], 'lora_alpha': lora['lora_alpha'], 'target_modules': lora['target_modules'],
                      'rank_pattern': lora.get('rank_pattern') or {}},
             'sft_answers': len(pairs), 'sft_questions': len(questions), 'questions_by_difficulty': dict(coverage),
             'steps': trainer.state.global_step, 'train_seconds_total': round(seconds, 1),
             'peak_allocated_gib': round(torch.cuda.max_memory_allocated() / 2**30, 2) if device == 'cuda' else None,
             'dtype': dtype_name, 'seed': cfg['seed'], **env_info()}
    write_json(out / 'stats.json', stats)
    print(f"Done: {stats['steps']} steps in {seconds / 60:.1f} min. Adapter saved to {adapter_dir}")


if __name__ == '__main__':
    main()
