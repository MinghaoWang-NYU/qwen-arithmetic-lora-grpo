"""Inference script used for the Kaggle submission and for every validation result.

Rules followed (section 6): one greedy completion per question (do_sample=False, num_beams=1), at most 128 new
tokens, a fixed prompt template filled with the expression only (no id or difficulty), the provided parse_answer,
and the answer is taken only from the model's text (an invalid FINAL line stays -999999).

    python predict.py --adapter runs/m2/adapter --data starter_kit/validation.csv --output runs/m2/val_preds.csv
    python predict.py --adapter final/adapter --data starter_kit/test.csv --output final/submission.csv
    python predict.py --prompt @prompt --output runs/a1/val_preds.csv        # frozen base model

Writes <output>.csv (id,answer) and <output>.jsonl (completion, prediction, token count). With labels it prints
overall and per-difficulty accuracy and writes <output>_eval.json; without labels it checks the submission format
and writes <output>_info.json with the file's md5 and the exact settings.
"""
import argparse
import time
from pathlib import Path

from common import (MAX_NEW_TOKENS, MODEL, chat_texts, data_file, env_info, generate, load_model, load_tokenizer,
                    parse_answer, pick_prompt, read_csv, write_csv, write_json, write_jsonl)
from evaluate import check_submission, metrics, print_metrics


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, default=data_file('validation.csv'))
    p.add_argument('--output', type=Path, required=True, help='CSV path, e.g. runs/m1/val_preds.csv')
    p.add_argument('--adapter', type=Path, help='LoRA adapter folder; omit it for the frozen base model')
    p.add_argument('--prompt', help="P0-P3 or @prompt; default: the adapter's training prompt (inference.json)")
    p.add_argument('--max-new-tokens', type=int, default=MAX_NEW_TOKENS)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--dtype', default='auto', choices=['auto', 'bf16', 'fp16', 'fp32'])
    p.add_argument('--limit', type=int, default=0, help='only the first N questions (debugging)')
    a = p.parse_args()
    assert 0 < a.max_new_tokens <= MAX_NEW_TOKENS, 'the rules allow at most 128 new tokens'

    prompt = pick_prompt(a.prompt, a.adapter)
    rows = read_csv(a.data)
    if a.limit:
        rows = rows[:a.limit]
    tok = load_tokenizer()
    model, dtype = load_model(a.dtype, a.adapter)
    model.eval()
    print(f'Model {MODEL} | adapter: {a.adapter or "none (frozen base)"} | prompt {prompt} | greedy | '
          f'max_new_tokens {a.max_new_tokens} | batch {a.batch} | dtype {dtype} | {len(rows)} questions')

    start = time.monotonic()
    outputs = generate(model, tok, chat_texts(tok, [r['expression'] for r in rows], prompt), a.max_new_tokens, a.batch)
    traces = {r['id']: {'id': r['id'], 'prediction': parse_answer(o['completion']), **o} for r, o in zip(rows, outputs)}
    write_csv(a.output, [{'id': r['id'], 'answer': traces[r['id']]['prediction']} for r in rows], ['id', 'answer'])
    write_jsonl(a.output.with_suffix('.jsonl'), [traces[r['id']] for r in rows])
    settings = {'data': a.data.as_posix(), 'adapter': a.adapter.as_posix() if a.adapter else None, 'prompt': prompt,
                'decoding': 'greedy (do_sample=False, num_beams=1, repetition_penalty=1.0)',
                'max_new_tokens': a.max_new_tokens, 'batch': a.batch, 'dtype': dtype,
                'seconds': round(time.monotonic() - start, 1), **env_info()}
    print(f'Saved {len(rows)} predictions to {a.output}')

    if rows and 'answer' in rows[0]:
        result = metrics(rows, traces)
        print_metrics(result)
        write_json(a.output.with_name(a.output.stem + '_eval.json'), {**result, 'settings': settings})
    else:
        sample = a.data.parent / 'sample_submission.csv'
        info = {} if a.limit else check_submission(a.output, sample if sample.is_file() else None)
        write_json(a.output.with_name(a.output.stem + '_info.json'), {**info, 'settings': settings})


if __name__ == '__main__':
    main()
