"""Shared paths, data and config helpers, model loading and generation for the Project 2 scripts."""
import codecs
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STARTER = ROOT / 'starter_kit'      # unzip project2_starterkit.zip here (CSV files, reward.py, baseline.py)
RUNS = ROOT / 'runs'
RESULTS = ROOT / 'results'
CONFIGS = ROOT / 'configs'
DECISIONS = ROOT / 'decisions.json'
MODEL = os.environ.get('P2_MODEL', 'Qwen/Qwen2.5-0.5B-Instruct')  # a local copy of the same model also works
CAP = 1_000_000          # trainable-parameter limit (Rules, section 4)
MAX_NEW_TOKENS = 128     # inference limit (Rules, section 6)
DIFFICULTIES = ('easy', 'medium', 'hard')

if not (STARTER / 'reward.py').is_file():
    sys.exit(f'Missing {STARTER / "reward.py"}. Unzip project2_starterkit.zip into {STARTER}.')
sys.path.append(str(STARTER))
from reward import INVALID, parse_answer  # noqa: E402  (the provided answer parser, used unchanged)


# ---------------------------------------------------------------- files

def data_file(name):
    """Path of a provided file: train.csv, validation.csv, test.csv or sample_submission.csv."""
    return STARTER / name


def read_csv(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def read_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')


def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')


def template_of(expression):
    """Question template with every number replaced by n's, e.g. '(43 - 17) * 6' -> '(nn - nn) * n'."""
    return re.sub(r'\d+', lambda m: 'n' * len(m.group()), expression)


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- decisions and configs

def load_decisions():
    return read_json(DECISIONS, {})


def set_decision(key, value):
    decisions = load_decisions()
    decisions[key] = value
    write_json(DECISIONS, decisions)
    print(f'Saved decision {key} = {value!r} in {DECISIONS.name}')


def resolve(value):
    """Replace '@key' strings (also inside lists and dicts) with the value stored in decisions.json."""
    if isinstance(value, str) and value.startswith('@'):
        key = value[1:]
        decisions = load_decisions()
        if key not in decisions:
            sys.exit(f"'{value}' has not been decided yet. Run the step that sets it, "
                     f'or set it by hand: python decide.py set {key} <value>')
        return decisions[key]
    if isinstance(value, dict):
        return {k: resolve(v) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve(v) for v in value]
    return value


def parse_value(raw):
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def _merge(base, override):
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path, overrides=()):
    """Load a JSON run config. A 'base' key names a parent config in the same folder whose values are inherited
    (nested dicts are merged). Overrides are 'key=value' strings; dots address nested keys and values are parsed
    as JSON when possible (so 'max_steps=10' is a number and 'train_ids=null' is None)."""
    path = Path(path)
    cfg = read_json(path)
    if cfg is None:
        sys.exit(f'Config not found: {path}')
    base = cfg.pop('base', None)
    if base:
        cfg = _merge(load_config(path.parent / base), cfg)
    for item in overrides:
        key, sep, raw = item.partition('=')
        if not sep:
            sys.exit(f'An override must look like key=value, got: {item}')
        node = cfg
        *parents, last = key.split('.')
        for name in parents:
            node = node.setdefault(name, {})
        node[last] = parse_value(raw)
    return cfg


def pick_prompt(explicit=None, adapter=None):
    """Prompt template to use: an explicit name (or '@prompt'), else the prompt the adapter was trained with,
    else the prompt chosen in decisions.json."""
    if explicit:
        return resolve(explicit)
    if adapter:
        info = read_json(Path(adapter) / 'inference.json')
        if info and info.get('prompt'):
            return info['prompt']
    return resolve('@prompt')


# ---------------------------------------------------------------- model

def device_and_dtype(name='auto'):
    """'auto' follows baseline.py: bf16 on GPUs with compute capability >= 8 (A100, RTX 30xx), else fp16."""
    import torch
    if torch.cuda.is_available():
        device = 'cuda'
        if name == 'auto':
            name = 'bf16' if torch.cuda.get_device_capability()[0] >= 8 else 'fp16'
    else:
        device = 'cpu'
        if name == 'auto':
            name = 'fp32'
        print('WARNING: no CUDA GPU found, running on CPU. This is only usable for smoke tests.')
    dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': torch.float32}[name]
    return device, name, dtype


def load_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side='left')
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(dtype='auto', adapter=None, trainable=False):
    """Frozen base model, optionally with a LoRA adapter on top. Returns (model, dtype name)."""
    from transformers import AutoModelForCausalLM
    device, dtype_name, torch_dtype = device_and_dtype(dtype)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch_dtype, attn_implementation='sdpa')
    model = model.to(device)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=trainable)
    return model, dtype_name


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def check_trainable(model):
    n = count_trainable(model)
    print(f'Trainable parameters: {n:,} (limit {CAP:,})')
    assert 0 < n <= CAP, f'{n:,} trainable parameters is outside the allowed range (0, {CAP:,}]'
    return n


def chat_texts(tok, expressions, prompt):
    """Model inputs: the fixed prompt template filled with the expression only, in Qwen's chat format."""
    from prompts import messages
    return [tok.apply_chat_template(messages(e, prompt), tokenize=False, add_generation_prompt=True)
            for e in expressions]


def generate(model, tok, texts, max_new_tokens, batch_size, sample=False, temperature=1.0, top_p=1.0, k=1):
    """Generate k completions per input text; returns a flat list (k consecutive items per text) of dicts with
    completion, num_tokens and truncated (True when the token limit was reached without an end-of-turn token).

    Greedy (sample=False) is plain argmax decoding with num_beams=1. repetition_penalty is set to 1.0: otherwise
    Qwen's generation_config.json would add a 1.1 penalty, which GRPO training in TRL does not use.
    Sampling uses the same settings as TRL 0.18.1 GRPO: temperature, top_p, no top-k, no repetition penalty."""
    import torch
    from transformers import GenerationConfig
    eos = model.generation_config.eos_token_id
    stop = set(eos if isinstance(eos, list) else [eos]) | {tok.eos_token_id}
    config = GenerationConfig(
        max_new_tokens=max_new_tokens, do_sample=sample, num_beams=1, num_return_sequences=k,
        temperature=temperature if sample else 1.0, top_p=top_p if sample else 1.0, top_k=None,
        repetition_penalty=1.0, pad_token_id=tok.pad_token_id, eos_token_id=sorted(stop))
    results = []
    n_batches = (len(texts) + batch_size - 1) // batch_size
    for b, start in enumerate(range(0, len(texts), batch_size)):
        inputs = tok(texts[start:start + batch_size], padding=True, add_special_tokens=False,
                     return_tensors='pt').to(model.device)
        with torch.inference_mode():
            ids = model.generate(**inputs, generation_config=config)
        for row in ids[:, inputs['input_ids'].shape[1]:].tolist():
            end = next((i + 1 for i, t in enumerate(row) if t in stop), None)
            results.append({'completion': tok.decode(row, skip_special_tokens=True),
                            'num_tokens': len(row) if end is None else end,
                            'truncated': end is None})
        if b + 1 == n_batches or (b + 1) % max(1, n_batches // 10) == 0:
            print(f'  generated {min(start + batch_size, len(texts))}/{len(texts)} inputs', flush=True)
    return results


def env_info():
    import platform
    import peft
    import torch
    import transformers
    import trl
    return {'python': platform.python_version(), 'torch': torch.__version__,
            'transformers': transformers.__version__, 'trl': trl.__version__, 'peft': peft.__version__,
            'model': MODEL, 'gpu': torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu'}


# ---------------------------------------------------------------- notebooks

def run_cmd(args, cwd=None, log=None):
    """Run `python <args>` from the project root (or cwd) and stream its output into the notebook cell.
    With log=path the output is also appended to that file, so a run can be followed after the browser closes."""
    cmd = [sys.executable, '-u', *[str(a) for a in args]]
    print('$ python ' + ' '.join(cmd[2:]) + (f'   (in {cwd})' if cwd else ''), flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8')
    log_file = None
    if log:
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        log_file = open(log, 'a', encoding='utf-8')
    proc = subprocess.Popen(cmd, cwd=str(ROOT / cwd) if cwd else str(ROOT), env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    decoder = codecs.getincrementaldecoder('utf-8')('replace')
    while True:
        chunk = os.read(proc.stdout.fileno(), 4096)
        if not chunk:
            break
        text = decoder.decode(chunk)
        sys.stdout.write(text)
        sys.stdout.flush()
        if log_file:
            log_file.write(text)
    proc.wait()
    if log_file:
        log_file.close()
    if proc.returncode:
        raise RuntimeError(f'Command failed with exit code {proc.returncode}')
