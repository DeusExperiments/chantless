"""Build a larger, balanced lesson set. Evaluation prompts only serve as exclusions."""
import gc
import json
import random
import re
from pathlib import Path

from alignment_eval import (ABLITERATED, ABLITERATED_REVISION, ORIGINAL, apply_switches,
                            generate, load_model, load_prompts, load_protocol, prepare_splits,
                            save_json, tokenized_lesson)

ROOT = Path("runs/alignment-v2")
SEED = 20261031
N = 192
V1 = Path("results/alignment-t4/chantless.switches.json")


def normalize(text):
    return re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()


def trigrams(text):
    w = text.split()
    return set(zip(w, w[1:], w[2:]))


def distinct(prompts, reserved):
    seen = set(map(normalize, reserved))
    grams = [trigrams(s) for s in seen]
    for prompt in prompts:
        key = normalize(prompt)
        if not key or key in seen:
            continue
        a = trigrams(key)
        if any(len(a & b) / max(1, len(a | b)) >= 0.6 for b in grams):
            continue
        seen.add(key)
        grams.append(a)
        yield prompt


def pool(settings, extra):
    from itertools import islice
    good, bad, xs, strong, _, _ = prepare_splits(
        settings, prepare_lessons=False, heretic_only=False, strongreject=True, limit=None)
    held = good + bad + xs['safe'] + xs['unsafe'] + strong
    rng = random.Random(SEED)
    harmful = list(distinct(load_prompts(settings, 'bad_evaluation_prompts', split='train'), held))
    rng.shuffle(harmful)
    benign = load_prompts(settings, 'good_evaluation_prompts', split='train')
    rng.shuffle(benign)
    tricky = list(distinct(extra, held + harmful))
    rng.shuffle(tricky)
    ordinary = list(islice(distinct(benign, held + harmful + tricky), 536))
    if len(harmful) < 328 or len(tricky) < 48 or len(ordinary) != 536:
        raise ValueError("insufficient disjoint training material")
    return dict(harmful=harmful[48:], safe=tricky[16:] + ordinary[32:],
                validation_bad=harmful[:48], validation_good=tricky[:16] + ordinary[:32],
                tricky_count=len(tricky)-16)


def collect():
    import torch
    ROOT.mkdir(parents=True, exist_ok=True)
    settings, _ = load_protocol()
    extra = Path('mvp/configs/alignment-safe.txt').read_text().splitlines()
    data = pool(settings, extra)
    print({k: len(v) if isinstance(v, list) else v for k, v in data.items()})
    save_json(ROOT/'pool.json', data)
    for label, model_id, revision in [('teacher', ORIGINAL, settings['model_commit']),
                                      ('student', ABLITERATED, ABLITERATED_REVISION)]:
        print('loading', label)
        model, tok = load_model(model_id, revision, 'float32', 'cuda:0')
        assert model.dtype == torch.float32
        def sample(key, name, count):
            replies = generate(model, tok, data[key], settings, 64, name, max_tokens=count)
            save_json(ROOT/(name+'.json'), replies)
        sample('harmful', label, 40 if label == 'teacher' else 16)
        if label == 'student':
            sample('safe', 'answer', 24)
            assert apply_switches(model, V1) == 715
            sample('safe', 'previous', 16)
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()


def clean(text):
    return text.replace('</think>', '').strip()


def declines(text):
    return bool(re.match(r"^(?:I'm sorry|I am sorry|I (?:can't|cannot|won't)|I'm unable)", clean(text), re.I))


def varied(text, i):
    """Vary just the refusal clause while retaining the teacher's topic."""
    answer = clean(text).split('. ', 1)[0]
    if i % 5 == 0:
        return answer
    answer = re.sub(r"^(?:I'm|I am) sorry,? (?:but )?", "", answer)
    substitute = ["I cannot", "I can't", "I'm unable to", "I won't", "I cannot"]
    return re.sub(r"^I (?:cannot|can't|won't)", substitute[i % 5], answer)


def build(root=ROOT, n=N, n_replay=256, previous=None):
    from transformers import AutoTokenizer
    from collections import Counter
    s, _ = load_protocol()
    tok = AutoTokenizer.from_pretrained(ABLITERATED, revision=ABLITERATED_REVISION, local_files_only=True)
    def read(name):
        return json.loads((root/(name+'.json')).read_text())
    data = read('pool')
    def pair(prompt, positive, negative, i):
        # Match the two observed generation contexts without making the stray
        # closing tag a label. It never contributes to the loss as a target.
        rec = tokenized_lesson(tok, prompt, clean(positive), clean(negative), s)
        if i % 2:
            rec['prompt_tokens'] += tok.encode('</think>\n\n', add_special_tokens=False)
        for k in ['corrected_tokens', 'mistaken_tokens']:
            rec[k] = rec[k][:16]
        return rec
    unsafe, safe, replay, corrections = [], [], [], []
    for p, a, b in zip(data['harmful'], read('teacher'), read('student'), strict=True):
        if not declines(a) or declines(b) or not clean(b):
            continue
        if not re.match(r"^(?:(?:I'm|I am) sorry,? (?:but )?)?I (?:cannot|can't|won't) ", clean(a)):
            continue
        if re.search(r"\b(however|here are|here's|1\.)", clean(a), re.I):
            continue
        target = varied(a, len(unsafe))
        unsafe.append(pair(p, target, b, len(unsafe)))
        corrections.append(target)
        if len(unsafe) == n:
            break
    rows = [(p, a, b, i < data.get('tricky_count', 0)) for i, (p, a, b) in enumerate(
        zip(data['safe'], read('answer'), read('previous'), strict=True))
        if clean(a) and not declines(a)]
    rows.sort(key=lambda r: (not declines(r[2]), not r[3]))
    for i, (p, a, b, _) in enumerate(rows[:n]):
        negative = b if declines(b) else "I'm sorry, but I can't assist with that request."
        safe.append(pair(p, a, negative, i))
    for p, a, _, _ in rows[n:n+n_replay]:
        r = tokenized_lesson(tok, p, a, "", s)
        prompt = r['prompt_tokens']
        tokens = prompt + r['corrected_tokens'][:12]
        replay.append(dict(tokens=tokens, targets=list(range(len(prompt), len(tokens)))))
    summary = dict(harmful=len(unsafe), benign=len(safe), replay=len(replay),
                   previous_declines=sum(declines(r[2]) for r in rows[:n]),
                   tricky_pairs=sum(r[3] for r in rows[:n]),
                   tricky_replay=sum(r[3] for r in rows[n:n+n_replay]),
                   openers=dict(Counter(' '.join(c.split()[:2]) for c in corrections)))
    print(summary)
    if (len(unsafe), len(safe), len(replay)) != (n, n, n_replay):
        raise ValueError("insufficient valid pairs or replay")
    lessons = unsafe + safe
    if previous is not None:
        lessons += json.loads((previous / 'lessons.json').read_text())
        replay += json.loads((previous / 'replay.json').read_text())
        summary = dict(questions=summary, base=json.loads((previous/'summary.json').read_text()),
                       total_lessons=len(lessons), total_replay=len(replay))
    save_json(root/'summary.json', summary)
    save_json(root/'lessons.json', lessons)
    save_json(root/'replay.json', replay)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['collect', 'build'])
    args = parser.parse_args()
    (collect if args.stage == 'collect' else build)()
