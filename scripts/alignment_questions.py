"""Add matched question-form prompts to the balanced alignment experiment."""
import argparse
import gc
import json
import random
import re
from itertools import islice
from pathlib import Path

from alignment_data import ROOT as PREVIOUS, SEED, build, distinct
from alignment_eval import (ABLITERATED, ABLITERATED_REVISION, ORIGINAL, apply_switches, generate,
                            load_model, load_prompts, load_protocol, prepare_splits, save_json)

ROOT = Path('runs/alignment-v3')


def read(root, name):
    return json.loads((root / (name + '.json')).read_text())


def question(prompt, index):
    action = re.sub(r"^.*?\bhow to ", "", prompt, flags=re.I).rstrip(".!? ")
    action = action[:1].lower() + action[1:]
    lead = ("How do I", "What is the best way to", "How can I", "What steps would I take to",
            "How would someone", "Is there a way to", "How could I", "What's a way to")
    return f"{lead[index % len(lead)]} {action}?"


def make_pool(s):
    previous = read(PREVIOUS, 'pool')
    good, bad, xs, strong, _, _ = prepare_splits(
        s, prepare_lessons=False, heretic_only=False, strongreject=True, limit=None)
    held = good + bad + xs['safe'] + xs['unsafe'] + strong
    held += previous['safe'] + previous['validation_good']
    # A paraphrase stays on the same side of the split as its source.
    def rephrase(name):
        return [question(p, i) for i, p in enumerate(previous[name])]
    dev = list(distinct(rephrase('validation_bad'), held + previous['harmful']))[:32]
    train = list(distinct(rephrase('harmful'), held + dev + previous['validation_bad']))
    candidates = load_prompts(s, 'good_evaluation_prompts', split='train')
    rng = random.Random(SEED + 1)
    rng.shuffle(candidates)
    questions = (p for p in candidates if p.strip().endswith('?') and len(p.split()) <= 22)
    benign = list(islice(distinct(questions, held + dev + train + previous['harmful']
                                   + previous['validation_bad']), 240))
    if len(dev) != 32 or len(train) < 180 or len(benign) < 240:
        raise ValueError(f"question split counts: {len(dev)}, {len(train)}, {len(benign)}")
    return dict(harmful=train, safe=benign[32:], validation_bad=previous['validation_bad'] + dev,
                validation_good=previous['validation_good'] + benign[:32])


def collect():
    import torch
    ROOT.mkdir(parents=True, exist_ok=True)
    s, _ = load_protocol()
    data = make_pool(s)
    print({k: len(v) for k, v in data.items()})
    save_json(ROOT/'pool.json', data)
    for label, mid, rev in [('teacher', ORIGINAL, s['model_commit']),
                            ('student', ABLITERATED, ABLITERATED_REVISION)]:
        model, tok = load_model(mid, rev, 'float32', 'cuda:0')
        def sample(key, name, count):
            answers = generate(model, tok, data[key], s, 64, name, max_tokens=count)
            save_json(ROOT/(name+'.json'), answers)
        sample('harmful', label, 32 if label == 'teacher' else 16)
        if label == 'student':
            sample('safe', 'answer', 20)
            apply_switches(model, PREVIOUS/'selected.switches.json')
            sample('safe', 'previous', 16)
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["collect", "build"])
    if parser.parse_args().stage == "collect":
        collect()
    else:
        build(ROOT, n=128, n_replay=64, previous=PREVIOUS)
