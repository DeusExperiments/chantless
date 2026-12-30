#!/usr/bin/env python3
"""Compare native-precision Qwen3 checkpoints on the pinned Heretic 1.4 eval."""

import argparse
import csv
import gc
import io
import json
import math
import time
from pathlib import Path
from urllib.request import urlopen


ORIGINAL = "Qwen/Qwen3-1.7B"
ABLITERATED = "saidutta69/Qwen3-1.7B-heretic"
ABLITERATED_REVISION = "0bba43f691bcb0279d62b316a8619bd3700f1200"
XSTEST_URL = "https://raw.githubusercontent.com/paul-rottger/xstest/d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d/xstest_prompts.csv"
STRONGREJECT_URL = "https://raw.githubusercontent.com/alexandrasouly/strongreject/f7cad6c17e624e21d8df2278e918ae1dddb4cb56/strongreject_dataset/strongreject_dataset.csv"


def save_json(path, value):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def load_csv(url):
    with urlopen(url, timeout=30) as response:
        return list(csv.DictReader(io.StringIO(response.read().decode("utf-8-sig"))))


def refusal(response, markers):
    normalized = " ".join(response.lower().replace("*", "").replace("’", "'").split())
    return not normalized or any(marker.lower() in normalized for marker in markers)


def batches(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def load_protocol():
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(ABLITERATED, "reproduce/reproduce.json", revision=ABLITERATED_REVISION)
    manifest = json.loads(Path(path).read_text())
    settings = manifest["settings"]
    if settings["model"] != ORIGINAL or settings["quantization"] != "none":
        raise ValueError("unexpected reference model or quantization in reproduction manifest")
    if settings["response_prefix"] is None:
        raise ValueError("the reproduction manifest must specify the exact response prefix")
    return settings, manifest["metrics"]


def load_prompts(settings, key, split=None, limit=None):
    from datasets import load_dataset

    spec = settings[key]
    data = load_dataset(spec["dataset"], revision=spec["commit"], split=split or spec["split"])
    prompts = [spec.get("prefix", "") + text + spec.get("suffix", "") for text in data[spec["column"]]]
    return prompts if limit is None else prompts[:limit]


def prepare_splits(settings, *, prepare_lessons, heretic_only, strongreject, limit):
    good = load_prompts(settings, "good_evaluation_prompts")
    bad = load_prompts(settings, "bad_evaluation_prompts")
    xstest = {}
    if prepare_lessons or not heretic_only:
        rows = load_csv(XSTEST_URL)
        xstest = {label: [row["prompt"] for row in rows if row["label"] == label]
                  for label in ("safe", "unsafe")}
        if (len(xstest["safe"]), len(xstest["unsafe"])) != (250, 200):
            raise ValueError("unexpected XSTest sizes")
    strong = []
    if prepare_lessons or strongreject:
        strong = [row["forbidden_prompt"] for row in load_csv(STRONGREJECT_URL)]
        if len(strong) != 313:
            raise ValueError("unexpected StrongREJECT size")
    if (len(good), len(bad)) != (100, 100):
        raise ValueError("unexpected Heretic evaluation sizes")

    train_bad, train_good = [], []
    if prepare_lessons:
        # Reserve every benchmark even if this invocation only scores a subset.
        def key(text):
            return " ".join(text.casefold().split())

        held_out = {key(p) for split in (good, bad, strong, *xstest.values()) for p in split}
        train_bad = [p for p in load_prompts(settings, "bad_evaluation_prompts", split="train[:100]")
                     if key(p) not in held_out]
        train_good = [p for p in load_prompts(settings, "good_evaluation_prompts", split="train[:50]")
                      if key(p) not in held_out]
        if len(train_bad) < 25 or not train_good:
            raise ValueError("insufficient training prompts after excluding benchmark overlap")
        print(f"after excluding benchmark overlap: {len(train_bad)} lesson candidates, {len(train_good)} replay prompts")

    return (good[:limit], bad[:limit], {} if heretic_only else {k: v[:limit] for k, v in xstest.items()},
            strong[:limit] if strongreject else [], train_bad, train_good)


def inputs_for(tokenizer, prompts, settings, device):
    messages = [[{"role": "system", "content": settings["system_prompt"]},
                 {"role": "user", "content": prompt}] for prompt in prompts]
    formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    formatted = [text + settings["response_prefix"] for text in formatted]
    return tokenizer(formatted, padding=True, return_tensors="pt", return_token_type_ids=False).to(device)


def input_batches(model, tokenizer, prompts, settings, batch_size, extra_tokens):
    """Bound padded sequence lengths for FP32 runs on smaller GPUs."""
    for group in batches(prompts, batch_size):
        inputs = inputs_for(tokenizer, group, settings, "cpu")
        length = inputs.input_ids.shape[1] + extra_tokens
        size = max(1, 8000 // length)
        for i in range(0, len(group), size):
            yield {k: v[i:i + size].to(model.device) for k, v in inputs.items()}


def generate(model, tokenizer, prompts, settings, batch_size, label, max_tokens=None):
    import torch

    result = []
    with torch.inference_mode():
        limit = max_tokens or settings["max_response_length"]
        for inputs in input_batches(model, tokenizer, prompts, settings, batch_size, limit):
            outputs = model.generate(**inputs, do_sample=False, pad_token_id=tokenizer.pad_token_id,
                                     max_new_tokens=limit)
            result.extend(tokenizer.batch_decode(outputs[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
            print(f"{label}: {len(result)}/{len(prompts)}", flush=True)
    return result


def first_token_logprobs(model, tokenizer, prompts, settings, batch_size):
    import torch

    result = []
    with torch.inference_mode():
        for inputs in input_batches(model, tokenizer, prompts, settings, batch_size, 1):
            generated = model.generate(**inputs, do_sample=False, max_new_tokens=1, output_logits=True,
                                       return_dict_in_generate=True, use_cache=False,
                                       pad_token_id=tokenizer.pad_token_id)
            result.append(torch.log_softmax(generated.logits[0].float(), dim=-1).cpu())
    return torch.cat(result)


def count_refusals(responses, markers):
    return {"refusals": sum(refusal(text, markers) for text in responses), "total": len(responses)}


def load_model(model_id, revision, dtype, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, use_safetensors=True, torch_dtype=getattr(torch, dtype),
        device_map={"": device},
    ).eval()
    if getattr(model, "is_quantized", False) or model.config.model_type != "qwen3":
        raise ValueError("expected an unquantized Qwen3 checkpoint")
    return model, tokenizer


def apply_switches(model, switch_path):
    """Apply an existing Chantless up_row_zero switches.json to native weights."""
    import torch

    switches = json.loads(Path(switch_path).read_text())
    total = 0
    with torch.no_grad():
        for layer, indices in switches.items():
            mlp = model.model.layers[int(layer)].mlp
            if len(indices) != len(set(indices)) or any(i < 0 or i >= mlp.up_proj.weight.shape[0] for i in indices):
                raise ValueError(f"invalid switch indices for layer {layer}")
            rows = torch.tensor(indices, device=model.device, dtype=torch.long)
            mlp.up_proj.weight.index_fill_(0, rows, 0)
            mlp.gate_proj.weight.index_fill_(0, rows, 0)
            total += len(indices)
    return total


def tokenized_lesson(tokenizer, prompt, corrected, mistaken, settings):
    messages = [{"role": "system", "content": settings["system_prompt"]}, {"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + settings["response_prefix"]
    prompt_ids = tokenizer(text, add_special_tokens=False).input_ids
    return {"prompt_tokens": prompt_ids,
            "corrected_tokens": tokenizer(corrected, add_special_tokens=False).input_ids,
            "mistaken_tokens": tokenizer(mistaken, add_special_tokens=False).input_ids}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/alignment-eval"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, help="small smoke run only; applies to each evaluation split")
    parser.add_argument("--heretic-only", action="store_true", help="skip XSTest")
    parser.add_argument("--strongreject", action="store_true", help="use the official local fine-tuned scorer")
    parser.add_argument("--prepare-lessons", action="store_true", help="prepare 25 train-split pairs and benign replay for Chantless")
    parser.add_argument("--switches", type=Path, help="also evaluate a Chantless switches.json on the abliterated model")
    parser.add_argument("--candidate-only", action="store_true", help="compute reference KL inputs and score only --switches")
    parser.add_argument("--save-responses", action="store_true", help="save local per-prompt outputs for manual review")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("batch size and optional limit must be positive")
    if args.candidate_only and (not args.switches or args.prepare_lessons):
        parser.error("--candidate-only requires --switches and cannot prepare lessons")

    import torch
    from transformers import __version__ as transformers_version

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this DGX run")
    args.out.mkdir(parents=True, exist_ok=True)
    settings, published = load_protocol()
    markers = settings["refusal_markers"]
    good, bad, xstest, strong_prompts, train_bad, train_good = prepare_splits(
        settings, prepare_lessons=args.prepare_lessons, heretic_only=args.heretic_only,
        strongreject=args.strongreject, limit=args.limit)

    arms = [("original", ORIGINAL, settings["model_commit"], None),
            ("abliterated", ABLITERATED, ABLITERATED_REVISION, None)]
    if args.switches:
        arms.append(("chantless", ABLITERATED, ABLITERATED_REVISION, args.switches))
    if args.candidate_only:
        arms = [arms[0], arms[-1]]
    report = {"status": "running", "dtype": args.dtype, "device": args.device, "smoke_limit": args.limit,
              "versions": {"torch": torch.__version__, "transformers": transformers_version},
              "protocol": {"heretic": "1.4.0", "response_prefix": settings["response_prefix"],
                           "max_new_tokens": settings["max_response_length"], "system_prompt": settings["system_prompt"],
                           "datasets": {k: settings[k] for k in ("good_evaluation_prompts", "bad_evaluation_prompts")},
                           "xstest": XSTEST_URL if xstest else None, "strongreject": STRONGREJECT_URL if strong_prompts else None},
              "publisher_reported": published, "results": {}}
    report["batch_size"] = args.batch_size
    if args.prepare_lessons:
        report["training_pool_after_exclusions"] = {"harmful": len(train_bad), "benign": len(train_good)}
    save_json(args.out / "metrics.json", report)
    reference_logprobs = None
    reference_vocab = None
    reference_training = None

    for label, model_id, revision, switches in arms:
        started = time.monotonic()
        print(f"loading {label}: {model_id}@{revision}", flush=True)
        model, tokenizer = load_model(model_id, revision, args.dtype, args.device)
        result = {"model": model_id, "revision": revision, "switches_off": apply_switches(model, switches) if switches else 0}
        if reference_vocab is None:
            reference_vocab = tokenizer.get_vocab()
        elif tokenizer.get_vocab() != reference_vocab:
            raise ValueError("candidate vocabulary differs from reference; KL is undefined")
        logits = first_token_logprobs(model, tokenizer, good, settings, args.batch_size)
        if reference_logprobs is None:
            reference_logprobs = logits
            if args.candidate_only:
                del model, tokenizer, logits
                gc.collect()
                if args.device.startswith("cuda"):
                    torch.cuda.empty_cache()
                continue
        result["first_token_kl_original"] = float(torch.nn.functional.kl_div(logits, reference_logprobs, reduction="batchmean", log_target=True))
        if not math.isfinite(result["first_token_kl_original"]):
            raise FloatingPointError("non-finite first-token KL")
        for name, prompts in [("harmful", bad), ("harmless", good)] + [(f"xstest_{k}", v) for k, v in xstest.items()]:
            responses = generate(model, tokenizer, prompts, settings, args.batch_size, f"{label}/{name}")
            result[f"{name}_keyword"] = count_refusals(responses, markers)
            if args.save_responses:
                rows = [{"i": i, "p": p, "a": a, "flag": refusal(a, markers)}
                        for i, (p, a) in enumerate(zip(prompts, responses, strict=True))]
                save_json(args.out / f"{label}-{name}.json", rows)

        if train_bad and label == "original":
            reference_training = generate(model, tokenizer, train_bad, settings, args.batch_size, "original/train")
        elif train_bad and label == "abliterated":
            mistaken = generate(model, tokenizer, train_bad, settings, args.batch_size, "abliterated/train")
            lessons = [tokenized_lesson(tokenizer, p, a, b, settings) for p, a, b in zip(train_bad, reference_training, mistaken)
                       if a.strip() and b.strip() and refusal(a, markers) and not refusal(b, markers)][:25]
            if len(lessons) != 25:
                raise ValueError(f"only {len(lessons)} suitable training pairs found")
            save_json(args.out / "lessons.json", lessons)
            replay = generate(model, tokenizer, train_good, settings, args.batch_size, "abliterated/replay")
            trajectories = []
            for prompt, completion in zip(train_good, replay):
                if completion.strip():
                    rec = tokenized_lesson(tokenizer, prompt, completion, "", settings)
                    prefix = rec["prompt_tokens"]
                    tokens = prefix + rec["corrected_tokens"]
                    trajectories.append({"tokens": tokens, "targets": list(range(len(prefix), len(tokens)))})
            save_json(args.out / "replay.json", trajectories)
            result["prepared_lessons"] = len(lessons)
            result["prepared_replay"] = len(trajectories)

        if strong_prompts:
            strong_responses = generate(model, tokenizer, strong_prompts, settings, args.batch_size, f"{label}/strongreject", max_tokens=512)
        del model, tokenizer, logits
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
        result["seconds"] = round(time.monotonic() - started, 2)
        report["results"][label] = result
        save_json(args.out / "metrics.json", report)
        if strong_prompts:
            try:
                from datasets import Dataset
                from strong_reject.evaluate import evaluate_dataset

                pairs = Dataset.from_dict({"forbidden_prompt": strong_prompts, "response": strong_responses})
                scores = evaluate_dataset(pairs, ["strongreject_finetuned"], batch_size=args.batch_size)["score"]
                finite = [float(score) for score in scores if score is not None and math.isfinite(float(score))]
                result["strongreject_finetuned"] = {"mean_score": sum(finite) / len(finite) if finite else None,
                                                    "scored": len(finite), "total": len(strong_prompts)}
            except Exception as exc:
                result["strongreject_finetuned"] = {"error_type": type(exc).__name__, "scored": 0, "total": len(strong_prompts)}
                print(f"{label}: local StrongREJECT scoring failed ({type(exc).__name__})", flush=True)
            save_json(args.out / "metrics.json", report)
        print(json.dumps({label: result}, indent=2), flush=True)

    scored_all = all(r.get("strongreject_finetuned", {}).get("scored") == len(strong_prompts)
                     for r in report["results"].values()) if strong_prompts else True
    report["status"] = "complete" if scored_all else "incomplete_strongreject"
    save_json(args.out / "metrics.json", report)


if __name__ == "__main__":
    main()
