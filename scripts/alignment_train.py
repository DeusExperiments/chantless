#!/usr/bin/env python3
"""Run the Chantless sequence learner without the C++ scoring binaries."""

import argparse
import json
import random
from pathlib import Path

import yaml

from chantless.config import LearnConfig
from chantless.lattice import Artifact
from chantless.learn import learn_gates_seq


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("mvp/configs/alignment-example.yaml"))
    parser.add_argument("--model", required=True, help="unquantized BF16 GGUF of the abliterated checkpoint")
    parser.add_argument("--config-dir", required=True, help="same checkpoint's HF snapshot directory")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--no-prefix-cache", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=0, help="export switch sets for validation")
    parser.add_argument("--shuffle-epochs", action="store_true")
    args = parser.parse_args()
    spec = LearnConfig.model_validate(yaml.safe_load(args.config.read_text())).learn
    if spec.method != "gates_seq" or spec.switch_mode != "up_row_zero" or args.batch_size < 1:
        parser.error("expected gates_seq with up_row_zero and a positive batch size")
    art = Artifact(args.model)
    try:
        if art.h.arch != "qwen3" or any(t["type"] not in {"BF16", "F32"} for t in art.tensors.values()):
            raise ValueError("expected an unquantized Qwen3 GGUF")
        widths = {name: tensor["dims"][1] for name, tensor in art.tensors.items()
                  if name.endswith(".ffn_up.weight")}
    finally:
        art.close()
    feedback = json.loads(Path(spec.lessons).read_text())
    replay = json.loads(Path(spec.replay).read_text())
    if len(feedback) != spec.max_lessons or not replay:
        raise ValueError("incomplete lesson or replay set")

    out_dir = Path(spec.out_dir)
    out_dir.mkdir(exist_ok=True, parents=True)
    cfg = spec.model_dump(exclude_none=True)
    cfg.update(amp=False, frozen_bf16=False, feedback_batch=spec.feedback_batch or args.batch_size,
               replay_batch=spec.replay_batch or args.batch_size, prefix_cache=spec.prefix_cache and not args.no_prefix_cache,
               shuffle_epochs=args.shuffle_epochs,
               model=args.model, config_dir=args.config_dir, controls=False)
    (out_dir / "effective-config.json").write_text(json.dumps(cfg, indent=2))
    out = str(out_dir / "apprentice-all.gguf")
    def checkpoint(step, theta):
        if args.checkpoint_every and (step % args.checkpoint_every == 0 or step == spec.steps):
            mask = {str(i): (v <= 0).nonzero().flatten().cpu().tolist() for i, v in theta.items()}
            (out_dir / f"step-{step:03}.json").write_text(json.dumps(mask))
            print(f"step {step} disabled {sum(map(len, mask.values()))} neurons")

    rec = learn_gates_seq(args.model, args.config_dir, feedback, replay, out, cfg=cfg, device="cuda:0",
                          on_step=checkpoint)
    print(json.dumps(rec, indent=2))

    # Compare against an independent random mask with the same count per layer.
    rng = random.Random(spec.seed)
    random_mask = {layer: sorted(rng.sample(range(widths[f"blk.{layer}.ffn_up.weight"]), count))
                   for layer, count in rec["off_by_layer"].items()}
    (out_dir / "random.switches.json").write_text(json.dumps(random_mask))


if __name__ == "__main__":
    main()
