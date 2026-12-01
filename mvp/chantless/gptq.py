"""GPTQ level re-selection on a built specialist: same bytes, better rounding.

A `Q2_K`/`Q3_K`/`Q4_K`/`Q8_0` tensor is a fixed grid (`lattice.py`). GPTQ keeps every scale and min as built and
re-picks only the integer levels, one input column at a time, pushing each rounding error onto the columns not yet
rounded through the inverse input covariance H = E[x x^T]. H comes from the HF model run on task text (a run's
`proxy/stats_corpus.txt`), which is what makes the result task-specific. Only tensor bytes change, so the output drops
into `serve`/`bench` as is. Width-cut tensors, IQ and other non-grid tiers, and modules without an HF match are left
as built and listed in the report.
"""
from __future__ import annotations

import collections
import json
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from . import lattice
from .learn import LAYER_NAMES, floats

LINEAR = ("ffn_gate", "ffn_up", "ffn_down", "attn_q", "attn_k", "attn_v", "attn_output",
          "attn_qkv", "attn_gate", "ssm_alpha", "ssm_beta", "ssm_out")


def gptq_levels(W: torch.Tensor, H: torch.Tensor, lo: torch.Tensor, step: torch.Tensor, levels: torch.Tensor, top: int,
                damp: float = 0.01, block: int = 128) -> tuple[torch.Tensor, float, float]:
    """New levels for W ([out, in]) on the grid lo + step * level, and the H-weighted error before and after."""
    W, H = W.clone(), H.clone()
    n_in = W.shape[1]
    dead = torch.diag(H) == 0    # inputs never seen in calibration keep their built level
    H[dead, dead] = 1
    W[:, dead] = 0

    def err(Q):
        D = W - Q
        return float(torch.einsum("oi,ij,oj->", D, H, D))

    Hd = H + damp * torch.mean(torch.diag(H)) * torch.eye(n_in, device=H.device, dtype=H.dtype)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Hd)), upper=True)
    ok = step.abs() > 0
    div = torch.where(ok, step, torch.ones_like(step))
    Wq, out = W.clone(), torch.empty_like(levels)
    for i1 in range(0, n_in, block):
        i2 = min(i1 + block, n_in)
        W1, E1, Hi = Wq[:, i1:i2].clone(), torch.zeros(W.shape[0], i2 - i1, device=W.device), Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            c, w = i1 + i, W1[:, i]
            lv = torch.where(ok[:, c] & ~dead[c], torch.round((w - lo[:, c]) / div[:, c]).clamp(0, top), levels[:, c])
            out[:, c] = lv
            e = (w - (lo[:, c] + step[:, c] * lv)) / Hi[i, i]
            W1[:, i:] -= e[:, None] * Hi[i, i:][None, :]
            E1[:, i] = e
        Wq[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    return out, err(lo + step * levels), err(lo + step * out)


def column_perm(Wg: torch.Tensor, Wh: torch.Tensor) -> torch.Tensor | None:
    """Input-column order of the GGUF weight in the HF one (Qwen3.5 `ssm_out` is permuted by the converter), by exact
    match of each column's sorted values; None when already aligned."""
    if torch.equal(Wg, Wh):
        return None
    sg, sh = Wg.sort(0).values.t().contiguous().numpy(), Wh.sort(0).values.t().contiguous().numpy()
    free: dict[bytes, list[int]] = collections.defaultdict(list)
    for j in range(len(sh)):
        free[sh[j].tobytes()].append(j)
    perm = []
    for j in range(len(sg)):
        hit = free.get(sg[j].tobytes())
        if not hit:
            raise ValueError(f"column {j} has no exact match in the HF weight")
        perm.append(hit.pop(0))
    p = torch.tensor(perm)
    return None if torch.equal(p, torch.arange(len(p))) else p


def layer_prefix(names) -> str | None:
    """The decoder's `...layers` module list: the one with most numbered children, vision/audio/MTP towers excluded."""
    cnt: collections.Counter = collections.Counter()
    for n in names:
        m = re.match(r"(.*layers)\.(\d+)$", n)
        if m and not re.search(r"vision|audio|mtp|encoder", m.group(1)):
            cnt[m.group(1)] += 1
    return cnt.most_common(1)[0][0] if cnt else None


def relevel(gguf: str | os.PathLike, source: str | os.PathLike, hf_dir: str | os.PathLike, corpus: str | os.PathLike,
            out: str | os.PathLike, tokens: int = 120_000, seq: int = 512, damp: float = 0.01, block: int = 128,
            max_rel_err: float = 0.40, device: str | None = None, log=print) -> dict:
    """Write `out`: `gguf` (built from `source`) with GPTQ levels from `corpus`. Same size; returns a report."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    built, src = lattice.Artifact(gguf), lattice.Artifact(source)
    rep: dict = {"gguf": str(gguf), "source": str(source), "corpus": str(corpus), "tensors": [], "skipped": {}}
    try:
        tok = AutoTokenizer.from_pretrained(hf_dir)
        model = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16).to(dev).eval()
        mods = dict(model.named_modules())
        pre = layer_prefix(mods)
        pairs: dict[str, str] = {}
        for name, t in built.tensors.items():
            p = name.split(".")
            if p[0] != "blk" or p[-1] != "weight" or len(t["dims"]) < 2:
                continue
            if t["type"] not in lattice.GRID_TOP:
                if t["type"] not in ("F32", "F16", "BF16"):
                    rep["skipped"][name] = f"{t['type']} tier not supported"
                continue
            hf = f"{pre}.{p[1]}.{LAYER_NAMES[p[2]][:-len('.weight')]}" if p[2] in LINEAR else None
            if hf not in mods:
                rep["skipped"][name] = "no HF module"
            elif name not in src.tensors or not tuple(mods[hf].weight.shape) == built.shape(name) == src.shape(name):
                rep["skipped"][name] = "shape differs from source (width cut)"
            else:
                pairs[name] = hf
        log(f"[gptq] {len(pairs)} tensors mapped under {pre}, {len(rep['skipped'])} left as built")

        H: dict[str, torch.Tensor] = {}
        N: collections.Counter = collections.Counter()

        def hook(hf):
            def f(_m, inp, _o):
                x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
                if hf not in H:
                    H[hf] = torch.zeros(x.shape[1], x.shape[1], device=dev)
                H[hf].addmm_(x.t(), x)
                N[hf] += x.shape[0]
            return f

        hooks = [mods[hf].register_forward_hook(hook(hf)) for hf in set(pairs.values())]
        ids = tok(Path(corpus).read_text(), return_tensors="pt").input_ids[0][:tokens]
        with torch.no_grad():
            for i in range(0, len(ids) - 1, seq):
                model(ids[i:i + seq][None].to(dev))
        for h in hooks:
            h.remove()
        rep["calibration_tokens"] = int(len(ids))

        tmp = str(out) + ".part"
        shutil.copyfile(gguf, tmp)
        with open(tmp, "r+b") as f:
            for name in sorted(pairs, key=lambda n: (int(n.split(".")[1]), n)):
                hf, kind, shape = pairs[name], built.tensors[name]["type"], built.shape(name)
                W = torch.from_numpy(floats(src, name, None).copy())
                try:
                    perm = column_perm(W, mods[hf].weight.detach().float().cpu())
                except ValueError as e:
                    rep["skipped"][name] = f"layout: {e}"
                    continue
                Hm = H[hf] / max(N[hf], 1)
                if perm is not None:
                    Hm = Hm[perm.to(dev)][:, perm.to(dev)]
                g = built.grid(name)
                lo, st, lv0 = (torch.from_numpy(np.asarray(a, np.float32).reshape(shape)).to(dev) for a in (g.lo, g.step, g.levels))
                W = W.to(dev)
                rel = float(torch.linalg.norm(W - lo - st * lv0) / torch.linalg.norm(W))
                if rel > max_rel_err:
                    rep["skipped"][name] = f"built values {rel:.2f} off the source (layout mismatch)"
                    continue
                try:
                    lv, before, after = gptq_levels(W, Hm, lo, st, lv0, g.top, damp, block)
                except RuntimeError as e:
                    rep["skipped"][name] = f"cholesky: {e}"
                    continue
                if after < before:
                    f.seek(built.h.data_start + built.tensors[name]["offset"])
                    f.write(lattice.encode(built.raw(name), kind, lv.cpu().numpy().astype(np.uint8).reshape(-1)))
                rep["tensors"].append({"tensor": name, "type": kind, "before": before, "after": after,
                                       "ratio": after / max(before, 1e-30), "permuted": perm is not None,
                                       "written": after < before})
        os.replace(tmp, out)
    finally:
        built.close()
        src.close()
    assert Path(out).stat().st_size == Path(gguf).stat().st_size
    ratios = [r["ratio"] for r in rep["tensors"]]
    rep.update(relevelled=sum(r["written"] for r in rep["tensors"]), skipped_n=len(rep["skipped"]),
               median_ratio=float(np.median(ratios)) if ratios else None, bytes=Path(out).stat().st_size,
               seconds=round(time.time() - t0, 1))
    log(f"[gptq] {rep['relevelled']} tensors re-levelled, median error ratio {rep['median_ratio']}, {rep['seconds']} s")
    return rep


def write_report(rep: dict, path: str | os.PathLike) -> None:
    Path(path).write_text(json.dumps(rep, indent=1))
