"""`Q2_K`/`Q3_K` fixed grids in `lattice` (decode matches gguf-py's reference dequantizer, encode round-trips the
bytes) and GPTQ level re-selection (`gptq.gptq_levels` never raises the H-weighted error and stays on the grid).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "mvp"))

from chantless import lattice

BYTES = {"Q2_K": 84, "Q3_K": 110, "Q4_K": 144, "Q8_0": 34}
SCALE_AT = {"Q2_K": (80, 82), "Q3_K": (108,), "Q4_K": (0, 2), "Q8_0": (0,)}


def _blocks(kind: str, n: int, seed: int = 0) -> bytes:
    """Random blocks of `kind` whose fp16 scales are finite and small, so every byte is a valid level or scale."""
    rng = np.random.default_rng(seed)
    b = rng.integers(0, 256, (n, BYTES[kind]), dtype=np.uint8)
    for at in SCALE_AT[kind]:
        b[:, at:at + 2] = rng.uniform(1e-3, 1e-1, n).astype("<f2").view(np.uint8).reshape(n, 2)
    return b.tobytes()


@pytest.mark.parametrize("kind", ["Q2_K", "Q3_K", "Q4_K", "Q8_0"])
def test_grid_matches_reference_and_round_trips(kind):
    gq = pytest.importorskip("gguf.quants")
    raw = _blocks(kind, 64)
    g = lattice.decode(raw, kind)
    ref = gq.dequantize(np.frombuffer(raw, np.uint8).reshape(-1, BYTES[kind]),
                        getattr(gq.GGMLQuantizationType, kind)).reshape(-1)
    assert g.top == lattice.GRID_TOP[kind] and int(g.levels.max()) <= g.top
    np.testing.assert_allclose(g.values(), ref, rtol=0, atol=1e-6 * max(1.0, float(np.abs(ref).max())))
    assert lattice.encode(raw, kind, g.levels) == raw
    lv = np.random.default_rng(1).integers(0, g.top + 1, g.levels.size).astype(np.uint8)
    assert np.array_equal(lattice.decode(lattice.encode(raw, kind, lv), kind).levels, lv)


def test_learn_tiers_unchanged():
    assert lattice.TOP == {"Q4_K": 15, "Q8_0": 255}


@pytest.mark.parametrize("kind", ["Q2_K", "Q3_K", "Q4_K"])
def test_gptq_levels_lower_error_on_grid(kind):
    torch = pytest.importorskip("torch")
    from chantless import gptq

    out_f, in_f = 32, 256
    g = lattice.decode(_blocks(kind, out_f * in_f // 256, seed=2), kind)
    lo, step, lv0 = (torch.from_numpy(np.asarray(a, np.float32).reshape(out_f, in_f)) for a in (g.lo, g.step, g.levels))
    torch.manual_seed(0)
    W = lo + step * (lv0 + torch.rand(out_f, in_f) - 0.5)       # off-grid targets near the built values
    X = torch.randn(4096, 16) @ torch.randn(16, in_f)           # strongly correlated inputs
    H = X.t() @ X / len(X)
    H[:, 7] = H[7, :] = 0                                        # one input never seen in calibration
    lv, before, after = gptq.gptq_levels(W, H, lo, step, lv0, g.top, block=64)
    assert after <= before
    assert int(lv.min()) >= 0 and int(lv.max()) <= g.top and torch.equal(lv, lv.round())
    assert torch.equal(lv[:, 7], lv0[:, 7])


def test_column_perm_recovers_shuffle():
    torch = pytest.importorskip("torch")
    from chantless import gptq

    torch.manual_seed(3)
    W = torch.randn(16, 12)
    q = torch.randperm(12)
    assert gptq.column_perm(W, W) is None
    P = gptq.column_perm(W, W[torch.randperm(16)][:, q])        # HF side: rows reordered, input columns shuffled
    assert torch.equal(q[P], torch.arange(12))


def test_layer_prefix_skips_vision_tower():
    pytest.importorskip("torch")
    from chantless import gptq

    names = [f"model.vision_tower.encoder.layers.{i}" for i in range(40)] + [f"model.language_model.layers.{i}" for i in range(35)]
    assert gptq.layer_prefix(names) == "model.language_model.layers"
