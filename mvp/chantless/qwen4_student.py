"""Exact PyTorch Student for Qwen4-35B-A3B (`qwen4exp`) supporting `+0 B` `up_row_zero` Apprentice switches."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import lattice


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (y * weight.float()).to(x.dtype)


def _apply_partial_neox_rope(x: torch.Tensor, rope_dim: int, theta: float) -> torch.Tensor:
    """Apply NeoX half-rotation RoPE on the first `rope_dim` dims of `x` ([B, L, H, D])."""
    if rope_dim <= 0:
        return x
    B, L, H, D = x.shape
    half = rope_dim // 2
    pos = torch.arange(L, device=x.device, dtype=torch.float32)
    inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, device=x.device, dtype=torch.float32) / rope_dim))
    freqs = torch.outer(pos, inv_freq)  # [L, half]
    cos = freqs.cos()[None, :, None, :]
    sin = freqs.sin()[None, :, None, :]
    x_r = x[..., :rope_dim].float()
    x1, x2 = x_r[..., :half], x_r[..., half:]
    out_r = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)
    if rope_dim == D:
        return out_r
    return torch.cat([out_r, x[..., rope_dim:]], dim=-1)


class Qwen4ExpHCMix(nn.Module):
    """4-stream Hyper-Connection pre-mix + residual combine (`build_hc_mix` / `build_hc_combine`)."""

    def __init__(self, n_embd: int, hc: int, low_rank: int, has_inject: bool, rms_eps: float):
        super().__init__()
        self.n_embd = n_embd
        self.hc = hc
        self.low_rank = low_rank
        self.has_inject = has_inject
        self.rms_eps = rms_eps
        hc_dim = hc * n_embd
        self.norm = nn.Parameter(torch.ones(hc_dim, dtype=torch.float32))
        self.down_inject = nn.Parameter(torch.empty(low_rank + hc, hc_dim, dtype=torch.float32)) if has_inject else None
        self.down = None if has_inject else nn.Parameter(torch.empty(low_rank, hc_dim, dtype=torch.float32))
        self.up = nn.Parameter(torch.empty(hc_dim, low_rank, dtype=torch.float32))

    def mix(self, res_hc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        # res_hc: [B, L, hc, n_embd]
        B, L, hc, D = res_hc.shape
        w_norm = self.norm.view(1, 1, hc, D)
        xn = _rms_norm(res_hc, w_norm, self.rms_eps).reshape(B, L, hc * D)
        inv_hc = 1.0 / float(hc)
        if self.down_inject is not None:
            lo_inj = F.linear(xn.to(self.down_inject.dtype), self.down_inject).float() * inv_hc
            lo = lo_inj[..., : self.low_rank]
            inject = lo_inj[..., self.low_rank :]
        else:
            assert self.down is not None
            lo = F.linear(xn.to(self.down.dtype), self.down).float() * inv_hc
            inject = None
        lo = F.silu(lo)
        gate = F.linear(lo.to(self.up.dtype), self.up).float()
        gated = (xn.float() * torch.sigmoid(gate)).reshape(B, L, hc, D)
        mixed = (gated.mean(dim=2)).to(res_hc.dtype)
        return mixed, inject

    def combine(self, res_hc: torch.Tensor, block_out: torch.Tensor, inject: torch.Tensor) -> torch.Tensor:
        w = (2.0 * torch.sigmoid(inject.float())).unsqueeze(-1)  # [B, L, hc, 1]
        return (res_hc.float() + block_out.float().unsqueeze(2) * w).to(res_hc.dtype)


class Qwen4ExpPLE(nn.Module):
    """Per-Layer N-gram Embedding block (`build_ple`)."""

    def __init__(self, n_embd: int, hc: int, ple_dim: int, conv_kernel: int, ngram_size: int, rms_eps: float):
        super().__init__()
        self.n_embd = n_embd
        self.hc = hc
        self.conv_kernel = conv_kernel
        self.ngram_size = ngram_size
        self.rms_eps = rms_eps
        hc_dim = hc * n_embd
        self.ple_key = nn.Parameter(torch.empty(hc_dim, ple_dim, dtype=torch.float32))
        self.ple_value = nn.Parameter(torch.empty(n_embd, ple_dim, dtype=torch.float32))
        self.norm_key = nn.Parameter(torch.ones(hc_dim, dtype=torch.float32))
        self.norm_query = nn.Parameter(torch.ones(hc_dim, dtype=torch.float32))
        self.norm_conv = nn.Parameter(torch.ones(hc_dim, dtype=torch.float32))
        self.conv1d = nn.Parameter(torch.empty(hc_dim, conv_kernel, dtype=torch.float32))

    def forward(self, emb: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        # emb: [B, L, ple_dim], hidden: [B, L, hc, n_embd]
        B, L, hc, D = hidden.shape
        hc_dim = hc * D
        key = F.linear(emb.to(self.ple_key.dtype), self.ple_key).reshape(B, L, hc, D)
        value = F.linear(emb.to(self.ple_value.dtype), self.ple_value)  # [B, L, D]

        key = _rms_norm(key, self.norm_key.view(1, 1, hc, D), self.rms_eps)
        query = _rms_norm(hidden, self.norm_query.view(1, 1, hc, D), self.rms_eps)

        s = (key.float() * query.float()).sum(dim=-1, keepdim=True) / math.sqrt(float(D))  # [B, L, hc, 1]
        mag = torch.sqrt(torch.clamp(s.abs(), min=1e-6))
        gate = torch.sigmoid(torch.sign(s) * mag)

        gated = value.float().unsqueeze(2) * gate  # [B, L, hc, D]
        normed = _rms_norm(gated, self.norm_conv.view(1, 1, hc, D), self.rms_eps).reshape(B, L, hc_dim)

        # Causal depthwise conv1d dilated by ngram_size
        pad = (self.conv_kernel - 1) * self.ngram_size
        x_t = normed.float().transpose(1, 2)  # [B, hc_dim, L]
        if pad > 0:
            x_t = F.pad(x_t, (pad, 0))
        w = self.conv1d.float().unsqueeze(1)  # [hc_dim, 1, K]
        conv_out = F.conv1d(x_t, w, dilation=self.ngram_size, groups=hc_dim).transpose(1, 2)
        conv_out = F.silu(conv_out).reshape(B, L, hc, D)
        return (hidden.float() + gated + conv_out).to(hidden.dtype)


class Qwen4ExpGDN(nn.Module):
    """Gated DeltaNet linear-attention block (`build_layer_attn_linear`, sigmoid output gate)."""

    def __init__(self, n_embd: int, n_k_heads: int, n_v_heads: int, head_dim: int, conv_kernel: int, rms_eps: float):
        super().__init__()
        self.n_embd = n_embd
        self.n_k_heads = n_k_heads
        self.n_v_heads = n_v_heads
        self.head_dim = head_dim
        self.conv_kernel = conv_kernel
        self.rms_eps = rms_eps
        self.qkv_dim = 2 * n_k_heads * head_dim + n_v_heads * head_dim
        self.v_dim = n_v_heads * head_dim

        self.wqkv_gate = nn.Parameter(torch.empty(self.qkv_dim + self.v_dim, n_embd, dtype=torch.float32))
        self.ssm_beta_alpha = nn.Parameter(torch.empty(2 * n_v_heads, n_embd, dtype=torch.float32))
        self.ssm_conv1d = nn.Parameter(torch.empty(self.qkv_dim, conv_kernel, dtype=torch.float32))
        self.ssm_a = nn.Parameter(torch.empty(n_v_heads, dtype=torch.float32))
        self.ssm_dt = nn.Parameter(torch.empty(n_v_heads, dtype=torch.float32))
        self.ssm_norm = nn.Parameter(torch.ones(head_dim, dtype=torch.float32))
        self.ssm_out = nn.Parameter(torch.empty(n_embd, self.v_dim, dtype=torch.float32))

    def forward(self, cur: torch.Tensor) -> torch.Tensor:
        B, L, _ = cur.shape
        qkvz = F.linear(cur.to(self.wqkv_gate.dtype), self.wqkv_gate).float()
        qkv = qkvz[..., : self.qkv_dim]
        z = qkvz[..., self.qkv_dim :].reshape(B, L, self.n_v_heads, self.head_dim)

        ba = F.linear(cur.to(self.ssm_beta_alpha.dtype), self.ssm_beta_alpha).float()
        beta = torch.sigmoid(ba[..., : self.n_v_heads])  # [B, L, Hv]
        alpha = ba[..., self.n_v_heads :]
        gate = F.softplus(alpha + self.ssm_dt.float()) * self.ssm_a.float()  # [B, L, Hv]

        # Causal depthwise conv1d + silu
        x_t = qkv.transpose(1, 2)  # [B, C, L]
        if self.conv_kernel > 1:
            x_t = F.pad(x_t, (self.conv_kernel - 1, 0))
        conv = F.silu(F.conv1d(x_t, self.ssm_conv1d.float().unsqueeze(1), groups=self.qkv_dim)).transpose(1, 2)

        qk_dim = self.n_k_heads * self.head_dim
        q = conv[..., :qk_dim].reshape(B, L, self.n_k_heads, self.head_dim)
        k = conv[..., qk_dim : 2 * qk_dim].reshape(B, L, self.n_k_heads, self.head_dim)
        v = conv[..., 2 * qk_dim :].reshape(B, L, self.n_v_heads, self.head_dim)

        # L2 norm on q and k (matches build_gdn_l2_norm)
        q = q * torch.rsqrt(q.pow(2).sum(dim=-1, keepdim=True) + self.rms_eps)
        k = k * torch.rsqrt(k.pow(2).sum(dim=-1, keepdim=True) + self.rms_eps)

        # Repeat k/q heads when n_v_heads > n_k_heads (interleaved/repeat_interleave matching ggml_repeat)
        if self.n_v_heads != self.n_k_heads:
            rep = self.n_v_heads // self.n_k_heads
            q = q.repeat(1, 1, rep, 1)
            k = k.repeat(1, 1, rep, 1)

        scale = 1.0 / math.sqrt(float(self.head_dim))
        q = q * scale

        # Exact recurrent DeltaNet step (S: [B, Hv, D, D])
        state = torch.zeros((B, self.n_v_heads, self.head_dim, self.head_dim), device=cur.device, dtype=torch.float32)
        outs = []
        for t in range(L):
            g_t = torch.exp(gate[:, t, :, None, None])
            b_t = beta[:, t, :, None]
            k_t = k[:, t]  # [B, Hv, D]
            v_t = v[:, t]
            q_t = q[:, t]
            state = state * g_t
            kv_mem = torch.einsum("bhij,bhi->bhj", state, k_t)
            delta = (v_t - kv_mem) * b_t
            state = state + torch.einsum("bhi,bhj->bhij", k_t, delta)
            o_t = torch.einsum("bhij,bhi->bhj", state, q_t)
            outs.append(o_t)
        out = torch.stack(outs, dim=1)  # [B, L, Hv, D]

        # Gated RMSNorm with sigmoid gate (build_norm_gated)
        out = _rms_norm(out, self.ssm_norm.view(1, 1, 1, self.head_dim), self.rms_eps) * torch.sigmoid(z)
        out = out.reshape(B, L, self.v_dim)
        return F.linear(out.to(self.ssm_out.dtype), self.ssm_out).to(cur.dtype)


class Qwen4ExpQSA(nn.Module):
    """Qwen Sparse Attention block (`build_layer_attn` + `build_qsa_sel`)."""

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        n_head_kv: int,
        head_dim: int,
        rope_dim: int,
        rope_theta: float,
        rms_eps: float,
        idx_heads: int,
        idx_dim: int,
        idx_top_k: int,
        kpool: int,
    ):
        super().__init__()
        self.n_embd = n_embd
        self.n_head = n_head
        self.n_head_kv = n_head_kv
        self.head_dim = head_dim
        self.rope_dim = rope_dim
        self.rope_theta = rope_theta
        self.rms_eps = rms_eps
        self.idx_heads = idx_heads
        self.idx_dim = idx_dim
        self.idx_top_k = idx_top_k
        self.kpool = kpool

        self.wq = nn.Parameter(torch.empty(2 * head_dim * n_head, n_embd, dtype=torch.float32))
        self.wk = nn.Parameter(torch.empty(head_dim * n_head_kv, n_embd, dtype=torch.float32))
        self.wv = nn.Parameter(torch.empty(head_dim * n_head_kv, n_embd, dtype=torch.float32))
        self.wo = nn.Parameter(torch.empty(n_embd, head_dim * n_head, dtype=torch.float32))
        self.q_norm = nn.Parameter(torch.ones(head_dim, dtype=torch.float32))
        self.k_norm = nn.Parameter(torch.ones(head_dim, dtype=torch.float32))

        self.has_idx = idx_heads > 0 and idx_dim > 0 and kpool > 0
        if self.has_idx:
            self.idx_q_proj = nn.Parameter(torch.empty(idx_heads * idx_dim, n_embd, dtype=torch.float32))
            self.idx_k_proj = nn.Parameter(torch.empty(idx_dim, n_embd, dtype=torch.float32))
            self.idx_q_norm = nn.Parameter(torch.ones(idx_dim, dtype=torch.float32))
            self.idx_k_norm = nn.Parameter(torch.ones(idx_dim, dtype=torch.float32))

    def _qsa_mask(self, cur: torch.Tensor) -> torch.Tensor | None:
        B, L, _ = cur.shape
        if not self.has_idx or L <= self.idx_top_k:
            return None
        kpool = self.kpool
        n_pool = L // kpool
        n_top_pool = min(n_pool, self.idx_top_k // kpool)
        if n_top_pool >= n_pool:
            return None

        k_raw = F.linear(cur.to(self.idx_k_proj.dtype), self.idx_k_proj).float()  # [B, L, idx_dim]
        pooled = k_raw[:, : n_pool * kpool].reshape(B, n_pool, kpool, self.idx_dim).mean(dim=2)
        pooled = _rms_norm(pooled, self.idx_k_norm.view(1, 1, self.idx_dim), self.rms_eps)
        # Rotate each pooled block to its first member's position (0, kpool, 2*kpool, ...)
        pos_p = torch.arange(n_pool, device=cur.device, dtype=torch.float32) * float(kpool)
        half = self.rope_dim // 2
        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.rope_dim, 2, device=cur.device, dtype=torch.float32) / self.rope_dim))
        freqs = torch.outer(pos_p, inv_freq)
        cos, sin = freqs.cos()[None, :, :], freqs.sin()[None, :, :]
        pr = pooled[..., : self.rope_dim]
        p1, p2 = pr[..., :half], pr[..., half:]
        pooled = torch.cat([p1 * cos - p2 * sin, p2 * cos + p1 * sin, pooled[..., self.rope_dim :]], dim=-1)

        q = F.linear(cur.to(self.idx_q_proj.dtype), self.idx_q_proj).float().reshape(B, L, self.idx_heads, self.idx_dim)
        q = _rms_norm(q, self.idx_q_norm.view(1, 1, 1, self.idx_dim), self.rms_eps)
        q = _apply_partial_neox_rope(q, self.rope_dim, self.rope_theta)

        # Lightning indexer score: sum_h ReLU(q_h . k_p) / sqrt(idx_dim)
        scores = torch.einsum("blhd,bpd->blhp", q, pooled)
        scores = F.relu(scores).sum(dim=2) / math.sqrt(float(self.idx_dim))  # [B, L, n_pool]
        # Causal pool mask: block p is strictly causal for query t if (p+1)*kpool - 1 <= t
        t_idx = torch.arange(L, device=cur.device)[:, None]
        p_end = (torch.arange(n_pool, device=cur.device)[None, :] + 1) * kpool - 1
        scores = scores.masked_fill(p_end > t_idx, float("-inf"))
        _, top_p = torch.topk(scores, n_top_pool, dim=-1)  # [B, L, n_top_pool]

        mask = torch.full((B, L, L), float("-inf"), device=cur.device, dtype=torch.float32)
        # Keep selected blocks
        base_cells = top_p.unsqueeze(-1) * kpool + torch.arange(kpool, device=cur.device).view(1, 1, 1, kpool)
        mask.scatter_(-1, base_cells.reshape(B, L, -1).clamp(max=L - 1), 0.0)
        # Keep incomplete causal tail (up to kpool-1 tokens ending at t)
        for off in range(kpool):
            idx = (t_idx - off).clamp(min=0).expand(B, L).unsqueeze(-1)
            mask.scatter_(-1, idx, 0.0)
        # Enforce strict causality
        causal = torch.triu(torch.ones((L, L), device=cur.device, dtype=torch.bool), diagonal=1)
        mask = mask.masked_fill(causal[None, :, :], float("-inf"))
        return mask

    def forward(self, cur: torch.Tensor) -> torch.Tensor:
        B, L, _ = cur.shape
        q_full = F.linear(cur.to(self.wq.dtype), self.wq).reshape(B, L, self.n_head, 2 * self.head_dim)
        q = _rms_norm(q_full[..., : self.head_dim], self.q_norm.view(1, 1, 1, self.head_dim), self.rms_eps)
        gate = q_full[..., self.head_dim :].reshape(B, L, self.n_head * self.head_dim)

        k = F.linear(cur.to(self.wk.dtype), self.wk).reshape(B, L, self.n_head_kv, self.head_dim)
        k = _rms_norm(k, self.k_norm.view(1, 1, 1, self.head_dim), self.rms_eps)
        v = F.linear(cur.to(self.wv.dtype), self.wv).reshape(B, L, self.n_head_kv, self.head_dim)

        q = _apply_partial_neox_rope(q, self.rope_dim, self.rope_theta)
        k = _apply_partial_neox_rope(k, self.rope_dim, self.rope_theta)

        if self.n_head != self.n_head_kv:
            rep = self.n_head // self.n_head_kv
            k = k.repeat_interleave(rep, dim=2)
            v = v.repeat_interleave(rep, dim=2)

        qh = q.float().transpose(1, 2)  # [B, H, L, D]
        kh = k.float().transpose(1, 2)
        vh = v.float().transpose(1, 2)
        att = torch.matmul(qh, kh.transpose(-2, -1)) / math.sqrt(float(self.head_dim))
        qsa_m = self._qsa_mask(cur)
        if qsa_m is not None:
            att = att + qsa_m.unsqueeze(1)
        else:
            causal = torch.triu(torch.ones((L, L), device=cur.device, dtype=torch.bool), diagonal=1)
            att = att.masked_fill(causal[None, None, :, :], float("-inf"))
        probs = torch.softmax(att, dim=-1)
        out = torch.matmul(probs, vh).transpose(1, 2).reshape(B, L, self.n_head * self.head_dim)
        out = out * torch.sigmoid(gate.float())
        return F.linear(out.to(self.wo.dtype), self.wo).to(cur.dtype)


class Qwen4ExpMoE(nn.Module):
    """Sparse MoE + sigmoid-gated shared expert (`build_layer_ffn`) with `+0 B` `switch_hook`."""

    def __init__(self, n_embd: int, n_expert: int, n_expert_used: int, n_ff_exp: int, n_ff_shexp: int):
        super().__init__()
        self.n_embd = n_embd
        self.n_expert = n_expert
        self.n_expert_used = n_expert_used
        self.n_ff_exp = n_ff_exp
        self.n_ff_shexp = n_ff_shexp
        self.gate_inp = nn.Parameter(torch.empty(n_expert, n_embd, dtype=torch.float32))
        self.gate_exps = nn.Parameter(torch.empty(n_expert, n_ff_exp, n_embd, dtype=torch.float32))
        self.up_exps = nn.Parameter(torch.empty(n_expert, n_ff_exp, n_embd, dtype=torch.float32))
        self.down_exps = nn.Parameter(torch.empty(n_expert, n_embd, n_ff_exp, dtype=torch.float32))

        self.has_shexp = n_ff_shexp > 0
        if self.has_shexp:
            self.gate_inp_shexp = nn.Parameter(torch.empty(1, n_embd, dtype=torch.float32))
            self.gate_shexp = nn.Parameter(torch.empty(n_ff_shexp, n_embd, dtype=torch.float32))
            self.up_shexp = nn.Parameter(torch.empty(n_ff_shexp, n_embd, dtype=torch.float32))
            self.down_shexp = nn.Parameter(torch.empty(n_embd, n_ff_shexp, dtype=torch.float32))
        self.switch_hook = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.n_embd)
        T = x_flat.shape[0]
        if T == 0:
            return torch.zeros_like(x)

        logits = F.linear(x_flat.float(), self.gate_inp.float())
        probs = torch.softmax(logits, dim=-1)
        weights, topk_idx = torch.topk(probs, self.n_expert_used, dim=-1)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)

        flat_exp = topk_idx.reshape(-1)
        flat_tok = torch.arange(T, device=x.device).unsqueeze(1).expand(T, self.n_expert_used).reshape(-1)
        flat_w = weights.reshape(-1)
        order = torch.argsort(flat_exp, stable=True)
        exp_s, tok_s, w_s = flat_exp[order], flat_tok[order], flat_w[order]
        counts = torch.bincount(exp_s, minlength=self.n_expert).tolist()

        act_parts: list[torch.Tensor] = []
        slices: list[tuple[int, int, int]] = []
        off = 0
        for e, cnt in enumerate(counts):
            if cnt == 0:
                continue
            x_e = x_flat[tok_s[off : off + cnt]]
            g_e = F.linear(x_e.to(self.gate_exps.dtype), self.gate_exps[e]).float()
            u_e = F.linear(x_e.to(self.up_exps.dtype), self.up_exps[e]).float()
            act_parts.append((F.silu(g_e) * u_e).to(x.dtype))
            slices.append((e, off, cnt))
            off += cnt

        act_all = self.switch_hook(torch.cat(act_parts, dim=0))
        out = torch.zeros((T, self.n_embd), device=x.device, dtype=torch.float32)
        for e, s_off, cnt in slices:
            down_e = F.linear(act_all[s_off : s_off + cnt].to(self.down_exps.dtype), self.down_exps[e]).float()
            out.index_add_(0, tok_s[s_off : s_off + cnt], down_e * w_s[s_off : s_off + cnt, None])

        if self.has_shexp:
            sg = F.linear(x_flat.to(self.gate_shexp.dtype), self.gate_shexp).float()
            su = F.linear(x_flat.to(self.up_shexp.dtype), self.up_shexp).float()
            s_act = (F.silu(sg) * su).to(x.dtype)
            if self.n_ff_shexp == self.n_ff_exp:
                s_act = self.switch_hook(s_act)
            s_out = F.linear(s_act.to(self.down_shexp.dtype), self.down_shexp).float()
            s_gate = torch.sigmoid(F.linear(x_flat.float(), self.gate_inp_shexp.float()))
            out = out + s_out * s_gate

        return out.reshape(orig_shape).to(x.dtype)


class Qwen4ExpLayer(nn.Module):
    def __init__(
        self,
        il: int,
        n_embd: int,
        hc: int,
        hc_low_rank: int,
        rms_eps: float,
        attn: nn.Module,
        mlp: Qwen4ExpMoE,
        ple: Qwen4ExpPLE | None = None,
    ):
        super().__init__()
        self.il = il
        self.ple = ple
        self.hc_attn = Qwen4ExpHCMix(n_embd, hc, hc_low_rank, has_inject=True, rms_eps=rms_eps)
        self.attn = attn
        self.hc_ffn = Qwen4ExpHCMix(n_embd, hc, hc_low_rank, has_inject=True, rms_eps=rms_eps)
        self.mlp = mlp

    def forward(self, res_hc: torch.Tensor, ple_emb: torch.Tensor | None) -> torch.Tensor:
        if self.ple is not None and ple_emb is not None:
            res_hc = self.ple(ple_emb, res_hc)
        cur, inj_a = self.hc_attn.mix(res_hc)
        assert inj_a is not None
        res_hc = self.hc_attn.combine(res_hc, self.attn(cur), inj_a)
        cur, inj_f = self.hc_ffn.mix(res_hc)
        assert inj_f is not None
        res_hc = self.hc_ffn.combine(res_hc, self.mlp(cur), inj_f)
        return res_hc


class Qwen4ExpBackbone(nn.Module):
    def __init__(
        self,
        n_vocab: int,
        n_embd: int,
        hc: int,
        hc_low_rank: int,
        rms_eps: float,
        layers: nn.ModuleList,
        ple_cfg: dict | None,
    ):
        super().__init__()
        self.n_embd = n_embd
        self.hc = hc
        self.embed_tokens = nn.Embedding(n_vocab, n_embd)
        self.layers = layers
        self.hc_head = Qwen4ExpHCMix(n_embd, hc, hc_low_rank, has_inject=False, rms_eps=rms_eps)
        self.ple_cfg = ple_cfg
        if ple_cfg is not None:
            self.ple_embd = nn.Embedding(ple_cfg["n_rows"], ple_cfg["head_dim"])
        else:
            self.ple_embd = None
        self._grad_ckpt = False
        self._gc_kwargs: dict = {"use_reentrant": False}

    def _compute_ple_emb(self, input_ids: torch.Tensor) -> torch.Tensor | None:
        if self.ple_embd is None or self.ple_cfg is None:
            return None
        B, L = input_ids.shape
        ids_np = input_ids.detach().cpu().numpy().astype(np.int64)
        n_gram = self.ple_cfg["ngram_size"]
        per_gram = self.ple_cfg["heads_per_ngram"]
        n_heads = (n_gram - 1) * per_gram
        eos = int(self.ple_cfg["eos_token_id"])
        mults = [int(m) & 0xFFFFFFFFFFFFFFFF for m in self.ple_cfg["layer_multipliers"]]
        vocabs = [int(v) for v in self.ple_cfg["head_vocab_sizes"]]
        offsets = [int(o) for o in self.ple_cfg["head_offsets"]]
        idx = np.empty((B, L, n_heads), dtype=np.int64)
        for b in range(B):
            row = ids_np[b]
            for i in range(L):
                ctx = [int(row[i])]
                cut = False
                for s in range(1, n_gram):
                    t = -1 if (cut or i - s < 0) else int(row[i - s])
                    cut = cut or t < 0 or t == eos
                    ctx.append(eos if cut else t)
                for n in range(2, n_gram + 1):
                    mixed = (ctx[0] * mults[0]) & 0xFFFFFFFFFFFFFFFF
                    for j in range(1, n):
                        mixed ^= (ctx[j] * mults[j]) & 0xFFFFFFFFFFFFFFFF
                    base = (n - 2) * per_gram
                    for g in range(per_gram):
                        hi = base + g
                        idx[b, i, hi] = (mixed % vocabs[hi]) + offsets[hi]
        idx_t = torch.from_numpy(idx).to(self.ple_embd.weight.device)
        emb = self.ple_embd(idx_t)  # [B, L, n_heads, head_dim]
        return emb.reshape(B, L, n_heads * self.ple_cfg["head_dim"]).to(self.embed_tokens.weight.dtype)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        ple_emb = self._compute_ple_emb(input_ids)
        inp = self.embed_tokens(input_ids)
        res_hc = inp.unsqueeze(2).expand(-1, -1, self.hc, -1).contiguous()
        for layer in self.layers:
            if self._grad_ckpt and torch.is_grad_enabled():
                res_hc = torch.utils.checkpoint.checkpoint(layer, res_hc, ple_emb, **self._gc_kwargs)
            else:
                res_hc = layer(res_hc, ple_emb)
        cur, _ = self.hc_head.mix(res_hc)
        return cur


class Qwen4ExpStudent(nn.Module):
    def __init__(self, model: Qwen4ExpBackbone, lm_head: nn.Linear, config: SimpleNamespace):
        super().__init__()
        self.model = model
        self.lm_head = lm_head
        self.config = config
        self._gc_kwargs = {"use_reentrant": False}

    def forward(self, input_ids: torch.Tensor, **kwargs) -> SimpleNamespace:
        h = self.model(input_ids)
        return SimpleNamespace(logits=self.lm_head(h))

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs: dict | None = None):
        self._gc_kwargs = gradient_checkpointing_kwargs or {"use_reentrant": False}
        self.model._grad_ckpt = True
        self.model._gc_kwargs = self._gc_kwargs


def build_qwen4exp_student(
    art: lattice.Artifact,
    kvs: dict,
    ggml_lib: str | None,
    floats_fn,
    device: str = "cpu",
    frozen_bf16: bool = False,
) -> Qwen4ExpStudent:
    p = "qwen4exp."
    n_layer = int(kvs[f"{p}block_count"])
    n_embd = int(kvs[f"{p}embedding_length"])
    n_vocab = int(art.tensors["token_embd.weight"]["dims"][1])
    hc = int(kvs[f"{p}hyper_connection.count"])
    hc_low = int(kvs[f"{p}hyper_connection.low_rank"])
    rms_eps = float(kvs[f"{p}attention.layer_norm_rms_epsilon"])
    n_head = int(kvs[f"{p}attention.head_count"])
    n_head_kv = int(kvs[f"{p}attention.head_count_kv"])
    head_dim = int(kvs[f"{p}attention.key_length"])
    rope_dim = int(kvs.get(f"{p}rope.dimension_count", head_dim))
    rope_theta = float(kvs.get(f"{p}rope.freq_base", 10000000.0))
    recr = [bool(x) for x in kvs[f"{p}attention.recurrent_layers"]]
    compress = [int(x) for x in kvs.get(f"{p}attention.compress_ratios", [0] * n_layer)]
    idx_heads = int(kvs.get(f"{p}attention.indexer.head_count", 0) or 0)
    idx_dim = int(kvs.get(f"{p}attention.indexer.key_length", 0) or 0)
    idx_top_k = int(kvs.get(f"{p}attention.indexer.top_k", 0) or 0)
    ssm_k_heads = int(kvs[f"{p}ssm.group_count"])
    ssm_v_heads = int(kvs[f"{p}ssm.time_step_rank"])
    ssm_dim = int(kvs[f"{p}ssm.state_size"])
    ssm_conv = int(kvs[f"{p}ssm.conv_kernel"])
    n_expert = int(kvs[f"{p}expert_count"])
    n_expert_used = int(kvs[f"{p}expert_used_count"])
    raw_ff_exp = kvs[f"{p}expert_feed_forward_length"]
    ff_exp_arr = [int(x) for x in raw_ff_exp] if isinstance(raw_ff_exp, (list, tuple)) else [int(raw_ff_exp)] * n_layer
    n_ff_shexp = int(kvs.get(f"{p}expert_shared_feed_forward_length", 0) or 0)

    ple_layers = {int(x) for x in kvs.get(f"{p}ple.layers", [])}
    ple_cfg = None
    if ple_layers and "per_layer_token_embd.weight" in art.tensors:
        ple_t = art.tensors["per_layer_token_embd.weight"]
        ple_cfg = {
            "head_dim": int(ple_t["dims"][0]),
            "n_rows": int(ple_t["dims"][1]),
            "ngram_size": int(kvs[f"{p}ple.ngram_size"]),
            "heads_per_ngram": int(kvs[f"{p}ple.heads_per_ngram"]),
            "eos_token_id": int(kvs[f"{p}ple.eos_token_id"]),
            "layer_multipliers": list(kvs[f"{p}ple.layer_multipliers"]),
            "head_vocab_sizes": list(kvs[f"{p}ple.head_vocab_sizes"]),
            "head_offsets": list(kvs[f"{p}ple.head_offsets"]),
            "conv_kernel": int(kvs[f"{p}ple.conv_kernel"]),
        }

    def _f(name: str) -> torch.Tensor:
        return torch.from_numpy(floats_fn(art, name, ggml_lib).copy())

    layers = nn.ModuleList()
    for il in range(n_layer):
        if recr[il]:
            attn: nn.Module = Qwen4ExpGDN(n_embd, ssm_k_heads, ssm_v_heads, ssm_dim, ssm_conv, rms_eps)
            attn.wqkv_gate.data = _f(f"blk.{il}.attn_qkv_gate.weight")
            attn.ssm_beta_alpha.data = _f(f"blk.{il}.ssm_beta_alpha.weight")
            attn.ssm_conv1d.data = _f(f"blk.{il}.ssm_conv1d.weight")
            attn.ssm_a.data = _f(f"blk.{il}.ssm_a")
            attn.ssm_dt.data = _f(f"blk.{il}.ssm_dt.bias")
            attn.ssm_norm.data = _f(f"blk.{il}.ssm_norm.weight")
            attn.ssm_out.data = _f(f"blk.{il}.ssm_out.weight")
        else:
            attn = Qwen4ExpQSA(
                n_embd, n_head, n_head_kv, head_dim, rope_dim, rope_theta, rms_eps,
                idx_heads, idx_dim, idx_top_k, compress[il],
            )
            attn.wq.data = _f(f"blk.{il}.attn_q.weight")
            attn.wk.data = _f(f"blk.{il}.attn_k.weight")
            attn.wv.data = _f(f"blk.{il}.attn_v.weight")
            attn.wo.data = _f(f"blk.{il}.attn_output.weight")
            attn.q_norm.data = _f(f"blk.{il}.attn_q_norm.weight")
            attn.k_norm.data = _f(f"blk.{il}.attn_k_norm.weight")
            if attn.has_idx:
                attn.idx_q_proj.data = _f(f"blk.{il}.indexer.q_proj.weight")
                attn.idx_k_proj.data = _f(f"blk.{il}.indexer.k_proj.weight")
                attn.idx_q_norm.data = _f(f"blk.{il}.indexer.q_norm.weight")
                attn.idx_k_norm.data = _f(f"blk.{il}.indexer.k_norm.weight")

        mlp = Qwen4ExpMoE(n_embd, n_expert, n_expert_used, ff_exp_arr[il], n_ff_shexp)
        mlp.gate_inp.data = _f(f"blk.{il}.ffn_gate_inp.weight")
        mlp.gate_exps.data = _f(f"blk.{il}.ffn_gate_exps.weight")
        mlp.up_exps.data = _f(f"blk.{il}.ffn_up_exps.weight")
        mlp.down_exps.data = _f(f"blk.{il}.ffn_down_exps.weight")
        if mlp.has_shexp:
            mlp.gate_inp_shexp.data = _f(f"blk.{il}.ffn_gate_inp_shexp.weight").reshape(1, n_embd)
            mlp.gate_shexp.data = _f(f"blk.{il}.ffn_gate_shexp.weight")
            mlp.up_shexp.data = _f(f"blk.{il}.ffn_up_shexp.weight")
            mlp.down_shexp.data = _f(f"blk.{il}.ffn_down_shexp.weight")

        ple_mod = None
        if il in ple_layers and ple_cfg is not None:
            ple_dim = (ple_cfg["ngram_size"] - 1) * ple_cfg["heads_per_ngram"] * ple_cfg["head_dim"]
            ple_mod = Qwen4ExpPLE(n_embd, hc, ple_dim, ple_cfg["conv_kernel"], ple_cfg["ngram_size"], rms_eps)
            ple_mod.ple_key.data = _f(f"blk.{il}.ple_key.weight")
            ple_mod.ple_value.data = _f(f"blk.{il}.ple_value.weight")
            ple_mod.norm_key.data = _f(f"blk.{il}.ple_norm_key.weight")
            ple_mod.norm_query.data = _f(f"blk.{il}.ple_norm_query.weight")
            ple_mod.norm_conv.data = _f(f"blk.{il}.ple_norm_conv.weight")
            ple_mod.conv1d.data = _f(f"blk.{il}.ple_conv1d.weight")

        layer = Qwen4ExpLayer(il, n_embd, hc, hc_low, rms_eps, attn, mlp, ple_mod)
        layer.hc_attn.norm.data = _f(f"blk.{il}.hc_attn_norm.weight")
        layer.hc_attn.down_inject.data = _f(f"blk.{il}.hc_attn_down_inject.weight")
        layer.hc_attn.up.data = _f(f"blk.{il}.hc_attn_up.weight")
        layer.hc_ffn.norm.data = _f(f"blk.{il}.hc_ffn_norm.weight")
        layer.hc_ffn.down_inject.data = _f(f"blk.{il}.hc_ffn_down_inject.weight")
        layer.hc_ffn.up.data = _f(f"blk.{il}.hc_ffn_up.weight")
        layers.append(layer)

    backbone = Qwen4ExpBackbone(n_vocab, n_embd, hc, hc_low, rms_eps, layers, ple_cfg)
    backbone.embed_tokens.weight.data = _f("token_embd.weight")
    backbone.hc_head.norm.data = _f("output_hc_norm.weight")
    backbone.hc_head.down.data = _f("output_hc_down.weight")
    backbone.hc_head.up.data = _f("output_hc_up.weight")
    if backbone.ple_embd is not None:
        backbone.ple_embd.weight.data = _f("per_layer_token_embd.weight")

    lm_head = nn.Linear(n_embd, n_vocab, bias=False)
    lm_head.weight.data = _f("output.weight")
    cfg = SimpleNamespace(model_type="qwen4exp", num_hidden_layers=n_layer, hidden_size=n_embd)
    student = Qwen4ExpStudent(backbone, lm_head, cfg)
    if frozen_bf16:
        student = student.to(dtype=torch.bfloat16)
    return student.to(device).eval()
