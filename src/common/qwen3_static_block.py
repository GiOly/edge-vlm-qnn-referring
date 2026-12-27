#!/usr/bin/env python3
"""Static-graph QNN-friendly Qwen3 decoder layers (Zero-Expand 4D GQA, New-KV-Only, full AWQ folding incl. down_proj->up_proj, and optional decoupled A16 BOS KV)."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open


class Conv1x1Linear(nn.Module):
    """1x1 Conv2d Linear drop-in for QNN HTP v81 LPBQ (`QNN_QUANTIZATION_ENCODING_BLOCKWISE_EXPANSION`).

    Stores 2D `.weight` of shape `[out_features, in_features]` identically to `nn.Linear` so safetensors
    loading and lossless AWQ folding work unchanged, while exporting clean `/layers.i/<proj>/Conv` nodes
    that compile natively with HTP v81 LPBQ + weight sharing.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x4 = x.transpose(1, 2).unsqueeze(2)
        w4 = self.weight.unsqueeze(-1).unsqueeze(-1)
        return F.conv2d(x4, w4, None).squeeze(2).transpose(1, 2)


class Qwen3RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rot = torch.cat((-x2, x1), dim=-1)
    return (x * cos) + (rot * sin)


def compute_rope_cos_sin(
    positions: torch.Tensor, head_dim: int = 128, rope_theta: float = 1000000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    freqs = positions.float().unsqueeze(-1) * inv_freq.unsqueeze(0)
    emb = torch.cat([freqs, freqs], dim=-1)
    cos = emb.cos().unsqueeze(0).unsqueeze(0)
    sin = emb.sin().unsqueeze(0).unsqueeze(0)
    return cos, sin


class StaticQwen3Layer(nn.Module):
    """Exact Qwen3 decoder layer (RMSNorm + QK-Norm + RoPE + Zero-Expand 4D GQA + SwiGLU)."""

    def __init__(
        self,
        hidden_size: int = 2048,
        num_heads: int = 16,
        num_kv_heads: int = 8,
        head_dim: int = 128,
        intermediate_size: int = 6144,
        rms_norm_eps: float = 1e-6,
        return_new_kv_only: bool = False,
        use_conv1x1_proj: bool = False,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.gqa_groups = num_heads // num_kv_heads
        self.scale = head_dim ** -0.5
        self.return_new_kv_only = return_new_kv_only
        self.use_conv1x1_proj = use_conv1x1_proj

        def _make_proj(in_f: int, out_f: int) -> nn.Module:
            return Conv1x1Linear(in_f, out_f) if use_conv1x1_proj else nn.Linear(in_f, out_f, bias=False)

        self.input_layernorm = Qwen3RMSNorm(hidden_size, rms_norm_eps)
        self.q_proj = _make_proj(hidden_size, num_heads * head_dim)
        self.k_proj = _make_proj(hidden_size, num_kv_heads * head_dim)
        self.v_proj = _make_proj(hidden_size, num_kv_heads * head_dim)
        self.q_norm = Qwen3RMSNorm(head_dim, rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(head_dim, rms_norm_eps)
        self.o_proj = _make_proj(num_heads * head_dim, hidden_size)

        self.post_attention_layernorm = Qwen3RMSNorm(hidden_size, rms_norm_eps)
        self.gate_proj = _make_proj(hidden_size, intermediate_size)
        self.up_proj = _make_proj(hidden_size, intermediate_size)
        self.down_proj = _make_proj(intermediate_size, hidden_size)

    def load_from_safetensors(self, sf_handle, layer_idx: int) -> None:
        prefix = f"language_model.model.layers.{layer_idx}."
        mapping = {
            "input_layernorm.weight": self.input_layernorm.weight,
            "self_attn.q_proj.weight": self.q_proj.weight,
            "self_attn.k_proj.weight": self.k_proj.weight,
            "self_attn.v_proj.weight": self.v_proj.weight,
            "self_attn.q_norm.weight": self.q_norm.weight,
            "self_attn.k_norm.weight": self.k_norm.weight,
            "self_attn.o_proj.weight": self.o_proj.weight,
            "post_attention_layernorm.weight": self.post_attention_layernorm.weight,
            "mlp.gate_proj.weight": self.gate_proj.weight,
            "mlp.up_proj.weight": self.up_proj.weight,
            "mlp.down_proj.weight": self.down_proj.weight,
        }
        with torch.no_grad():
            for suffix, param in mapping.items():
                tensor = sf_handle.get_tensor(prefix + suffix).float()
                param.copy_(tensor)

    @staticmethod
    def _compute_awq_scale(
        act_mean: torch.Tensor,
        alpha: float,
        scale_clamp: tuple[float, float] = (0.2, 5.0),
    ) -> torch.Tensor:
        if alpha <= 0.0:
            return torch.ones_like(act_mean, dtype=torch.float32)
        s = act_mean.float().clamp(min=1e-4).pow(alpha)
        s = s / torch.sqrt(s.max() * s.min()).clamp(min=1e-6)
        return s.clamp(min=scale_clamp[0], max=scale_clamp[1])

    @staticmethod
    def _prepare_scale_tensor(
        scale_or_act: torch.Tensor | None,
        is_prebuilt_scale: bool,
        alpha: float,
        expected_len: int,
        device: torch.device,
        scale_clamp: tuple[float, float] = (0.2, 5.0),
    ) -> torch.Tensor | None:
        if scale_or_act is None:
            return None
        t = torch.as_tensor(scale_or_act, dtype=torch.float32, device=device).reshape(-1)
        if t.numel() != expected_len:
            raise ValueError(f"Expected AWQ scale length {expected_len}, got {t.numel()}")
        if is_prebuilt_scale:
            return t.clamp(min=scale_clamp[0], max=scale_clamp[1])
        return StaticQwen3Layer._compute_awq_scale(t, alpha=alpha, scale_clamp=scale_clamp)

    @staticmethod
    def _guard_rmsnorm_scale(
        norm_weight: torch.Tensor,
        s: torch.Tensor,
        max_rmsnorm_abs: float | None,
    ) -> torch.Tensor:
        """Clamp scale s from below so norm_weight / s stays within max_rmsnorm_abs (still 100% lossless)."""
        if max_rmsnorm_abs is None or max_rmsnorm_abs <= 0:
            return s
        min_safe_s = norm_weight.float().abs() / float(max_rmsnorm_abs)
        return torch.maximum(s, min_safe_s)

    def apply_awq_down_proj_folding(
        self,
        down_scales: torch.Tensor,
        scale_clamp: tuple[float, float] = (0.2, 5.0),
    ) -> bool:
        """Mathematically lossless SwiGLU down_proj -> up_proj AWQ folding.

        Since SwiGLU computes:
            down_proj(silu(gate_proj(x)) * up_proj(x))
        for any strictly positive vector s in R^{intermediate_size}:
            (down_proj * diag(s))(silu(gate_proj(x)) * (diag(1/s) * up_proj(x)))
            == down_proj(silu(gate_proj(x)) * up_proj(x))
        This protects down_proj salient input channels without touching RMSNorm or SiLU(gate).
        """
        with torch.no_grad():
            s = self._prepare_scale_tensor(
                down_scales,
                is_prebuilt_scale=True,
                alpha=0.0,
                expected_len=self.down_proj.in_features,
                device=self.down_proj.weight.device,
                scale_clamp=scale_clamp,
            )
            if s is None or torch.allclose(s, torch.ones_like(s), atol=1e-6):
                return False
            self.up_proj.weight.div_(s.unsqueeze(1).to(dtype=self.up_proj.weight.dtype))
            self.down_proj.weight.mul_(s.unsqueeze(0).to(dtype=self.down_proj.weight.dtype))
            return True

    def apply_awq_scale_folding(
        self,
        attn_act_mean: torch.Tensor | None = None,
        mlp_act_mean: torch.Tensor | None = None,
        alpha: float = 0.4,
        down_act_mean: torch.Tensor | None = None,
        down_alpha: float | None = None,
        attn_scales: torch.Tensor | None = None,
        mlp_scales: torch.Tensor | None = None,
        down_scales: torch.Tensor | None = None,
        quant_granularity: str = "lpbq",
        fold_mode: str = "auto",
        scale_clamp: tuple[float, float] = (0.2, 5.0),
        max_rmsnorm_abs: float | None = 32.0,
    ) -> dict[str, bool]:
        """Fold mathematically lossless AWQ channel scales into RMSNorm->q/k/v, RMSNorm->gate/up, and down_proj->up_proj.

        Supports either pre-searched per-channel scale vectors (`attn_scales`, `mlp_scales`, `down_scales`)
        loaded from `quantize_awq_mixed.py`, or activation means with `alpha` (backward-compatible).
        Safely guards RMSNorm folding under `per_row` quantization when `fold_mode == "auto"`.
        """
        applied = {"attn_qkv": False, "mlp_gate_up": False, "mlp_down": False}
        if fold_mode == "none":
            return applied
        if fold_mode not in ("auto", "full", "down_only"):
            raise ValueError(f"Unsupported fold_mode: {fold_mode}")

        allow_rmsnorm_fold = fold_mode == "full" or (
            fold_mode == "auto" and quant_granularity in ("lpbq", "groupwise")
        )
        allow_down_fold = fold_mode in ("full", "down_only") or (
            fold_mode == "auto" and (quant_granularity in ("lpbq", "groupwise") or down_scales is not None)
        )

        device = self.q_proj.weight.device
        with torch.no_grad():
            if allow_rmsnorm_fold:
                s_attn = self._prepare_scale_tensor(
                    attn_scales if attn_scales is not None else attn_act_mean,
                    is_prebuilt_scale=(attn_scales is not None),
                    alpha=alpha,
                    expected_len=self.hidden_size,
                    device=device,
                    scale_clamp=scale_clamp,
                )
                if s_attn is not None and not torch.allclose(s_attn, torch.ones_like(s_attn), atol=1e-6):
                    s_attn = self._guard_rmsnorm_scale(self.input_layernorm.weight, s_attn, max_rmsnorm_abs)
                    self.input_layernorm.weight.div_(s_attn.to(dtype=self.input_layernorm.weight.dtype))
                    self.q_proj.weight.mul_(s_attn.unsqueeze(0).to(dtype=self.q_proj.weight.dtype))
                    self.k_proj.weight.mul_(s_attn.unsqueeze(0).to(dtype=self.k_proj.weight.dtype))
                    self.v_proj.weight.mul_(s_attn.unsqueeze(0).to(dtype=self.v_proj.weight.dtype))
                    applied["attn_qkv"] = True

                s_mlp = self._prepare_scale_tensor(
                    mlp_scales if mlp_scales is not None else mlp_act_mean,
                    is_prebuilt_scale=(mlp_scales is not None),
                    alpha=alpha,
                    expected_len=self.hidden_size,
                    device=device,
                    scale_clamp=scale_clamp,
                )
                if s_mlp is not None and not torch.allclose(s_mlp, torch.ones_like(s_mlp), atol=1e-6):
                    s_mlp = self._guard_rmsnorm_scale(self.post_attention_layernorm.weight, s_mlp, max_rmsnorm_abs)
                    self.post_attention_layernorm.weight.div_(s_mlp.to(dtype=self.post_attention_layernorm.weight.dtype))
                    self.gate_proj.weight.mul_(s_mlp.unsqueeze(0).to(dtype=self.gate_proj.weight.dtype))
                    self.up_proj.weight.mul_(s_mlp.unsqueeze(0).to(dtype=self.up_proj.weight.dtype))
                    applied["mlp_gate_up"] = True

            if allow_down_fold:
                eff_down_alpha = alpha if down_alpha is None else down_alpha
                s_down = self._prepare_scale_tensor(
                    down_scales if down_scales is not None else down_act_mean,
                    is_prebuilt_scale=(down_scales is not None),
                    alpha=eff_down_alpha,
                    expected_len=self.down_proj.in_features,
                    device=device,
                    scale_clamp=scale_clamp,
                )
                if s_down is not None:
                    applied["mlp_down"] = self.apply_awq_down_proj_folding(s_down, scale_clamp=scale_clamp)

        return applied

    def apply_rope_qk_norm_equalization(
        self,
        c_min: float = 1.0,
        c_max: float = 8.0,
        min_ratio: float = 1.05,
    ) -> dict[str, Any]:
        """Mathematically lossless RoPE-paired Q/K-norm equalization (`k_norm /= c`, `q_norm *= c`).

        Because Qwen3 RoPE rotates channel pairs `(i, i + head_dim // 2)`, any symmetric scaling vector
        satisfying `c[i] == c[i + head_dim // 2] > 0` commutes identically with RoPE:
            RoPE(q_norm(q) * c) · RoPE(k_norm(k) / c) == RoPE(q_norm(q)) · RoPE(k_norm(k)).
        Scaling down extreme `k_norm.weight` outlier pairs (e.g., Layer 0 dim 50 = 65.0 vs median 1.90)
        shrinks normal-token post-RoPE Key dynamic range ~7x with zero extra memory/FLOPs, preventing
        static per-tensor INT8 `pk_0` quantization from crushing high-frequency RoPE positional dims.
        """
        with torch.no_grad():
            half = self.head_dim // 2
            kn = self.k_norm.weight.float()
            qn = self.q_norm.weight.float()
            kn_max_before = float(kn.abs().max().item())
            qn_max_before = float(qn.abs().max().item())

            k_pair = torch.maximum(kn[:half].abs(), kn[half:].abs()).clamp(min=1e-4)
            q_pair = torch.maximum(qn[:half].abs(), qn[half:].abs()).clamp(min=1e-4)
            ratio = k_pair / q_pair
            c_half = torch.where(
                ratio > float(min_ratio),
                torch.sqrt(ratio).clamp(min=float(c_min), max=float(c_max)),
                torch.ones_like(ratio),
            )
            c = torch.cat([c_half, c_half], dim=0)
            applied = bool(torch.any(c > 1.0 + 1e-6).item())
            if applied:
                self.k_norm.weight.copy_((kn / c).to(dtype=self.k_norm.weight.dtype))
                self.q_norm.weight.copy_((qn * c).to(dtype=self.q_norm.weight.dtype))

            return {
                "applied": applied,
                "num_pairs_scaled": int((c_half > 1.0 + 1e-6).sum().item()),
                "max_c": round(float(c_half.max().item()), 4),
                "kn_max_before": round(kn_max_before, 4),
                "kn_max_after": round(float(self.k_norm.weight.float().abs().max().item()), 4),
                "qn_max_before": round(qn_max_before, 4),
                "qn_max_after": round(float(self.q_norm.weight.float().abs().max().item()), 4),
            }

    def forward(
        self,
        hidden_states: torch.Tensor,
        past_key: torch.Tensor,
        past_value: torch.Tensor,
        attention_mask: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        bos_key: torch.Tensor | None = None,
        bos_value: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seq_len = hidden_states.shape[1]
        residual = hidden_states
        x = self.input_layernorm(hidden_states)

        q = self.q_proj(x).reshape(1, seq_len, self.num_heads, self.head_dim)
        q = self.q_norm(q).transpose(1, 2)  # [1, 16, seq, 128]
        k_cur = self.k_proj(x).reshape(1, seq_len, self.num_kv_heads, self.head_dim)
        k_cur = self.k_norm(k_cur).transpose(1, 2)  # [1, 8, seq, 128]
        v_cur = self.v_proj(x).reshape(1, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, rope_cos, rope_sin)
        k_cur = apply_rope(k_cur, rope_cos, rope_sin)

        # Zero-Expand 4D-only GQA: eliminates both 5D Expand and 5D broadcast/softmax
        q_grp = q.reshape(self.num_kv_heads, self.gqa_groups * seq_len, self.head_dim)

        if bos_key is not None and bos_value is not None:
            # Decoupled BOS KV path (Issue #4):
            # Compute BOS (A16), normal past (INT8), and current (A16/INT8) attention projections
            # separately and concatenate only the A16 attention logits before softmax.
            # This prevents QNN's Concat quantizer from promoting normal INT8 `past_key`/`past_value`
            # to U16 or polluting their scale with BOS massive activations, while remaining 100%
            # mathematically identical to `[bos, past, cur]` attention with zero extra FLOPs!
            past_len = past_key.shape[2]
            total_len = 1 + past_len + seq_len

            bos_k_grp = bos_key.reshape(self.num_kv_heads, 1, self.head_dim)
            past_k_grp = past_key.reshape(self.num_kv_heads, past_len, self.head_dim)
            cur_k_grp = k_cur.reshape(self.num_kv_heads, seq_len, self.head_dim)

            scores_bos = torch.matmul(q_grp, bos_k_grp.transpose(-2, -1)) * self.scale
            scores_past = torch.matmul(q_grp, past_k_grp.transpose(-2, -1)) * self.scale
            scores_cur = torch.matmul(q_grp, cur_k_grp.transpose(-2, -1)) * self.scale
            scores = torch.cat([scores_bos, scores_past, scores_cur], dim=-1)
            scores = scores.reshape(self.num_kv_heads, self.gqa_groups, seq_len, total_len)
            scores = scores + attention_mask
            probs = torch.softmax(scores, dim=-1).reshape(self.num_kv_heads, self.gqa_groups * seq_len, total_len)

            probs_bos = probs[:, :, :1]
            probs_past = probs[:, :, 1 : 1 + past_len]
            probs_cur = probs[:, :, 1 + past_len :]

            bos_v_grp = bos_value.reshape(self.num_kv_heads, 1, self.head_dim)
            past_v_grp = past_value.reshape(self.num_kv_heads, past_len, self.head_dim)
            cur_v_grp = v_cur.reshape(self.num_kv_heads, seq_len, self.head_dim)

            attn_out = (
                torch.matmul(probs_bos, bos_v_grp)
                + torch.matmul(probs_past, past_v_grp)
                + torch.matmul(probs_cur, cur_v_grp)
            ).reshape(1, self.num_heads, seq_len, self.head_dim)
            present_key = None
            present_value = None
        else:
            present_key = torch.cat([past_key, k_cur], dim=2)
            present_value = torch.cat([past_value, v_cur], dim=2)
            total_len = present_key.shape[2]

            k_grp = present_key.reshape(self.num_kv_heads, total_len, self.head_dim)
            v_grp = present_value.reshape(self.num_kv_heads, total_len, self.head_dim)

            scores = torch.matmul(q_grp, k_grp.transpose(-2, -1)) * self.scale
            scores = scores.reshape(self.num_kv_heads, self.gqa_groups, seq_len, total_len)
            scores = scores + attention_mask
            probs = torch.softmax(scores, dim=-1).reshape(self.num_kv_heads, self.gqa_groups * seq_len, total_len)
            attn_out = torch.matmul(probs, v_grp).reshape(1, self.num_heads, seq_len, self.head_dim)

        attn_out = attn_out.transpose(1, 2).reshape(1, seq_len, self.hidden_size)
        h = residual + self.o_proj(attn_out)

        residual2 = h
        hn = self.post_attention_layernorm(h)
        gate = self.gate_proj(hn)
        gate_silu = gate * torch.sigmoid(gate)
        mlp_out = self.down_proj(gate_silu * self.up_proj(hn))
        out = residual2 + mlp_out
        if self.return_new_kv_only:
            return out, k_cur, v_cur
        if present_key is None:
            present_key = torch.cat([bos_key, past_key, k_cur], dim=2)
            present_value = torch.cat([bos_value, past_value, v_cur], dim=2)
        return out, present_key, present_value


def load_awq_scales_artifact(path: str | Path) -> dict[str, Any]:
    """Load searched AWQ scales artifact produced by quantize_awq_mixed.py (.json or .pt)."""
    p = Path(path)
    if p.suffix == ".pt":
        return torch.load(str(p), map_location="cpu", weights_only=False)
    import json

    return json.loads(p.read_text(encoding="utf-8"))


def apply_awq_scales_to_shard(
    shard: nn.Module,
    awq_payload: dict[str, Any],
    quant_granularity: str | None = None,
    fold_mode: str = "auto",
    scale_clamp: tuple[float, float] = (0.2, 5.0),
    max_rmsnorm_abs: float | None = 32.0,
) -> dict[int, dict[str, bool]]:
    """Apply searched per-layer AWQ scales (`attn_qkv`, `mlp_gate_up`, `mlp_down`) to any StaticQwen3* shard."""
    layers_dict = awq_payload.get("layers", awq_payload)
    eff_gran = quant_granularity or awq_payload.get("quant_granularity", "lpbq")
    summary: dict[int, dict[str, bool]] = {}
    for mod, li in zip(shard.layers, shard.layer_indices):
        entry = layers_dict.get(str(li), layers_dict.get(li))
        if not isinstance(entry, dict):
            summary[li] = {"attn_qkv": False, "mlp_gate_up": False, "mlp_down": False}
            continue

        def _get_scale(key: str) -> torch.Tensor | None:
            v = entry.get(key)
            if v is None:
                return None
            if isinstance(v, dict):
                v = v.get("scales")
            return torch.as_tensor(v, dtype=torch.float32) if v is not None else None

        summary[li] = mod.apply_awq_scale_folding(
            attn_scales=_get_scale("attn_qkv"),
            mlp_scales=_get_scale("mlp_gate_up"),
            down_scales=_get_scale("mlp_down"),
            quant_granularity=eff_gran,
            fold_mode=fold_mode,
            scale_clamp=scale_clamp,
            max_rmsnorm_abs=max_rmsnorm_abs,
        )
    return summary


def apply_rope_qk_norm_equalization_to_shard(
    shard: nn.Module,
    c_min: float = 1.0,
    c_max: float = 8.0,
    min_ratio: float = 1.05,
) -> dict[int, dict[str, Any]]:
    """Apply lossless RoPE-paired Q/K-norm equalization to every layer in a StaticQwen3* shard."""
    summary: dict[int, dict[str, Any]] = {}
    for mod, li in zip(shard.layers, shard.layer_indices):
        summary[li] = mod.apply_rope_qk_norm_equalization(c_min=c_min, c_max=c_max, min_ratio=min_ratio)
    return summary


class StaticQwen3Shard(nn.Module):
    """Multi-layer static Qwen3 shard with real InternVL3.5-2B weights and static KV tensors."""

    def __init__(
        self,
        safetensors_path: str | Path | None,
        layer_indices: list[int],
        return_new_kv_only: bool = False,
        use_conv1x1_proj: bool = False,
    ):
        super().__init__()
        self.layer_indices = list(layer_indices)
        self.return_new_kv_only = return_new_kv_only
        self.use_conv1x1_proj = use_conv1x1_proj
        self.layers = nn.ModuleList(
            [
                StaticQwen3Layer(return_new_kv_only=return_new_kv_only, use_conv1x1_proj=use_conv1x1_proj)
                for _ in self.layer_indices
            ]
        )
        if safetensors_path is not None:
            with safe_open(str(safetensors_path), framework="pt") as f:
                for mod, idx in zip(self.layers, self.layer_indices):
                    mod.load_from_safetensors(f, idx)

    def forward(
        self,
        hidden_states: torch.Tensor,
        past_keys: torch.Tensor,
        past_values: torch.Tensor,
        attention_mask: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = hidden_states
        out_ks = []
        out_vs = []
        for i, layer in enumerate(self.layers):
            h, k_out, v_out = layer(h, past_keys[i], past_values[i], attention_mask, rope_cos, rope_sin)
            out_ks.append(k_out)
            out_vs.append(v_out)
        return h, torch.stack(out_ks, dim=0), torch.stack(out_vs, dim=0)


class StaticQwen3PerLayerKVShard(nn.Module):
    """7-layer static Qwen3 shard with separate per-layer KV tensors (enables independent per-layer INT8 KV scales)."""

    def __init__(
        self,
        safetensors_path: str | Path | None,
        layer_indices: list[int],
        use_conv1x1_proj: bool = False,
    ):
        super().__init__()
        self.layer_indices = list(layer_indices)
        self.use_conv1x1_proj = use_conv1x1_proj
        self.layers = nn.ModuleList(
            [StaticQwen3Layer(return_new_kv_only=True, use_conv1x1_proj=use_conv1x1_proj) for _ in self.layer_indices]
        )
        if safetensors_path is not None:
            with safe_open(str(safetensors_path), framework="pt") as f:
                for mod, idx in zip(self.layers, self.layer_indices):
                    mod.load_from_safetensors(f, idx)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        pk_0: torch.Tensor, pk_1: torch.Tensor, pk_2: torch.Tensor, pk_3: torch.Tensor,
        pk_4: torch.Tensor, pk_5: torch.Tensor, pk_6: torch.Tensor,
        pv_0: torch.Tensor, pv_1: torch.Tensor, pv_2: torch.Tensor, pv_3: torch.Tensor,
        pv_4: torch.Tensor, pv_5: torch.Tensor, pv_6: torch.Tensor,
    ):
        pks = (pk_0, pk_1, pk_2, pk_3, pk_4, pk_5, pk_6)
        pvs = (pv_0, pv_1, pv_2, pv_3, pv_4, pv_5, pv_6)
        h = hidden_states
        nks = []
        nvs = []
        for i, layer in enumerate(self.layers):
            h, nk, nv = layer(h, pks[i], pvs[i], attention_mask, rope_cos, rope_sin)
            nks.append(nk)
            nvs.append(nv)
        return (h, nks[0], nks[1], nks[2], nks[3], nks[4], nks[5], nks[6],
                nvs[0], nvs[1], nvs[2], nvs[3], nvs[4], nvs[5], nvs[6])


class StaticQwen3DecoupledBOSPerLayerKVShard(nn.Module):
    """7-layer static Qwen3 shard with decoupled A16 BOS KV inputs + tight normal-token-only INT8 KV cache.

    Graph inputs:
        hidden_states: [1, seq_len, hidden_size]
        attention_mask: [1, 1, seq_len, MAX_KV_LEN] (slot 0 = BOS, slots 1..past_normal = normal past, last seq_len = cur)
        rope_cos, rope_sin: [1, 1, seq_len, head_dim]
        bos_k_0..6, bos_v_0..6: [1, 8, 1, 128] (quantized independently at A16/UFIXED_POINT_16)
        pk_0..6, pv_0..6: [1, 8, MAX_KV_LEN - 1 - seq_len, 128] (normal tokens only, tight INT8 range)
    Graph outputs:
        hidden_out, nk_0..6, nv_0..6 (identical output schema to StaticQwen3PerLayerKVShard)
    """

    def __init__(
        self,
        safetensors_path: str | Path | None,
        layer_indices: list[int],
        use_conv1x1_proj: bool = False,
    ):
        super().__init__()
        self.layer_indices = list(layer_indices)
        self.use_conv1x1_proj = use_conv1x1_proj
        self.layers = nn.ModuleList(
            [StaticQwen3Layer(return_new_kv_only=True, use_conv1x1_proj=use_conv1x1_proj) for _ in self.layer_indices]
        )
        if safetensors_path is not None:
            with safe_open(str(safetensors_path), framework="pt") as f:
                for mod, idx in zip(self.layers, self.layer_indices):
                    mod.load_from_safetensors(f, idx)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        bos_k_0: torch.Tensor, bos_k_1: torch.Tensor, bos_k_2: torch.Tensor, bos_k_3: torch.Tensor,
        bos_k_4: torch.Tensor, bos_k_5: torch.Tensor, bos_k_6: torch.Tensor,
        bos_v_0: torch.Tensor, bos_v_1: torch.Tensor, bos_v_2: torch.Tensor, bos_v_3: torch.Tensor,
        bos_v_4: torch.Tensor, bos_v_5: torch.Tensor, bos_v_6: torch.Tensor,
        pk_0: torch.Tensor, pk_1: torch.Tensor, pk_2: torch.Tensor, pk_3: torch.Tensor,
        pk_4: torch.Tensor, pk_5: torch.Tensor, pk_6: torch.Tensor,
        pv_0: torch.Tensor, pv_1: torch.Tensor, pv_2: torch.Tensor, pv_3: torch.Tensor,
        pv_4: torch.Tensor, pv_5: torch.Tensor, pv_6: torch.Tensor,
    ):
        bos_ks = (bos_k_0, bos_k_1, bos_k_2, bos_k_3, bos_k_4, bos_k_5, bos_k_6)
        bos_vs = (bos_v_0, bos_v_1, bos_v_2, bos_v_3, bos_v_4, bos_v_5, bos_v_6)
        pks = (pk_0, pk_1, pk_2, pk_3, pk_4, pk_5, pk_6)
        pvs = (pv_0, pv_1, pv_2, pv_3, pv_4, pv_5, pv_6)
        h = hidden_states
        nks = []
        nvs = []
        for i, layer in enumerate(self.layers):
            h, nk, nv = layer(
                h,
                pks[i],
                pvs[i],
                attention_mask,
                rope_cos,
                rope_sin,
                bos_key=bos_ks[i],
                bos_value=bos_vs[i],
            )
            nks.append(nk)
            nvs.append(nv)
        return (h, nks[0], nks[1], nks[2], nks[3], nks[4], nks[5], nks[6],
                nvs[0], nvs[1], nvs[2], nvs[3], nvs[4], nvs[5], nvs[6])
