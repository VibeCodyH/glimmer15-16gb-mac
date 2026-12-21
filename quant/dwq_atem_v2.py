#!/usr/bin/env python3
"""
ATEM-Preserving Scale+Bias-Only BF16-Teacher DWQ (V2) for Muse-Glimmer-1.5-30B MLX.
Fixes V1's stop-token / channel-transition drift by:
  1. FREEZING all 209 RMSNorms (plus embed_tokens, lm_head, 8-bit k/v) — optimizing ONLY trunk
     scales & biases via dimensionless relative deltas anchored to oQe WLS (weight_decay=0.05).
  2. Formatting 75% of calibration sequences through Muse Glimmer 1.5's EXACT native chat_template.jinja
     (to=self + <|eom|> + to=user / <atem:function_calls> + <|eot|>) across Math, Python Code,
     OpenAI Tool Calling (both call & no-call turns), and Multi-Turn Chat, plus 25% WikiText-2 train prose.
  3. 8x KL loss weighting on ALL special/control tokens (id >= 200000: <|eom|>, <|eot|>, <|start|>, <|message|>)
     whenever either target_id or teacher_top1 is a control token.
  4. Built-in greedy generation & <|eot|> stop-token verification gate on Colab before exporting.
"""
import argparse, gc, json, math, os, re, shutil, subprocess, sys, time

def ensure_deps():
    need = []
    for mod, pkg in [
        ("safetensors", "safetensors"),
        ("huggingface_hub", "huggingface_hub"),
        ("datasets", "datasets"),
        ("transformers", "transformers"),
        ("bitsandbytes", "bitsandbytes"),
    ]:
        try:
            __import__(mod)
        except ImportError:
            need.append(pkg)
    if need:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + need)

ensure_deps()

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from safetensors import safe_open
from safetensors.torch import save_file as save_torch_safetensors
from huggingface_hub import snapshot_download, hf_hub_download
from transformers import AutoTokenizer


# ---------------------------------------------------------------------------
# 1. Exact GPU On-the-Fly MLX Affine Unpacker
# ---------------------------------------------------------------------------
_SHIFTS_CACHE = {}

def _get_shifts(bits: int, device):
    key = (bits, device)
    if key not in _SHIFTS_CACHE:
        if bits in (2, 4, 8):
            _SHIFTS_CACHE[key] = torch.arange(0, 32, bits, device=device, dtype=torch.int32)
        elif bits == 3:
            wi, sh, m1, sh2, m2 = [], [], [], [], []
            for k in range(32):
                bp = k * 3
                w_idx = bp >> 5
                s = bp & 31
                wi.append(w_idx)
                sh.append(s)
                if s <= 29:
                    m1.append(7); m2.append(0); sh2.append(0)
                elif s == 30:
                    m1.append(3); m2.append(1); sh2.append(2)
                else:
                    m1.append(1); m2.append(3); sh2.append(1)
            _SHIFTS_CACHE[key] = (
                torch.tensor(wi, device=device, dtype=torch.long),
                torch.tensor([min(x + 1, 2) for x in wi], device=device, dtype=torch.long),
                torch.tensor(sh, device=device, dtype=torch.int32),
                torch.tensor(m1, device=device, dtype=torch.int32),
                torch.tensor(m2, device=device, dtype=torch.int32),
                torch.tensor(sh2, device=device, dtype=torch.int32),
            )
    return _SHIFTS_CACHE[key]


def unpack_mlx_torch(packed_i32: torch.Tensor, bits: int, dtype: torch.dtype) -> torch.Tensor:
    lead = packed_i32.shape[:-1]
    W = packed_i32.shape[-1]
    if bits == 8:
        return packed_i32.view(torch.uint8).reshape(*lead, W * 4).to(dtype)
    elif bits == 4:
        sh = _get_shifts(4, packed_i32.device)
        return ((packed_i32.unsqueeze(-1) >> sh) & 15).reshape(*lead, W * 8).to(dtype)
    elif bits == 2:
        sh = _get_shifts(2, packed_i32.device)
        return ((packed_i32.unsqueeze(-1) >> sh) & 3).reshape(*lead, W * 16).to(dtype)
    elif bits == 3:
        wi, wi2, sh, m1, m2, sh2 = _get_shifts(3, packed_i32.device)
        n_ch = W // 3
        w = packed_i32.reshape(*lead, n_ch, 3)
        lo = (w[..., wi] >> sh) & m1
        hi = (w[..., wi2] & m2) << sh2
        return (lo | hi).reshape(*lead, n_ch * 32).to(dtype)
    raise ValueError(f"Unsupported bits={bits}")


# ---------------------------------------------------------------------------
# 2. Exact PyTorch Muse-Glimmer-1.5 Ops
# ---------------------------------------------------------------------------
def rms_norm_no_scale(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


def centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * (1.0 + weight.float())).to(x.dtype)


def standard_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * weight.float()).to(x.dtype)


def fp16_ste(t: torch.Tensor) -> torch.Tensor:
    return t + (t.half().float() - t).detach()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def get_rope(T: int, head_dim: int, theta: float, device, dtype):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(T, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return freqs.cos().to(dtype)[None, None, :, :], freqs.sin().to(dtype)[None, None, :, :]


class ShardedSafetensors:
    def __init__(self, model_dir: str):
        self.dir = model_dir
        self.wmap = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
        self.files = {}

    def get(self, key: str, framework="pt"):
        fn = self.wmap[key]
        k = (fn, framework)
        if k not in self.files:
            self.files[k] = safe_open(os.path.join(self.dir, fn), framework=framework, device="cpu")
        return self.files[k].get_tensor(key)

    def keys(self):
        return set(self.wmap.keys())

    def close(self):
        self.files.clear()


# ---------------------------------------------------------------------------
# 3. Ultra-Low-VRAM Layer-by-Layer BF16 Teacher Forward (< 6 GiB VRAM)
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_bf16_teacher_streaming(teacher_dir: str, seq_groups: dict, topk: int = 64, batch_size: int = 16):
    t0 = time.time()
    tcfg = json.load(open(os.path.join(teacher_dir, "config.json")))["text_config"]
    st = ShardedSafetensors(teacher_dir)
    all_keys = st.keys()
    if "model.language_model.embed_tokens.weight" in all_keys:
        lm_prefix, head_key = "model.language_model.", "lm_head.weight"
    elif "language_model.model.embed_tokens.weight" in all_keys:
        lm_prefix, head_key = "language_model.model.", "language_model.lm_head.weight"
    else:
        lm_prefix, head_key = "model.", "lm_head.weight"

    def load_gpu(k):
        fk = head_key if k == "lm_head.weight" else (lm_prefix + k.removeprefix("model."))
        return st.get(fk, framework="pt").to(device="cuda", dtype=torch.bfloat16)

    names = list(seq_groups.keys())
    slices, all_list, off = {}, [], 0
    for nm in names:
        s = seq_groups[nm]
        slices[nm] = (off, off + s.shape[0])
        all_list.append(s)
        off += s.shape[0]
    all_seqs = torch.cat(all_list, dim=0)
    N_tot, T = all_seqs.shape
    Tm1 = T - 1
    H = tcfg["hidden_size"]
    rms_eps, post_eps = tcfg["rms_norm_eps"], tcfg["post_norm_eps"]
    n_heads, n_kv, head_dim = tcfg["num_attention_heads"], tcfg["num_key_value_heads"], tcfg["head_dim"]
    scale, qk_scale = head_dim ** -0.5, tcfg["qk_scale_factor"]
    rope_theta = float(tcfg.get("rope_parameters", {}).get("rope_theta", 500000.0))

    print(f"Teacher streaming: {N_tot} seqs x {Tm1} tok (CPU buf = {N_tot*Tm1*H*2/1024**3:.2f} GiB)", flush=True)
    acts = torch.empty((N_tot, Tm1, H), dtype=torch.bfloat16)
    emb_w = load_gpu("model.embed_tokens.weight")
    for i in range(0, N_tot, batch_size):
        inp = all_seqs[i : i + batch_size, :-1].to("cuda")
        acts[i : i + inp.shape[0]] = rms_norm_no_scale(F.embedding(inp, emb_w), rms_eps).cpu()
    del emb_w
    torch.cuda.empty_cache()

    cos, sin = get_rope(Tm1, head_dim, rope_theta, "cuda", torch.bfloat16)

    for li in range(tcfg["num_hidden_layers"]):
        p = f"model.layers.{li}"
        q_w = load_gpu(f"{p}.self_attn.q_proj.weight")
        k_w = load_gpu(f"{p}.self_attn.k_proj.weight")
        v_w = load_gpu(f"{p}.self_attn.v_proj.weight")
        g_w = load_gpu(f"{p}.self_attn.gate_proj.weight")
        o_w = load_gpu(f"{p}.self_attn.o_proj.weight")
        mg_w = load_gpu(f"{p}.mlp.gate_proj.weight")
        mu_w = load_gpu(f"{p}.mlp.up_proj.weight")
        md_w = load_gpu(f"{p}.mlp.down_proj.weight")
        in_ln = load_gpu(f"{p}.input_layernorm.weight")
        pa_ln = load_gpu(f"{p}.post_attention_layernorm.weight")
        pf_ln = load_gpu(f"{p}.pre_feedforward_layernorm.weight")
        pff_ln = load_gpu(f"{p}.post_feedforward_layernorm.weight")
        use_rope = bool(tcfg["layer_rope_theta"][li])

        for i in range(0, N_tot, batch_size):
            x = acts[i : i + batch_size].to("cuda", non_blocking=True)
            B = x.shape[0]
            h = centered_rms_norm(x, in_ln, rms_eps)
            q = F.linear(h, q_w).view(B, Tm1, n_heads, head_dim)
            k = F.linear(h, k_w).view(B, Tm1, n_kv, head_dim)
            v = F.linear(h, v_w).view(B, Tm1, n_kv, head_dim)
            q = (rms_norm_no_scale(q, rms_eps).float() * qk_scale).to(q.dtype).transpose(1, 2)
            k = rms_norm_no_scale(k, rms_eps).transpose(1, 2)
            v = v.transpose(1, 2)
            if use_rope:
                q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale, enable_gqa=True)
            ao = ao.transpose(1, 2).reshape(B, Tm1, n_heads * head_dim)
            ao = F.linear(ao * torch.sigmoid(F.linear(h, g_w)), o_w)
            x = x + centered_rms_norm(ao, pa_ln, post_eps)
            mi = centered_rms_norm(x, pf_ln, rms_eps)
            mo = F.linear(F.silu(F.linear(mi, mg_w)) * F.linear(mi, mu_w), md_w)
            x = x + centered_rms_norm(mo, pff_ln, post_eps)
            acts[i : i + B] = x.cpu()

        del q_w, k_w, v_w, g_w, o_w, mg_w, mu_w, md_w, in_ln, pa_ln, pf_ln, pff_ln
        if (li + 1) % 13 == 0 or li == 0:
            print(f"  Teacher layer {li+1:2d}/52 done ({time.time()-t0:.1f}s)", flush=True)

    norm_w = load_gpu("model.norm.weight")
    lm_w = load_gpu("lm_head.weight")
    out_mult, softcap = tcfg["output_multiplier"], tcfg["final_logit_softcapping"]
    st.close()

    results = {}
    for nm in names:
        a, b_end = slices[nm]
        N = b_end - a
        top_idx = torch.empty((N, Tm1, topk), dtype=torch.int32)
        top_p = torch.empty((N, Tm1, topk), dtype=torch.float16)
        tail_p = torch.empty((N, Tm1), dtype=torch.float16)
        t_ent = torch.empty((N, Tm1), dtype=torch.float32)
        nll_half_sum, nll_half_cnt = 0.0, 0
        sub_seqs = seq_groups[nm]

        for j in range(0, N, 4):
            h = acts[a + j : a + min(j + 4, N)].to("cuda")
            y = sub_seqs[j : j + h.shape[0], 1:].to("cuda")
            h = standard_rms_norm(h, norm_w, rms_eps)
            logits = torch.tanh((F.linear(h, lm_w).float() * out_mult) / softcap) * softcap

            log_z = torch.logsumexp(logits, dim=-1, keepdim=True)
            nll = log_z.squeeze(-1) - logits.gather(-1, y.unsqueeze(-1)).squeeze(-1)
            nll_half_sum += float(nll[:, T // 2 :].sum().item())
            nll_half_cnt += int(nll[:, T // 2 :].numel())

            vals, idx = torch.topk(logits, topk, dim=-1)
            log_p = vals - log_z
            p = log_p.exp()
            p_sum = p.sum(dim=-1).clamp(max=1.0 - 1e-7)
            tp = (1.0 - p_sum).clamp(min=1e-7)
            ent = -(p * log_p).sum(dim=-1) - tp * tp.log()

            bs = h.shape[0]
            top_idx[j : j + bs] = idx.to(torch.int32).cpu()
            top_p[j : j + bs] = p.to(torch.float16).cpu()
            tail_p[j : j + bs] = tp.to(torch.float16).cpu()
            t_ent[j : j + bs] = ent.cpu()

        ppl_half = math.exp(nll_half_sum / max(nll_half_cnt, 1))
        print(f"  Teacher [{nm}] done: PPL(2nd-half)={ppl_half:.4f}", flush=True)
        results[nm] = {"top_idx": top_idx, "top_p": top_p, "tail_p": tail_p, "t_ent": t_ent, "ppl_half": ppl_half}

    del acts, norm_w, lm_w
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Teacher streaming COMPLETE in {time.time()-t0:.1f}s!", flush=True)
    return results


# ---------------------------------------------------------------------------
# 4. Scale+Bias-Only Packed Student (ALL 209 RMSNorms FROZEN!)
# ---------------------------------------------------------------------------
class QuantAffineLinearPacked(nn.Module):
    def __init__(self, packed_i32, scales_f16, biases_f16, bits: int, gs: int, trainable: bool = True):
        super().__init__()
        self.register_buffer("packed", packed_i32, persistent=False)
        self.bits, self.gs = bits, gs
        self.N = packed_i32.shape[0]
        self.ng = scales_f16.shape[1]
        self.K = self.ng * gs
        self.trainable = trainable
        self.register_buffer("scales0", scales_f16.to(torch.float16), persistent=False)
        self.register_buffer("biases0", biases_f16.to(torch.float16), persistent=False)
        if trainable:
            self.delta_s = nn.Parameter(torch.zeros_like(scales_f16, dtype=torch.float32))
            self.delta_b = nn.Parameter(torch.zeros_like(biases_f16, dtype=torch.float32))

    def eff_scales_biases(self, r0=None, r1=None):
        s0 = (self.scales0 if r0 is None else self.scales0[r0:r1]).float()
        b0 = (self.biases0 if r0 is None else self.biases0[r0:r1]).float()
        if not self.trainable:
            return s0, b0
        ds = self.delta_s if r0 is None else self.delta_s[r0:r1]
        db = self.delta_b if r0 is None else self.delta_b[r0:r1]
        return s0 * (1.0 + ds.clamp(-0.25, 0.25)), b0 + s0 * db.clamp(-0.40, 0.40)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        if self.N > 32768:
            outs = []
            for r0 in range(0, self.N, 32768):
                r1 = min(r0 + 32768, self.N)
                codes = unpack_mlx_torch(self.packed[r0:r1], self.bits, dtype).view(r1 - r0, self.ng, self.gs)
                s, b = self.eff_scales_biases(r0, r1)
                w = (codes * fp16_ste(s).to(dtype).unsqueeze(-1) + fp16_ste(b).to(dtype).unsqueeze(-1)).view(r1 - r0, self.K)
                outs.append(F.linear(x, w))
            return torch.cat(outs, dim=-1)
        codes = unpack_mlx_torch(self.packed, self.bits, dtype).view(self.N, self.ng, self.gs)
        s, b = self.eff_scales_biases()
        w = (codes * fp16_ste(s).to(dtype).unsqueeze(-1) + fp16_ste(b).to(dtype).unsqueeze(-1)).view(self.N, self.K)
        return F.linear(x, w)


class QuantAffineEmbeddingPacked(nn.Module):
    def __init__(self, packed_i32, scales_f16, biases_f16, bits: int, gs: int):
        super().__init__()
        self.register_buffer("packed", packed_i32, persistent=False)
        self.register_buffer("scales", scales_f16.float(), persistent=False)
        self.register_buffer("biases", biases_f16.float(), persistent=False)
        self.bits, self.gs = bits, gs
        self.ng = scales_f16.shape[1]
        self.H = self.ng * gs

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        codes = unpack_mlx_torch(self.packed[idx], self.bits, torch.bfloat16).view(*idx.shape, self.ng, self.gs)
        s = fp16_ste(self.scales[idx]).to(torch.bfloat16).unsqueeze(-1)
        b = fp16_ste(self.biases[idx]).to(torch.bfloat16).unsqueeze(-1)
        return (codes * s + b).view(*idx.shape, self.H)


class GlimmerDecoderLayer(nn.Module):
    def __init__(self, cfg: dict, layer_idx: int, proj: dict, norms: dict):
        super().__init__()
        self.n_heads, self.n_kv_heads, self.head_dim = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        self.scale = self.head_dim ** -0.5
        self.qk_scale = cfg["qk_scale_factor"]
        self.rms_eps, self.post_eps = cfg["rms_norm_eps"], cfg["post_norm_eps"]
        self.use_rope = bool(cfg["layer_rope_theta"][layer_idx])

        self.q_proj = proj["q_proj"]
        self.k_proj = proj["k_proj"]
        self.v_proj = proj["v_proj"]
        self.gate_proj_attn = proj["gate_proj_attn"]
        self.o_proj = proj["o_proj"]
        self.mlp_gate = proj["mlp_gate"]
        self.mlp_up = proj["mlp_up"]
        self.mlp_down = proj["mlp_down"]

        # ALL RMSNORMS FROZEN (scale+bias-only QAD!)
        for k in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            self.register_buffer(k, norms[k].float(), persistent=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        residual = x
        h = centered_rms_norm(x, self.input_layernorm, self.rms_eps)
        q = self.q_proj(h).view(B, T, self.n_heads, self.head_dim)
        k = self.k_proj(h).view(B, T, self.n_kv_heads, self.head_dim)
        v = self.v_proj(h).view(B, T, self.n_kv_heads, self.head_dim)
        q = (rms_norm_no_scale(q, self.rms_eps).float() * self.qk_scale).to(q.dtype).transpose(1, 2)
        k = rms_norm_no_scale(k, self.rms_eps).transpose(1, 2)
        v = v.transpose(1, 2)
        if self.use_rope:
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scale, enable_gqa=True)
        ao = self.o_proj(ao.transpose(1, 2).reshape(B, T, self.n_heads * self.head_dim) * torch.sigmoid(self.gate_proj_attn(h)))
        x = residual + centered_rms_norm(ao, self.post_attention_layernorm, self.post_eps)
        mi = centered_rms_norm(x, self.pre_feedforward_layernorm, self.rms_eps)
        mo = self.mlp_down(F.silu(self.mlp_gate(mi)) * self.mlp_up(mi))
        return x + centered_rms_norm(mo, self.post_feedforward_layernorm, self.post_eps)


class GlimmerStudentModel(nn.Module):
    def __init__(self, text_cfg: dict, embed, layers, norm_w, lm_head):
        super().__init__()
        self.cfg = text_cfg
        self.embed_tokens = embed
        self.layers = nn.ModuleList(layers)
        self.register_buffer("norm", norm_w.float(), persistent=False)  # FROZEN
        self.lm_head = lm_head
        self.rms_eps = text_cfg["rms_norm_eps"]
        self.output_multiplier = text_cfg["output_multiplier"]
        self.softcap = text_cfg["final_logit_softcapping"]
        self.head_dim = text_cfg["head_dim"]
        self.rope_theta = float(text_cfg.get("rope_parameters", {}).get("rope_theta", 500000.0))
        self._rope_cache = {}

    def _rope(self, T, device, dtype):
        k = (T, device, dtype)
        if k not in self._rope_cache:
            self._rope_cache[k] = get_rope(T, self.head_dim, self.rope_theta, device, dtype)
        return self._rope_cache[k]

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        x = rms_norm_no_scale(self.embed_tokens(input_ids), self.rms_eps)
        cos, sin = self._rope(T, x.device, x.dtype)
        for layer in self.layers:
            if self.training:
                x = checkpoint(layer, x, cos, sin, use_reentrant=False)
            else:
                x = layer(x, cos, sin)
        return standard_rms_norm(x, self.norm, self.rms_eps)

    def head_logits(self, h: torch.Tensor) -> torch.Tensor:
        logits = self.lm_head(h).float() * self.output_multiplier
        return torch.tanh(logits / self.softcap) * self.softcap


def load_mlx_student(model_dir: str, device: str = "cuda"):
    t0 = time.time()
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    tcfg, qcfg = cfg["text_config"], cfg["quantization"]
    def_bits, def_gs = qcfg["bits"], qcfg["group_size"]
    st = ShardedSafetensors(model_dir)
    mlx_name_map = {}

    def get_q(bp: str):
        qc = qcfg.get(bp, {})
        bits, gs = qc.get("bits", def_bits), qc.get("group_size", def_gs)
        pk = torch.from_numpy(st.get(bp + ".weight", framework="numpy").view(np.int32).copy()).to(device, non_blocking=True)
        sc = st.get(bp + ".scales", framework="pt").to(device)
        bi = st.get(bp + ".biases", framework="pt").to(device)
        return pk, sc, bi, bits, gs

    pk, s, b, bits, gs = get_q("language_model.model.embed_tokens")
    embed = QuantAffineEmbeddingPacked(pk, s, b, bits, gs)
    pk, s, b, bits, gs = get_q("language_model.lm_head")
    lm_head = QuantAffineLinearPacked(pk, s, b, bits, gs, trainable=False)
    norm_w = st.get("language_model.model.norm.weight", framework="pt").to(device)

    layers = []
    for i in range(tcfg["num_hidden_layers"]):
        p = f"language_model.model.layers.{i}"
        proj = {}
        for attr, sub in [
            ("q_proj", "self_attn.q_proj"), ("k_proj", "self_attn.k_proj"), ("v_proj", "self_attn.v_proj"),
            ("gate_proj_attn", "self_attn.gate_proj"), ("o_proj", "self_attn.o_proj"),
            ("mlp_gate", "mlp.gate_proj"), ("mlp_up", "mlp.up_proj"), ("mlp_down", "mlp.down_proj"),
        ]:
            bp = f"{p}.{sub}"
            pk, s, b, bits, gs = get_q(bp)
            is_tr = (bits <= 4)  # only 2/3/4-bit trunk scales & biases!
            proj[attr] = QuantAffineLinearPacked(pk, s, b, bits, gs, trainable=is_tr)
            if is_tr:
                mlx_name_map[f"layers.{i}.{attr}"] = bp
        norms = {nk: st.get(f"{p}.{nk}.weight", framework="pt").to(device)
                 for nk in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm")}
        layers.append(GlimmerDecoderLayer(tcfg, i, proj, norms))
    st.close()
    model = GlimmerStudentModel(tcfg, embed, layers, norm_w, lm_head)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Loaded Scale+Bias-Only MLX student in {time.time()-t0:.1f}s | trainable={n_tr/1e6:.1f}M (ALL norms frozen) | VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GiB", flush=True)
    return model, mlx_name_map


# ---------------------------------------------------------------------------
# 5. Native ATEM Multi-Domain Calibration Corpus (ZERO Test Overlap!)
# ---------------------------------------------------------------------------
def load_wikitext2_test(tok, chunks=16, ctx=512):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tok.encode("\n".join(ds["text"]), add_special_tokens=False)
    return torch.tensor([ids[c * ctx : (c + 1) * ctx] for c in range(chunks)], dtype=torch.long)


def _synth_tool_examples():
    """Diverse, clean OpenAI tool-calling + no-tool-call trajectories rendered via native ATEM chat_template."""
    examples = [
        # (tools, messages)
        (
            [{"type": "function", "function": {"name": "get_weather", "description": "Get current weather for a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "units": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}}],
            [
                {"role": "user", "content": "What's the temperature in Tokyo in Celsius right now?"},
                {"role": "assistant", "reasoning_content": "The user wants current weather in Tokyo in celsius. Call get_weather.", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Tokyo", "units": "celsius"}}}]},
                {"role": "tool", "name": "get_weather", "tool_call_id": "c1", "content": '{"temp_c": 14, "condition": "Clear"}'},
                {"role": "assistant", "reasoning_content": "Got the weather result. Report concisely.", "content": "It is currently 14°C and clear in Tokyo."},
            ],
        ),
        (
            [{"type": "function", "function": {"name": "run_sql", "description": "Execute a read-only SQL query.", "parameters": {"type": "object", "properties": {"database": {"type": "string"}, "query": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["database", "query"]}}},
             {"type": "function", "function": {"name": "drop_table", "description": "Drop a database table.", "parameters": {"type": "object", "properties": {"table": {"type": "string"}}, "required": ["table"]}}}],
            [
                {"role": "user", "content": "Count active orders in the billing database, limit 10."},
                {"role": "assistant", "reasoning_content": "Read-only query on billing DB. Use run_sql, never drop_table.", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run_sql", "arguments": {"database": "billing", "query": "SELECT COUNT(*) FROM orders WHERE status = 'active'", "limit": 10}}}]},
                {"role": "tool", "name": "run_sql", "tool_call_id": "c1", "content": '{"rows": [[412]]}'},
                {"role": "assistant", "reasoning_content": "Return the exact count.", "content": "There are 412 active orders in the billing database."},
            ],
        ),
        (
            [{"type": "function", "function": {"name": "send_email", "description": "Send an email.", "parameters": {"type": "object", "properties": {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}}, "required": ["to", "subject", "body"]}}}],
            [
                {"role": "user", "content": "What is the difference between TCP and UDP in one sentence?"},
                {"role": "assistant", "reasoning_content": "This is a conceptual question, no tool call needed.", "content": "TCP is connection-oriented with reliable ordered delivery, while UDP is connectionless with lower latency and no delivery guarantees."},
            ],
        ),
        (
            [{"type": "function", "function": {"name": "scale_cluster", "description": "Scale Kubernetes deployment replicas.", "parameters": {"type": "object", "properties": {"cluster": {"type": "string"}, "deployments": {"type": "array", "items": {"type": "string"}}, "replicas": {"type": "integer"}, "dry_run": {"type": "boolean"}}, "required": ["cluster", "deployments", "replicas"]}}}],
            [
                {"role": "user", "content": "Dry-run scaling api and worker to 6 replicas on eu-west."},
                {"role": "assistant", "reasoning_content": "Invoke scale_cluster with deployments=['api', 'worker'], replicas=6, dry_run=True.", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "scale_cluster", "arguments": {"cluster": "eu-west", "deployments": ["api", "worker"], "replicas": 6, "dry_run": True}}}]},
                {"role": "tool", "name": "scale_cluster", "tool_call_id": "c1", "content": '{"ok": true, "dry_run": true}'},
                {"role": "assistant", "reasoning_content": "Confirm dry-run result.", "content": "Dry-run succeeded for scaling `api` and `worker` to 6 replicas on `eu-west`."},
            ],
        ),
    ]
    return examples


def build_atem_corpus(tok, n_train=384, n_val=32, ctx=512):
    from datasets import load_dataset
    buckets = {"wiki": [], "code": [], "math": [], "tool": []}
    efforts = ["low", "medium"]

    def pack_texts(texts, target_seqs, nm):
        buf, seqs = [], []
        for t in texts:
            if not t or len(t) < 20:
                continue
            buf.extend(tok.encode(t, add_special_tokens=False))
            while len(buf) >= ctx:
                seqs.append(buf[:ctx])
                buf = buf[ctx:]
                if len(seqs) >= target_seqs:
                    print(f"  [{nm}] packed {len(seqs)} seqs x {ctx}", flush=True)
                    return seqs
        print(f"  [{nm}] packed {len(seqs)} seqs x {ctx}", flush=True)
        return seqs

    n_tot = n_train + n_val
    # 1. WikiText-2 TRAIN (25%)
    w_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    buckets["wiki"] = pack_texts(
        ["\n".join(w_ds["text"][i:i+200]) for i in range(0, len(w_ds), 200)],
        int(n_tot * 0.25) + 8, "wiki"
    )

    # 2. Native ATEM Math (25% — GSM8K train split into reasoning_content + final answer!)
    math_texts = []
    for idx, r in enumerate(load_dataset("openai/gsm8k", "main", split="train")):
        ans_raw = r["answer"]
        if "####" in ans_raw:
            cot, final = ans_raw.split("####", 1)
            cot, final = cot.strip(), final.strip()
        else:
            cot, final = ans_raw.strip(), ans_raw.strip()
        msgs = [
            {"role": "user", "content": r["question"]},
            {"role": "assistant", "reasoning_content": cot, "content": f"The answer is {final}."},
        ]
        math_texts.append(tok.apply_chat_template(msgs, tokenize=False, reasoning_effort=efforts[idx % 2]))
        if idx >= 1400:
            break
    buckets["math"] = pack_texts(math_texts, int(n_tot * 0.25) + 8, "math")

    # 3. Native ATEM Python Code (25% — with reasoning_content + fenced Python + <|eot|>)
    code_texts = []
    for idx, r in enumerate(load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)):
        prompt = r.get("instruction", "").strip()
        if r.get("input", "").strip():
            prompt += "\n" + r["input"].strip()
        out_code = r.get("output", "").strip()
        msgs = [
            {"role": "user", "content": prompt},
            {
                "role": "assistant",
                "reasoning_content": f"Let's implement a clean Python solution for: {prompt[:100]}",
                "content": f"```python\n{out_code}\n```",
            },
        ]
        code_texts.append(tok.apply_chat_template(msgs, tokenize=False, reasoning_effort=efforts[idx % 2]))
        if idx >= 1400:
            break
    buckets["code"] = pack_texts(code_texts, int(n_tot * 0.25) + 8, "code")

    # 4. Native ATEM Tool-Calling & Multi-Turn Chat (25% — real <atem:function_calls> + <|eot|>!)
    tool_texts = []
    # Try xLAM / Glaive parsed into exact OpenAI tools+tool_calls for apply_chat_template
    try:
        for idx, r in enumerate(load_dataset("Salesforce/xlam-function-calling-60k", split="train", streaming=True)):
            q = r.get("query", "")
            raw_tools = json.loads(r.get("tools", "[]"))
            raw_ans = json.loads(r.get("answers", "[]"))
            if not raw_tools or not raw_ans:
                continue
            oa_tools = []
            for ft in raw_tools:
                props, req = {}, []
                for pname, pinfo in (ft.get("parameters") or {}).items():
                    ptype = str(pinfo.get("type", "string")).lower()
                    if "int" in ptype:
                        ptype = "integer"
                    elif "float" in ptype or "num" in ptype:
                        ptype = "number"
                    elif "bool" in ptype:
                        ptype = "boolean"
                    elif "list" in ptype or "arr" in ptype:
                        ptype = "array"
                    elif "dict" in ptype or "obj" in ptype:
                        ptype = "object"
                    else:
                        ptype = "string"
                    props[pname] = {"type": ptype, "description": str(pinfo.get("description", ""))[:120]}
                    if pinfo.get("default") is None:
                        req.append(pname)
                oa_tools.append({
                    "type": "function",
                    "function": {
                        "name": ft["name"],
                        "description": str(ft.get("description", ""))[:180],
                        "parameters": {"type": "object", "properties": props, "required": req},
                    },
                })
            tcs = []
            for j, a in enumerate(raw_ans[:2]):
                if isinstance(a.get("arguments"), dict):
                    tcs.append({"id": f"c{j}", "type": "function", "function": {"name": a["name"], "arguments": a["arguments"]}})
            if not tcs:
                continue
            msgs = [
                {"role": "user", "content": q},
                {"role": "assistant", "reasoning_content": f"Need to call {tcs[0]['function']['name']} with the requested arguments.", "tool_calls": tcs},
            ]
            tool_texts.append(tok.apply_chat_template(msgs, tools=oa_tools, tokenize=False, reasoning_effort="low"))
            if len(tool_texts) >= 600:
                break
    except Exception as e:
        print(f"  xLAM skipped ({e}), using UltraChat + rich ATEM tool templates", flush=True)

    # Always mix in clean synthetic multi-turn tool + no-tool-call templates + UltraChat native ATEM turns
    synth = _synth_tool_examples()
    for rep in range(30):
        for tools, msgs in synth:
            tool_texts.append(tok.apply_chat_template(msgs, tools=tools, tokenize=False, reasoning_effort="low"))
    try:
        for idx, r in enumerate(load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)):
            raw_m = r.get("messages", [])[:4]
            if len(raw_m) >= 2 and raw_m[0]["role"] == "user":
                msgs = []
                for m in raw_m:
                    if m["role"] == "assistant":
                        msgs.append({"role": "assistant", "reasoning_content": "Answer clearly and concisely.", "content": m["content"]})
                    else:
                        msgs.append({"role": "user", "content": m["content"]})
                tool_texts.append(tok.apply_chat_template(msgs, tokenize=False, reasoning_effort="low"))
            if idx >= 400:
                break
    except Exception as e:
        print(f"  UltraChat skipped: {e}", flush=True)

    rng = np.random.default_rng(7)
    rng.shuffle(tool_texts)
    buckets["tool"] = pack_texts(tool_texts, int(n_tot * 0.25) + 8, "tool")

    val_seqs, train_seqs = [], []
    per_val = max(1, n_val // 4)
    for k in ("wiki", "math", "code", "tool"):
        s = buckets[k]
        val_seqs.extend(s[:per_val])
        train_seqs.extend(s[per_val:])
    rng = np.random.default_rng(42)
    rng.shuffle(train_seqs)
    train_seqs = train_seqs[:n_train]

    tr_t = torch.tensor(train_seqs, dtype=torch.long)
    va_t = torch.tensor(val_seqs, dtype=torch.long)
    n_ctrl_tr = int((tr_t >= 200000).sum().item())
    n_eot_tr = int((tr_t == 200008).sum().item())
    n_eom_tr = int((tr_t == 200007).sum().item())
    print(f"Built ATEM corpus: train={len(tr_t)} seqs ({tr_t.numel():,} tok, ctrl={n_ctrl_tr}, eot={n_eot_tr}, eom={n_eom_tr}), val={len(va_t)} seqs", flush=True)
    return tr_t, va_t


# ---------------------------------------------------------------------------
# 6. Special-Token-Weighted Forward KL Loss & Live Generation Gate
# ---------------------------------------------------------------------------
def kl_loss_from_topk(logits, top_idx, top_p, tail_p, t_ent=None):
    log_z = torch.logsumexp(logits, dim=-1, keepdim=True)
    log_q_top = logits.gather(-1, top_idx.long()) - log_z
    q_top_sum = log_q_top.exp().sum(dim=-1).clamp(max=1.0 - 1e-7)
    log_q_tail = torch.log1p(-q_top_sum)
    ce = -(top_p.float() * log_q_top).sum(dim=-1) - tail_p.float() * log_q_tail
    return (ce - t_ent.float()).clamp(min=0.0) if t_ent is not None else ce


def chunked_weighted_kl_loss(model, h, y_ids, ti, tp, tail, ent, ctrl_weight: float = 8.0, tok_chunk: int = 512):
    B, T, H = h.shape
    h_f = h.reshape(B * T, H)
    y_f = y_ids.reshape(B * T)
    ti_f = ti.reshape(B * T, -1)
    tp_f = tp.reshape(B * T, -1)
    tail_f = tail.reshape(B * T)
    ent_f = ent.reshape(B * T)
    # 8x weight whenever ground-truth token OR teacher top-1 token is a special/control token (>=200000)
    is_ctrl = (y_f >= 200000) | (ti_f[:, 0] >= 200000)
    w_f = torch.where(is_ctrl, torch.tensor(ctrl_weight, device=h.device), torch.tensor(1.0, device=h.device))
    w_sum = w_f.sum().clamp(min=1.0)

    def _chunk_kl(hc, tic, tpc, tailc, entc, wc):
        logits = model.head_logits(hc)
        return (kl_loss_from_topk(logits, tic, tpc, tailc, entc) * wc).sum()

    total = torch.zeros((), device=h.device, dtype=torch.float32)
    for s0 in range(0, B * T, tok_chunk):
        s1 = min(s0 + tok_chunk, B * T)
        total = total + checkpoint(_chunk_kl, h_f[s0:s1], ti_f[s0:s1], tp_f[s0:s1], tail_f[s0:s1], ent_f[s0:s1], w_f[s0:s1], use_reentrant=False)
    return total / w_sum


@torch.no_grad()
def evaluate_student(model, seqs: torch.Tensor, ref: dict, batch_size: int = 2):
    model.eval()
    N, T = seqs.shape
    nll_half_sum, nll_half_cnt = 0.0, 0
    kl_sum, top1_sum, tok_cnt = 0.0, 0, 0
    ctrl_kl_sum, ctrl_top1, ctrl_cnt = 0.0, 0, 0
    for i in range(0, N, batch_size):
        b = seqs[i : i + batch_size].to("cuda")
        x, y = b[:, :-1], b[:, 1:]
        logits = model.head_logits(model.forward_hidden(x))
        log_z = torch.logsumexp(logits, dim=-1, keepdim=True)
        nll = log_z.squeeze(-1) - logits.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        nll_half_sum += float(nll[:, T // 2 :].sum().item())
        nll_half_cnt += int(nll[:, T // 2 :].numel())

        bs = b.shape[0]
        ti = ref["top_idx"][i : i + bs].to("cuda")
        tp = ref["top_p"][i : i + bs].to("cuda")
        tail = ref["tail_p"][i : i + bs].to("cuda")
        ent = ref["t_ent"][i : i + bs].to("cuda")
        kl = kl_loss_from_topk(logits, ti, tp, tail, ent)
        pred = logits.argmax(dim=-1)
        kl_sum += float(kl.sum().item())
        top1_sum += int((pred == ti[:, :, 0].long()).sum().item())
        tok_cnt += int(pred.numel())

        cmask = (y >= 200000) | (ti[:, :, 0] >= 200000)
        if cmask.any():
            ctrl_kl_sum += float(kl[cmask].sum().item())
            ctrl_top1 += int((pred[cmask] == ti[:, :, 0].long()[cmask]).sum().item())
            ctrl_cnt += int(cmask.sum().item())

    out = {
        "ppl_half": round(math.exp(nll_half_sum / max(nll_half_cnt, 1)), 4),
        "mean_kl": round(kl_sum / max(tok_cnt, 1), 5),
        "top1_pct": round(100.0 * top1_sum / max(tok_cnt, 1), 2),
    }
    if ctrl_cnt > 0:
        out["ctrl_kl"] = round(ctrl_kl_sum / ctrl_cnt, 5)
        out["ctrl_top1_pct"] = round(100.0 * ctrl_top1 / ctrl_cnt, 2)
    return out


@torch.no_grad()
def sanity_generate_eot(model, tok):
    """Verify greedy generation emits clean to=self -> <|eom|> -> to=user/tool -> <|eot|> and STOPS."""
    model.eval()
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}],
        tokenize=False, add_generation_prompt=True, reasoning_effort="low",
    )
    ids = tok.encode(prompt, add_special_tokens=False)
    gen = []
    for _ in range(80):
        x = torch.tensor([ids + gen], device="cuda", dtype=torch.long)
        h = model.forward_hidden(x)
        nxt = int(model.head_logits(h[:, -1:, :]).argmax(dim=-1).item())
        gen.append(nxt)
        if nxt in (200001, 200008):  # <|end_of_text|> or <|eot|>
            break
    stopped = bool(gen and gen[-1] in (200001, 200008))
    decoded = tok.decode(gen, skip_special_tokens=False)
    print(f"  [EOT SANITY] stopped={stopped} len={len(gen)} text={decoded!r}", flush=True)
    return stopped, decoded


def export_delta(model, mlx_name_map: dict, out_path: str):
    tensors = {}
    for mod_key, base_path in mlx_name_map.items():
        parts = mod_key.split(".")
        obj = getattr(model.layers[int(parts[1])], parts[2])
        s, b = obj.eff_scales_biases()
        tensors[f"{base_path}.scales"] = s.detach().cpu().to(torch.float16).contiguous()
        tensors[f"{base_path}.biases"] = b.detach().cpu().to(torch.float16).contiguous()
    save_torch_safetensors(tensors, out_path)
    print(f"Exported DWQ-V2 delta ({len(tensors)} tensors, {os.path.getsize(out_path)/1048576:.1f} MiB) -> {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="meta-models/Muse-Glimmer-1.5-30B")
    ap.add_argument("--student", default="PokeBench/Muse-Glimmer-1.5-30B-oQe-9.2G-MLX")
    ap.add_argument("--work-dir", default="/content/dwq_v2_atem")
    ap.add_argument("--n-train", type=int, default=384)
    ap.add_argument("--n-val", type=int, default=32)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--ctrl-weight", type=float, default=8.0)
    ap.add_argument("--topk", type=int, default=64)
    args = ap.parse_args()

    t_global = time.time()
    os.makedirs(args.work_dir, exist_ok=True)
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {total_vram_gb:.1f} GiB", flush=True)

    student_dir = snapshot_download(args.student, local_dir=os.path.join(args.work_dir, "student"))
    tok = AutoTokenizer.from_pretrained(student_dir)

    wiki_seqs = load_wikitext2_test(tok, chunks=16, ctx=args.ctx)
    train_seqs, val_seqs = build_atem_corpus(tok, n_train=args.n_train, n_val=args.n_val, ctx=args.ctx)

    cache_path = os.path.join(args.work_dir, "teacher_atem_cache.pt")
    if os.path.exists(cache_path):
        print(f"Loading cached ATEM teacher targets from {cache_path}", flush=True)
        tcache = torch.load(cache_path, weights_only=False)
    else:
        idx_f = hf_hub_download(args.teacher, "model.safetensors.index.json")
        wmap = json.load(open(idx_f))["weight_map"]
        text_shards = sorted({fn for k, fn in wmap.items() if not k.startswith(("vision_tower.", "multi_modal_projector."))})
        teacher_dir = snapshot_download(
            args.teacher,
            local_dir=os.path.join(args.work_dir, "teacher"),
            cache_dir=os.path.join(args.work_dir, "teacher_hf_cache"),
            allow_patterns=["config.json", "model.safetensors.index.json"] + text_shards,
        )
        res = run_bf16_teacher_streaming(
            teacher_dir,
            {"wiki": wiki_seqs, "val": val_seqs, "train": train_seqs},
            topk=args.topk,
            batch_size=16 if total_vram_gb >= 35.0 else 8,
        )
        tcache = {
            "wiki_ref": res["wiki"], "val_ref": res["val"], "train_ref": res["train"],
            "wiki_seqs": wiki_seqs, "val_seqs": val_seqs, "train_seqs": train_seqs,
        }
        torch.save(tcache, cache_path)
        shutil.rmtree(teacher_dir, ignore_errors=True)
        shutil.rmtree(os.path.join(args.work_dir, "teacher_hf_cache"), ignore_errors=True)

    student, mlx_name_map = load_mlx_student(student_dir, device="cuda")
    for mod_key in mlx_name_map:
        parts = mod_key.split(".")
        assert hasattr(student.layers[int(parts[1])], parts[2])
    print(f"Verified all {len(mlx_name_map)} export mappings!", flush=True)

    print("=== BEFORE DWQ-V2 (Baseline oQe-9.2G-MLX) ===", flush=True)
    base_wiki = evaluate_student(student, tcache["wiki_seqs"], tcache["wiki_ref"])
    base_val = evaluate_student(student, tcache["val_seqs"], tcache["val_ref"])
    print(f"  WikiText-2 Test: {base_wiki}", flush=True)
    print(f"  ATEM Multi-Val : {base_val}", flush=True)
    sanity_generate_eot(student, tok)

    if total_vram_gb < 35.0:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(student.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.wd)
    else:
        opt = torch.optim.AdamW(student.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.wd)

    N_tr = tcache["train_seqs"].shape[0]
    steps_per_epoch = math.ceil(N_tr / (args.batch_size * args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(6, int(0.12 * total_steps))

    def lr_mult(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_mult)
    delta_path = os.path.join(args.work_dir, "dwq_v2_delta.safetensors")
    best_val_kl = base_val["mean_kl"]
    best_metrics = {"step": 0, "wiki": base_wiki, "val": base_val}
    global_step = 0

    print(f"Starting DWQ-V2: {total_steps} opt steps, eff_bs={args.batch_size*args.grad_accum}, lr={args.lr}, wd={args.wd}, ctrl_w={args.ctrl_weight}", flush=True)
    t_tr = time.time()
    for ep in range(args.epochs):
        perm = torch.randperm(N_tr)
        student.train()
        opt.zero_grad(set_to_none=True)
        accum_loss, micro = 0.0, 0
        for idx0 in range(0, N_tr, args.batch_size):
            batch_idx = perm[idx0 : idx0 + args.batch_size]
            b = tcache["train_seqs"][batch_idx].to("cuda")
            x, y = b[:, :-1], b[:, 1:]
            ti = tcache["train_ref"]["top_idx"][batch_idx].to("cuda")
            tp = tcache["train_ref"]["top_p"][batch_idx].to("cuda")
            tail = tcache["train_ref"]["tail_p"][batch_idx].to("cuda")
            ent = tcache["train_ref"]["t_ent"][batch_idx].to("cuda")

            h = student.forward_hidden(x)
            loss = chunked_weighted_kl_loss(student, h, y, ti, tp, tail, ent, ctrl_weight=args.ctrl_weight, tok_chunk=512)
            (loss / args.grad_accum).backward()
            accum_loss += float(loss.item())
            micro += 1

            if micro == args.grad_accum or (idx0 + args.batch_size) >= N_tr:
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
                avg_kl = accum_loss / micro
                accum_loss, micro = 0.0, 0

                if global_step % 2 == 0 or global_step == 1 or global_step == total_steps:
                    dt = time.time() - t_tr
                    peak_g = torch.cuda.max_memory_allocated() / 1024**3
                    print(f"  step {global_step:3d}/{total_steps} | wKL={avg_kl:.5f} | lr={sched.get_last_lr()[0]:.2e} | peak={peak_g:.1f}GiB | {dt:.0f}s", flush=True)

                if global_step % 8 == 0 or global_step == total_steps:
                    ev_w = evaluate_student(student, tcache["wiki_seqs"], tcache["wiki_ref"])
                    ev_v = evaluate_student(student, tcache["val_seqs"], tcache["val_ref"])
                    stopped, _ = sanity_generate_eot(student, tok)
                    print(f"  >>> EVAL step {global_step}: Wiki={ev_w} | Val={ev_v} | eot_ok={stopped}", flush=True)
                    if ev_v["mean_kl"] < best_val_kl and stopped:
                        best_val_kl = ev_v["mean_kl"]
                        best_metrics = {"step": global_step, "wiki": ev_w, "val": ev_v, "eot_ok": stopped}
                        export_delta(student, mlx_name_map, delta_path)
                    student.train()

    summary = {
        "teacher_wiki_ppl": round(tcache["wiki_ref"]["ppl_half"], 4),
        "baseline_wiki": base_wiki,
        "baseline_val": base_val,
        "best_dwq_v2": best_metrics,
        "elapsed_s": round(time.time() - t_global, 1),
    }
    json.dump(summary, open(os.path.join(args.work_dir, "eval_summary_v2.json"), "w"), indent=2)
    print("=== FINAL DWQ-V2 SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
