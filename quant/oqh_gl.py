"""Muse Glimmer 1.5 PyTorch student supporting affine, oQh v1 row-scale, and oQh v1 group-scale linears,
plus Sliding-Window End-to-End STE QAT (updating actual quantized integer codes + scales + norms)."""
from __future__ import annotations

import gc, glob, json, math, os, sys, threading, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from safetensors import safe_open

import oqh_core as oc

DEV = "cuda" if torch.cuda.is_available() else "cpu"
MODS = dict(
    q="self_attn.q_proj",
    k="self_attn.k_proj",
    v="self_attn.v_proj",
    ag="self_attn.gate_proj",
    o="self_attn.o_proj",
    mg="mlp.gate_proj",
    mu="mlp.up_proj",
    md="mlp.down_proj",
)
NORMS = dict(
    n1="input_layernorm",
    n2="post_attention_layernorm",
    n3="pre_feedforward_layernorm",
    n4="post_feedforward_layernorm",
)
MX = "language_model.model.layers.%d.%s"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def rms(x, eps):
    f = x.float()
    return (f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def cnorm(x, w, eps, add=1.0):
    f = x.float()
    return (f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + eps) * (add + w.float())).to(x.dtype)


class Cfg:
    def __init__(self, d):
        c = json.load(open(d + "/config.json"))
        t = c.get("text_config", c)
        self.t = t
        self.L = t["num_hidden_layers"]
        self.H = t["hidden_size"]
        self.I = t["intermediate_size"]
        self.nh = t["num_attention_heads"]
        self.nk = t["num_key_value_heads"]
        self.hd = t["head_dim"]
        self.eps = t["rms_norm_eps"]
        self.peps = t["post_norm_eps"]
        self.qk = t["qk_scale_factor"]
        self.V = t["vocab_size"]
        self.rope = [bool(x) for x in t["layer_rope_theta"]]
        self.theta = float(t["rope_parameters"]["rope_theta"])
        self.om = t["output_multiplier"]
        self.cap = t["final_logit_softcapping"]
        self._r = {}

    def rot(self, T, dev, dt):
        k = (T, str(dev), dt)
        if k not in self._r:
            f = torch.outer(
                torch.arange(T, device=dev).float(),
                1.0 / self.theta ** (torch.arange(0, self.hd, 2, device=dev).float() / self.hd),
            )
            self._r[k] = (f.cos().to(dt), f.sin().to(dt))
        return self._r[k]


def rotate_rope(x, r):
    a, b = x.chunk(2, -1)
    c, s = r
    return torch.cat([a * c - b * s, b * c + a * s], -1)


def f_h(c, N, x):
    return cnorm(x, N["n1"], c.eps)


def f_a(c, i, lin, h):
    B, T, _ = h.shape
    q = lin("q", h).view(B, T, c.nh, c.hd)
    k = lin("k", h).view(B, T, c.nk, c.hd)
    v = lin("v", h).view(B, T, c.nk, c.hd).transpose(1, 2)
    q = (rms(q, c.eps).float() * c.qk).to(h.dtype).transpose(1, 2)
    k = rms(k, c.eps).transpose(1, 2)
    if c.rope[i]:
        r = c.rot(T, h.device, h.dtype)
        q, k = rotate_rope(q, r), rotate_rope(k, r)
    n = c.nh // c.nk
    k, v = k.repeat_interleave(n, 1), v.repeat_interleave(n, 1)
    a = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=c.hd ** -0.5)
    return a.transpose(1, 2).reshape(B, T, -1) * torch.sigmoid(lin("ag", h))


def f_mid(c, N, lin, x, a):
    return x + cnorm(lin("o", a), N["n2"], c.peps)


def f_m(c, N, x):
    return cnorm(x, N["n3"], c.eps)


def f_d(lin, m):
    return F.silu(lin("mg", m)) * lin("mu", m)


def f_out(c, N, lin, x, d):
    return x + cnorm(lin("md", d), N["n4"], c.peps)


def layer_fwd(c, i, N, lin, x):
    x = f_mid(c, N, lin, x, f_a(c, i, lin, f_h(c, N, x)))
    return f_out(c, N, lin, x, f_d(lin, f_m(c, N, x)))


def logits_of(c, raw):
    return torch.tanh(raw.float() * c.om / c.cap) * c.cap


class Shards:
    def __init__(self, d):
        self.d = d
        ix = d + "/model.safetensors.index.json"
        self.f = {}
        self.m = (
            json.load(open(ix))["weight_map"]
            if os.path.exists(ix)
            else {
                k: os.path.basename(f)
                for f in glob.glob(d + "/*.safetensors")
                for k in safe_open(f, "pt").keys()
            }
        )

    def get(self, k):
        fn = self.m[k]
        if fn not in self.f:
            self.f[fn] = safe_open(f"{self.d}/{fn}", "pt")
        return self.f[fn].get_tensor(k)

    def get_np(self, k):
        with safe_open(f"{self.d}/{self.m[k]}", "np") as f:
            return f.get_tensor(k)


class Teacher:
    def __init__(self, d, keep=None):
        self.c = Cfg(d)
        self.st = Shards(d)
        ks = self.st.m
        self.p, self.hk = next(
            (p, h)
            for p, h in (
                ("model.language_model.", "lm_head.weight"),
                ("language_model.model.", "language_model.lm_head.weight"),
                ("model.", "lm_head.weight"),
            )
            if p + "embed_tokens.weight" in ks
        )
        self.keep = (
            keep
            if keep is not None
            else (DEV == "cuda" and torch.cuda.get_device_properties(0).total_memory > 90e9)
        )
        self.cache = {}
        self.ahead = None
        self.d = d

    def g(self, k):
        return self.st.get(k).to(DEV, torch.bfloat16)

    def read(self, i, st=None):
        st = st or self.st
        return {
            a: st.get(f"{self.p}layers.{i}.{n}.weight").to(torch.bfloat16).clone()
            for a, n in {**MODS, **NORMS}.items()
        }

    def layer(self, i):
        if i in self.cache:
            return self.cache[i]
        if not self.keep:
            self.cache.clear()
        a = self.ahead
        self.ahead = None
        if a:
            a[1].join()
        c = a[2] if a and a[0] == i and a[2] else self.read(i)
        self.cache[i] = L = {n: t.to(DEV) for n, t in c.items()}
        c.clear()
        if i + 1 < self.c.L and not self.keep:
            r = {}
            t = threading.Thread(target=lambda: r.update(self.read(i + 1, Shards(self.d))), daemon=True)
            t.start()
            self.ahead = (i + 1, t, r)
        return L

    def embed(self):
        return self.g(self.p + "embed_tokens.weight")

    def start(self, ids):
        if not hasattr(self, "E"):
            self.E = self.st.get(self.p + "embed_tokens.weight").to(torch.bfloat16)
        return torch.cat([rms(F.embedding(b, self.E).to(DEV), self.c.eps).cpu() for b in ids.split(8)])

    def norm(self):
        return self.g(self.p + "norm.weight")

    def head(self):
        return self.g(self.hk)


plain = lambda L: (lambda n, x: F.linear(x, L[n]))


def _ste_f16(t: torch.Tensor) -> torch.Tensor:
    return t + (t.half().float() - t).detach()


class _SteRowQuant(torch.autograd.Function):
    """Memory-optimal exact LSQ+STE quantization for OqhRowLinear (6.7x less VRAM than autograd!)."""

    @staticmethod
    def forward(ctx, w_lat: torch.Tensor, s: torch.Tensor, nb: float, center: float, dt):
        u = w_lat / s[:, None] + center
        mask = (u >= -0.5) & (u <= nb + 0.5)
        q_hard = u.round().clamp_(0.0, nb)
        out = ((q_hard - center) * s[:, None]).to(dt)
        # Exact LSQ dW_q/ds = (q_hard - c) - mask * (u - c)
        ds_coeff = (q_hard - center).sub_(torch.where(mask, u - center, torch.zeros_like(u))).to(torch.bfloat16)
        ctx.save_for_backward(mask, ds_coeff)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        mask, ds_coeff = ctx.saved_tensors
        gf = grad_out.float()
        grad_s = (gf * ds_coeff.float()).sum(dim=1)
        gf.mul_(mask)
        return gf, grad_s, None, None, None


class _SteGrpQuant(torch.autograd.Function):
    """Memory-optimal exact LSQ+STE quantization for OqhGroupLinear."""

    @staticmethod
    def forward(ctx, w_lat: torch.Tensor, a: torch.Tensor, b: torch.Tensor, nb: float, gs: int, dt):
        n, g = a.shape
        u = (w_lat.view(n, g, gs) - b[..., None]) / a[..., None]
        mask = (u >= -0.5) & (u <= nb + 0.5)
        q_hard = u.round().clamp_(0.0, nb)
        out = (q_hard * a[..., None] + b[..., None]).view(n, -1).to(dt)
        da_coeff = (q_hard - torch.where(mask, u, torch.zeros_like(u))).to(torch.bfloat16)
        ctx.save_for_backward(mask, da_coeff)
        ctx.gs = gs
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        mask, da_coeff = ctx.saved_tensors
        n, g, gs = mask.shape
        gf = grad_out.view(n, g, gs).float()
        grad_a = (gf * da_coeff.float()).sum(dim=-1)
        grad_b = (gf * (~mask)).sum(dim=-1)
        gf.mul_(mask)
        return gf.view(n, -1), grad_a, grad_b, None, None, None


class AffineLinear(nn.Module):
    """Standard MLX affine quantized linear (optional scale/bias tuning)."""

    def __init__(self, pk, sc, bi, bits, gs=128, dev=DEV):
        super().__init__()
        self.bits = bits
        self.gs = gs
        self.register_buffer("pk", pk.to(dev), persistent=False)
        self.register_buffer("s0", sc.to(dev).half(), persistent=False)
        self.register_buffer("b0", bi.to(dev).half(), persistent=False)
        self.ds = None
        self.db = None

    def enable_scale_train(self):
        self.ds = nn.Parameter(torch.zeros_like(self.s0, dtype=torch.float32))
        self.db = nn.Parameter(torch.zeros_like(self.s0, dtype=torch.float32))

    def sb(self):
        a, b = self.s0.float(), self.b0.float()
        if self.ds is not None:
            a = a * (1.0 + self.ds.clamp(-0.25, 0.25))
            b = b + a * self.db.clamp(-0.5, 0.5)
        return a, b

    def dequant_rows(self, lo: int, hi: int, dt=torch.bfloat16):
        a, b = self.sb()
        a, b = _ste_f16(a[lo:hi]), _ste_f16(b[lo:hi])
        c = oc.unpack_mlx(self.pk[lo:hi], self.bits)
        n, g = a.shape
        return (c.view(n, g, self.gs).float() * a[..., None] + b[..., None]).view(n, -1).to(dt)

    def dequant_plain(self, dt=torch.bfloat16):
        n = self.pk.shape[0]
        if n <= 32768:
            return self.dequant_rows(0, n, dt)
        return torch.cat([self.dequant_rows(i, min(i + 32768, n), dt) for i in range(0, n, 32768)], dim=0)

    def linear_chunked(self, x, chunk: int = 32768):
        n = self.pk.shape[0]
        if n <= chunk:
            return F.linear(x, self.dequant_plain(x.dtype))
        outs = []
        for i in range(0, n, chunk):
            w = self.dequant_rows(i, min(i + chunk, n), x.dtype).detach()
            outs.append(F.linear(x, w))
        return torch.cat(outs, dim=-1)

    def rows(self, idx):
        ix = idx.to(self.pk.device)
        c = oc.unpack_mlx(self.pk[ix], self.bits).view(*ix.shape, -1, self.gs).float()
        return (c * self.s0[ix].float()[..., None] + self.b0[ix].float()[..., None]).flatten(-2).to(torch.bfloat16)

    def forward(self, x):
        return F.linear(x, self.dequant_plain(x.dtype))


class OqhRowLinear(nn.Module):
    """Exact PyTorch equivalent of oMLX OqhLinear (256-block signed Hadamard + FP16 rscale).

    Supports:
      - Packed inference / frozen backward (tiny VRAM!)
      - Scale-only tuning (rscale)
      - Full STE QAT mode: unfreezes latent rotated weight W_lat + rscale so actual integer codes flip!
    """

    def __init__(self, pk, rscale, signs, bits, block=oc.BLOCK):
        super().__init__()
        self.bits = bits
        self.block = block
        self.nb = float((1 << bits) - 1)
        self.center = self.nb / 2.0
        self.register_buffer("pk", pk.to(DEV), persistent=False)
        self.register_buffer("rs0", rscale.to(DEV).half(), persistent=False)
        self.register_buffer("signs", signs.to(DEV).half(), persistent=False)  # [K//B, B]
        self.drs = None
        self.w_lat = None  # nn.Parameter in STE mode [N, K] bf16/fp32

    def current_rscale(self):
        s = self.rs0.float()
        if self.drs is not None:
            s = s * (1.0 + self.drs.clamp(-0.35, 0.35))
        return s.clamp(min=1e-6)

    def enable_scale_train(self):
        if self.drs is None:
            self.drs = nn.Parameter(torch.zeros_like(self.rs0, dtype=torch.float32))

    @torch.no_grad()
    def enable_ste(self, w_bf16_plain: torch.Tensor | None = None, lean: float = 0.0):
        """Activate full-code STE QAT. Step 0 is 100% exact to current packed codes!
        lean=0.0 starts centered at quantized bin centers wq so small gradient noise never flips codes."""
        self.enable_scale_train()
        s = self.current_rscale()
        q = oc.unpack_mlx(self.pk, self.bits).float()
        wq = (q - self.center) * s[:, None]
        if w_bf16_plain is not None and lean > 0.0:
            w_rot_t = oc.rotate_weight(w_bf16_plain.to(DEV, torch.float32), self.signs.float(), self.block)
            w_init = w_rot_t.clamp(min=wq - lean * s[:, None], max=wq + lean * s[:, None])
        else:
            w_init = wq
        self.w_lat = nn.Parameter(w_init.float())

    @torch.no_grad()
    def commit_ste(self):
        """Snap updated STE weights back to exact packed uint32 codes + FP16 rscale, freeing latent memory!"""
        if self.w_lat is None:
            return 0, 0
        s = self.current_rscale().half().float().clamp(min=1e-6)
        q_old = oc.unpack_mlx(self.pk, self.bits)
        q_new = (self.w_lat.float() / s[:, None] + self.center).round().clamp(0.0, self.nb).to(torch.uint8)
        flips = int((q_new != q_old).sum().item())
        tot = q_old.numel()
        self.pk = oc.pack_mlx(q_new, self.bits)
        self.rs0 = s.half()
        self.w_lat = None
        self.drs = None
        return flips, tot

    def rotated_weight(self, dt=torch.bfloat16):
        s = _ste_f16(self.current_rscale())
        if self.w_lat is not None:
            return _SteRowQuant.apply(self.w_lat, s, self.nb, self.center, dt)
        c = oc.unpack_mlx(self.pk, self.bits).float()
        return ((c - self.center) * s[:, None]).to(dt)

    def dequant_plain(self, dt=torch.bfloat16):
        w_rot = self.rotated_weight(torch.float32)
        return oc.unrotate_weight(w_rot, self.signs.float(), self.block).to(dt)

    def forward(self, x):
        # Rotate activation (tiny O(T*K*256) cost) then multiply by rotated weight!
        x_rot = oc.fwht_last(x * self.signs.reshape(1, 1, -1).to(x.dtype), self.block)
        return F.linear(x_rot, self.rotated_weight(x.dtype))


class OqhGroupLinear(nn.Module):
    """Exact PyTorch equivalent of oMLX OqhAffineLinear (256-block Hadamard + gs=128 scales/biases)."""

    def __init__(self, pk, sc, bi, signs, bits, gs=128, block=oc.BLOCK):
        super().__init__()
        self.bits = bits
        self.gs = gs
        self.block = block
        self.nb = float((1 << bits) - 1)
        self.register_buffer("pk", pk.to(DEV), persistent=False)
        self.register_buffer("s0", sc.to(DEV).half(), persistent=False)
        self.register_buffer("b0", bi.to(DEV).half(), persistent=False)
        self.register_buffer("signs", signs.to(DEV).half(), persistent=False)
        self.ds = None
        self.db = None
        self.w_lat = None

    def enable_scale_train(self):
        if self.ds is None:
            self.ds = nn.Parameter(torch.zeros_like(self.s0, dtype=torch.float32))
            self.db = nn.Parameter(torch.zeros_like(self.s0, dtype=torch.float32))

    def sb(self):
        a, b = self.s0.float(), self.b0.float()
        if self.ds is not None:
            a = a * (1.0 + self.ds.clamp(-0.25, 0.25))
            b = b + a * self.db.clamp(-0.5, 0.5)
        return a.clamp(min=1e-7), b

    @torch.no_grad()
    def enable_ste(self, w_bf16_plain: torch.Tensor | None = None, lean: float = 0.0):
        self.enable_scale_train()
        a, b = self.sb()
        n, g = a.shape
        q = oc.unpack_mlx(self.pk, self.bits).view(n, g, self.gs).float()
        wq = (q * a[..., None] + b[..., None]).view(n, -1)
        if w_bf16_plain is not None and lean > 0.0:
            w_rot_t = oc.rotate_weight(w_bf16_plain.to(DEV, torch.float32), self.signs.float(), self.block)
            step = a.repeat_interleave(self.gs, dim=1)
            w_init = w_rot_t.clamp(min=wq - lean * step, max=wq + lean * step)
        else:
            w_init = wq
        self.w_lat = nn.Parameter(w_init.float())

    @torch.no_grad()
    def commit_ste(self):
        if self.w_lat is None:
            return 0, 0
        a, b = self.sb()
        a, b = a.half().float().clamp(min=1e-7), b.half().float()
        n, g = a.shape
        q_old = oc.unpack_mlx(self.pk, self.bits)
        u = (self.w_lat.view(n, g, self.gs) - b[..., None]) / a[..., None]
        q_new = u.round().clamp(0.0, self.nb).view(n, -1).to(torch.uint8)
        flips = int((q_new != q_old).sum().item())
        tot = q_old.numel()
        self.pk = oc.pack_mlx(q_new, self.bits)
        self.s0 = a.half()
        self.b0 = b.half()
        self.w_lat = None
        self.ds = None
        self.db = None
        return flips, tot

    def rotated_weight(self, dt=torch.bfloat16):
        a, b = self.sb()
        a, b = _ste_f16(a), _ste_f16(b)
        n, g = a.shape
        if self.w_lat is not None:
            return _SteGrpQuant.apply(self.w_lat, a, b, self.nb, self.gs, dt)
        c = oc.unpack_mlx(self.pk, self.bits).view(n, g, self.gs).float()
        return (c * a[..., None] + b[..., None]).view(n, -1).to(dt)

    def dequant_plain(self, dt=torch.bfloat16):
        return oc.unrotate_weight(self.rotated_weight(torch.float32), self.signs.float(), self.block).to(dt)

    def forward(self, x):
        x_rot = oc.fwht_last(x * self.signs.reshape(1, 1, -1).to(x.dtype), self.block)
        return F.linear(x_rot, self.rotated_weight(x.dtype))


class OqhStudent(nn.Module):
    """Loads any MLX affine or oQh v1 checkpoint directory."""

    def __init__(self, d):
        super().__init__()
        self.d = d
        self.c = Cfg(d)
        self.cfg = json.load(open(d + "/config.json"))
        st = Shards(d)
        qcfg = self.cfg.get("quantization", {})
        oqh_cfg = (self.cfg.get("omlx_oqh") or {}).get("tensors", {})
        self.hw = None

        def load_mod(p, dev=DEV):
            pk = torch.from_numpy(st.get_np(p + ".weight").view(np.int32).copy())
            if p + ".oqh_signs" in st.m:
                signs = st.get(p + ".oqh_signs")
                block = int(signs.shape[-1])
                in_dims = int(signs.numel())
                bits = int(pk.shape[-1]) * 32 // in_dims
                if p + ".oqh_scales" in st.m:
                    sc = st.get(p + ".oqh_scales")
                    bi = st.get(p + ".oqh_biases")
                    gs = in_dims // int(sc.shape[-1])
                    return OqhGroupLinear(pk, sc, bi, signs, bits, gs=gs, block=block)
                rs = st.get(p + ".rscale")
                return OqhRowLinear(pk, rs, signs, bits, block=block)
            z = qcfg.get(p, qcfg)
            sc = st.get(p + ".scales")
            bi = st.get(p + ".biases")
            gs = z.get("group_size", 128)
            return AffineLinear(pk, sc, bi, z["bits"], gs=gs, dev=dev)

        self.emb = load_mod("language_model.model.embed_tokens", dev="cpu")
        self.hd = load_mod("language_model.lm_head")
        self.nw = st.get("language_model.model.norm.weight").to(DEV)
        self.ls = nn.ModuleList()
        self.N = []
        for i in range(self.c.L):
            md = nn.ModuleDict()
            for a, n in MODS.items():
                md[a] = load_mod(MX % (i, n))
            self.ls.append(md)
            self.N.append({a: st.get(MX % (i, n) + ".weight").to(DEV) for a, n in NORMS.items()})

    @torch.no_grad()
    def embed_all(self, ids, bs=8):
        return torch.cat([rms(self.emb.rows(ids[j : j + bs]).to(DEV), self.c.eps).cpu() for j in range(0, len(ids), bs)])

    @torch.no_grad()
    def step_layer_cpu(self, i, X_cpu, bs=4):
        m = self.ls[i]
        for j in range(0, len(X_cpu), bs):
            x = X_cpu[j : j + bs].to(DEV)
            X_cpu[j : j + bs] = layer_fwd(self.c, i, self.N[i], lambda name, h: m[name](h), x).cpu()
        return X_cpu

    def hidden_from(self, x, start_layer=0, ck=False, frz_below=0):
        for i in range(start_layer, self.c.L):
            m = self.ls[i]
            fn = lambda y, i=i, m=m: layer_fwd(self.c, i, self.N[i], lambda name, h: m[name](h), y)
            if i < frz_below:
                with torch.no_grad():
                    x = fn(x)
            else:
                x = torch.utils.checkpoint.checkpoint(fn, x, use_reentrant=False) if ck else fn(x)
        return cnorm(x, self.nw, self.c.eps, 0.0)

    def hidden(self, ids, ck=False, frz_below=0):
        x = rms(self.emb.rows(ids).to(DEV), self.c.eps)
        return self.hidden_from(x, start_layer=0, ck=ck, frz_below=frz_below)

    def logits(self, h):
        if self.hw is not None:
            return logits_of(self.c, F.linear(h, self.hw))
        return logits_of(self.c, self.hd.linear_chunked(h, chunk=32768))

    def cache_hw(self, on: bool):
        # Always keep lm_head chunked on <=24 GiB GPUs to save 2.5 GiB + 15 GiB FP32 spike!
        self.hw = None

    def move_layer(self, i: int, dev):
        self.ls[i].to(dev)
        self.N[i] = {a: t.to(dev) for a, t in self.N[i].items()}

    def save_checkpoint(self, dst: str):
        """Export current state (including updated oQh codes/scales/norms) as a stock oMLX checkpoint."""
        import shutil
        from safetensors.numpy import save_file

        os.makedirs(dst, exist_ok=True)
        sh, wm, size, n, tot = {}, {}, 0, 0, 0
        qcfg = {"group_size": 128, "bits": 3, "mode": "affine"}
        oqh_tensors = {}

        def flush():
            nonlocal sh, size, n
            if sh:
                n += 1
                save_file(sh, f"{dst}/s{n}.safetensors", {"format": "mlx"})
                wm.update({k: n for k in sh})
                sh, size = {}, 0

        def put(k, arr):
            nonlocal size, tot
            sh[k] = arr
            size += arr.nbytes
            tot += arr.nbytes

        def put_mod(p, mod):
            put(p + ".weight", mod.pk.cpu().numpy().view(np.uint32))
            if isinstance(mod, OqhRowLinear):
                put(p + ".rscale", mod.rs0.cpu().half().numpy())
                put(p + ".oqh_signs", mod.signs.cpu().half().numpy())
                oqh_tensors[p] = {"bits": int(mod.bits), "block": int(mod.block)}
            elif isinstance(mod, OqhGroupLinear):
                put(p + ".oqh_scales", mod.s0.cpu().half().numpy())
                put(p + ".oqh_biases", mod.b0.cpu().half().numpy())
                put(p + ".oqh_signs", mod.signs.cpu().half().numpy())
                oqh_tensors[p] = {"bits": int(mod.bits), "block": int(mod.block), "group_size": int(mod.gs)}
            else:
                put(p + ".scales", mod.s0.cpu().half().numpy())
                put(p + ".biases", mod.b0.cpu().half().numpy())
                qcfg[p] = {"bits": int(mod.bits), "group_size": int(mod.gs), "mode": "affine"}

        put_mod("language_model.model.embed_tokens", self.emb)
        for i in range(self.c.L):
            for a, name in MODS.items():
                put_mod(MX % (i, name), self.ls[i][a])
            for a, name in NORMS.items():
                w = self.N[i][a].detach().cpu().half().numpy()
                put(MX % (i, name) + ".weight", w)
            if size > 4.4 * 2**30:
                flush()
        put_mod("language_model.lm_head", self.hd)
        put("language_model.model.norm.weight", self.nw.detach().cpu().half().numpy())
        flush()

        nm = {j: f"model-{j:05d}-of-{n:05d}.safetensors" for j in range(1, n + 1)}
        for j, fn in nm.items():
            os.replace(f"{dst}/s{j}.safetensors", f"{dst}/{fn}")
        json.dump(
            {"metadata": {"total_size": tot}, "weight_map": {k: nm[j] for k, j in wm.items()}},
            open(dst + "/model.safetensors.index.json", "w"),
            indent=1,
        )
        cf = json.loads(json.dumps(self.cfg))
        cf["quantization"] = cf["quantization_config"] = qcfg
        if oqh_tensors:
            cf["omlx_oqh"] = {"version": 1, "tensors": oqh_tensors}
        cf["dtype"] = "float16"
        if "text_config" in cf:
            cf["text_config"]["dtype"] = "float16"
        json.dump(cf, open(dst + "/config.json", "w"), indent=1)
        for fn in ("generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json"):
            src_f = os.path.join(self.d, fn)
            if os.path.exists(src_f):
                shutil.copy2(src_f, dst)
        log(f"saved {dst}: {tot / 2**30:.3f} GiB ({len(oqh_tensors)} oQh tensors)")


def kl_top(lg, ti, tp, tail, ent):
    z = lg.logsumexp(-1, keepdim=True)
    lq = lg.gather(-1, ti.long()) - z
    lt = torch.log1p(-lq.exp().sum(-1).clamp(max=1 - 1e-7))
    return (-(tp.float() * lq).sum(-1) - tail.float() * lt - ent.float()).clamp(min=0)


@torch.no_grad()
def evaluate(S, ids, R, bs=2, X_in=None, start_layer=0):
    kl, t1, nl, ctl = [], [], [], []
    for j in range(0, len(ids), bs):
        b = ids[j : j + bs].to(DEV)
        if X_in is not None:
            h = S.hidden_from(X_in[j : j + bs].to(DEV), start_layer=start_layer)[:, :-1]
        else:
            h = S.hidden(b)[:, :-1]
        for r in range(len(b)):
            lg = S.logits(h[r : r + 1])
            q = {n: R[n][j + r : j + r + 1].to(DEV) for n in ("ti", "tp", "tail", "ent")}
            k = kl_top(lg, **q)
            y = b[r : r + 1, 1:]
            kl.append(k.cpu())
            t1.append((lg.argmax(-1) == q["ti"][..., 0]).cpu())
            nl.append(-(lg.gather(-1, y[..., None])[..., 0] - lg.logsumexp(-1)).cpu())
            ctl.append(((y >= 200000) | (q["ti"][..., 0] >= 200000)).cpu())
    kl, t1, nl, ctl = map(torch.cat, (kl, t1, nl, ctl))
    T2 = nl.shape[1] // 2
    o = dict(
        kl=round(kl.mean().item(), 5),
        top1=round(100.0 * t1.float().mean().item(), 3),
        ppl=round(math.exp(nl.mean().item()), 4),
        ppl2=round(math.exp(nl[:, T2:].mean().item()), 4),
        kl_p99=round(kl.flatten().float().kthvalue(max(1, int(0.99 * kl.numel())))[0].item(), 4),
    )
    if ctl.any():
        o["ctl_kl"] = round(kl[ctl].mean().item(), 5)
        o["ctl_top1"] = round(100.0 * t1[ctl].float().mean().item(), 3)
    return o
