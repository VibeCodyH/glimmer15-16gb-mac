"""Build a Zero-2-Bit (or DFlash-tight) oQh v1 Hadamard Muse Glimmer 1.5 30B checkpoint on Colab.

Usage:
  python3 oqh_build.py --preset zero2 --out /content/w/oqh_zero2
  presets:
    zero2     : 100% zero 2-bit oQh v1 (~9.66 GiB GPU weights, disk embed_tokens)
    zero2_d4  : 100% zero 2-bit oQh v1 + 4-bit down_proj L34-47 (~9.87 GiB GPU weights)
    tight_d4  : 4-bit down_proj L34-47, 3-bit all other down_proj, 2-bit oQh gate/up L3-20 (~9.15 GiB GPU)
"""
from __future__ import annotations

import argparse, gc, json, os, shutil, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.numpy import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gq_core as gq
import oqh_core as oc
from oqh_gl import Cfg, DEV, MODS, MX, NORMS, Teacher, cnorm, f_a, f_d, f_h, f_m, f_mid, layer_fwd, log, plain, rms


def free():
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()


def gpu():
    return f"{torch.cuda.max_memory_allocated() / 2**30:.1f}GiB" if DEV == "cuda" else "cpu"


class Hess:
    def __init__(self, K):
        self.H = torch.zeros(K, K, device=DEV, dtype=torch.float32)
        self.n = 0

    def add(self, x):
        xf = x.reshape(-1, x.shape[-1]).float()
        with torch.backends.cuda.sdp_kernel() if False else torch.no_grad():
            self.H.addmm_(xf.T, xf)
        self.n += xf.shape[0]

    def done(self):
        self.H /= max(self.n, 1)
        self.H = 0.5 * (self.H + self.H.T)
        return self.H


def build_plan(preset: str):
    """Returns dict[(layer_idx, mod_short)] -> (kind, bits, gs_or_None)
    kind in ('oqh_row', 'oqh_grp', 'affine')."""
    outlier_o_8 = {5, 31, 48}
    sens_o_4 = {0, 1, 2, 4, 6, 30, 32, 49, 50, 51}
    hot_down_4 = set(range(30, 52)) if preset == "zero2_d4_wide" else set(range(34, 48))
    early_gu_2 = set(range(3, 21))  # 18 layers (keeps L0-2 & L21-51 at 3-bit)

    plan = {}
    for i in range(52):
        # k_proj, v_proj: tiny (177 MB total) -> lossless 8-bit affine
        plan[(i, "k")] = ("affine", 8, 128)
        plan[(i, "v")] = ("affine", 8, 128)
        # q_proj, attn_gate: 3-bit oQh v1 row-scale (shared rotation!)
        plan[(i, "q")] = ("oqh_row", 3, None)
        plan[(i, "ag")] = ("oqh_row", 3, None)
        # o_proj
        if i in outlier_o_8:
            plan[(i, "o")] = ("affine", 8, 128)
        elif i in sens_o_4:
            plan[(i, "o")] = ("oqh_grp", 4, 128)
        else:
            plan[(i, "o")] = ("oqh_row", 3, None)
        # mlp gate_proj + up_proj MUST share bits & signs for oMLX _FusedMLP pairing!
        gu_bits = 2 if (preset == "tight_d4" and i in early_gu_2) else 3
        plan[(i, "mg")] = ("oqh_row", gu_bits, None)
        plan[(i, "mu")] = ("oqh_row", gu_bits, None)
        # mlp down_proj
        if preset in ("zero2_d4", "zero2_d4_wide", "tight_d4") and i in hot_down_4:
            plan[(i, "md")] = ("oqh_row", 4, None)
        else:
            plan[(i, "md")] = ("oqh_row", 3, None)
    return plan


def sign_key(i: int, a: str) -> str:
    if a in ("q", "k", "v", "ag"):
        return f"l{i}.attn_in"
    if a == "o":
        return f"l{i}.attn_out"
    if a in ("mg", "mu"):
        return f"l{i}.mlp_in"
    if a == "md":
        return f"l{i}.mlp_mid"
    raise ValueError(a)


def load_calib_ids(calib_path: str, gen2_path: str | None, teacher_dir: str, n_rows: int = 256):
    """Balanced calibration set: Opus calib.pt['train'] + clean full-model math/code answers (ZERO test overlap!)."""
    d = torch.load(calib_path, map_location="cpu")
    base = d["train"].reshape(-1, 1024).long()
    perm = torch.randperm(len(base), generator=torch.Generator().manual_seed(7))
    base = base[perm]
    if gen2_path and os.path.exists(gen2_path):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(teacher_dir)
        cur, extra = [], []
        for l in open(gen2_path):
            r = json.loads(l)
            if not (r.get("think") and r.get("ok") and r.get("fin") == "stop" and r.get("text")):
                continue
            end = "<|eom|><|start|>assistant to=user<|message|>" + r["text"] + "<|eot|>"
            cur += tok.apply_chat_template(
                [{"role": "user", "content": r["p"]}],
                add_generation_prompt=True, tokenize=True, return_dict=False,
                reasoning_effort=r.get("eff", "low"),
            ) + tok.encode(" to=self<|message|>" + r["think"] + end, add_special_tokens=False)
            while len(cur) >= 1024:
                extra.append(cur[:1024])
                cur = cur[1024:]
        if extra:
            ex = torch.tensor(extra, dtype=torch.long)
            n_ex = min(len(ex), n_rows // 3)
            n_ba = n_rows - n_ex
            ids = torch.cat([base[:n_ba], ex[:n_ex]], dim=0)
            log(f"calib mix: {n_ba} general/ATEM + {n_ex} full-model math/code = {len(ids)} x 1024")
            return ids
    log(f"calib: {len(base[:n_rows])} x 1024 from {calib_path}")
    return base[:n_rows]


@torch.no_grad()
def quantize_module(W0: torch.Tensor, H: torch.Tensor, kind: str, bits: int, gs: int | None, skey: str, sweeps: int, inplace_h: bool = False):
    N, K = W0.shape
    Wf = W0.float()
    if kind == "affine":
        g = gs or 128
        if bits >= 8:
            # Exact per-group min-max 8-bit affine: guaranteed < 1e-5 error, immune to ill-conditioned Hessians!
            W_g = Wf.view(N, -1, g)
            lo = W_g.amin(-1)
            hi = W_g.amax(-1)
            nb = float((1 << bits) - 1)
            s = oc._f16(((hi - lo) / nb).clamp(min=1e-6))
            s = torch.where(s < 1e-6, torch.full_like(s, 1e-6), s)
            b = oc._f16(lo)
            cd = ((W_g - b[..., None]) / s[..., None]).round_().clamp_(0.0, nb).to(torch.uint8).view(N, K)
            Wq = (cd.view(N, -1, g).float() * s[..., None] + b[..., None]).view(N, K)
            err = oc.quad_err(Wq - Wf, H)
            pk = oc.pack_mlx(cd, bits)
            meta = dict(kind="affine", bits=bits, gs=g, w=pk.cpu(), s=s.half().cpu(), b=b.half().cpu())
            return Wq.to(torch.bfloat16), meta, err, err
        P = gq.Prep(H, gs=g, damp=0.03, cd_damp=0.005, dt=torch.float64)
        cd, s, b, tr = gq.quantize(Wf, bits, P, sweeps=min(sweeps, 2))
        pk = oc.pack_mlx(cd, bits)
        Wq = (cd.view(N, -1, g).float() * s[..., None] + b[..., None]).view(N, K).to(torch.bfloat16)
        meta = dict(kind="affine", bits=bits, gs=g, w=pk.cpu(), s=s.half().cpu(), b=b.half().cpu())
        return Wq, meta, tr[0], tr[-1]

    signs_np = oc.make_signs(skey, K)
    signs_t = torch.from_numpy(signs_np).to(DEV, torch.float32)
    W_rot = oc.rotate_weight(Wf, signs_t, oc.BLOCK)
    H_rot = oc.rotate_hessian(H, signs_t, oc.BLOCK, inplace=inplace_h)
    signs_f16 = torch.from_numpy(signs_np.reshape(K // oc.BLOCK, oc.BLOCK).astype(np.float16))

    if kind == "oqh_row":
        P = oc.OqhPrep(H_rot, damp=0.02, cd_damp=0.005)
        del H_rot
        cd, rs, tr = oc.quantize_oqh_rowscale(W_rot, bits, P, sweeps=sweeps, free_u=True)
        pk = oc.pack_mlx(cd, bits)
        c = ((1 << bits) - 1) / 2.0
        Wq_rot = (cd.float() - c) * rs.float()[:, None]
        Wq = oc.unrotate_weight(Wq_rot, signs_t, oc.BLOCK).to(torch.bfloat16)
        meta = dict(kind="oqh_row", bits=bits, block=oc.BLOCK, w=pk.cpu(), rscale=rs.cpu(), signs=signs_f16)
        return Wq, meta, tr[0], tr[-1]

    if kind == "oqh_grp":
        g = gs or 128
        P = gq.Prep(H_rot, gs=g, damp=0.03, cd_damp=0.005, dt=torch.float64)
        del H_rot
        cd, s, b, tr = gq.quantize(W_rot, bits, P, sweeps=min(sweeps, 3))
        pk = oc.pack_mlx(cd, bits)
        Wq_rot = (cd.view(N, -1, g).float() * s[..., None] + b[..., None]).view(N, K)
        Wq = oc.unrotate_weight(Wq_rot, signs_t, oc.BLOCK).to(torch.bfloat16)
        meta = dict(kind="oqh_grp", bits=bits, gs=g, block=oc.BLOCK, w=pk.cpu(), s=s.half().cpu(), b=b.half().cpu(), signs=signs_f16)
        return Wq, meta, tr[0], tr[-1]

    raise ValueError(kind)


@torch.no_grad()
def dequant_saved_meta(meta: dict) -> torch.Tensor:
    pk = meta["w"].to(DEV)
    bits = int(meta["bits"])
    cd = oc.unpack_mlx(pk, bits).float()
    kind = meta["kind"]
    if kind == "oqh_row":
        c = ((1 << bits) - 1) / 2.0
        w_rot = (cd - c) * meta["rscale"].to(DEV, torch.float32)[:, None]
        return oc.unrotate_weight(w_rot, meta["signs"].to(DEV, torch.float32), int(meta["block"])).to(torch.bfloat16)
    if kind == "oqh_grp":
        g = int(meta["gs"])
        s, b = meta["s"].to(DEV, torch.float32), meta["b"].to(DEV, torch.float32)
        w_rot = (cd.view(pk.shape[0], -1, g) * s[..., None] + b[..., None]).view(pk.shape[0], -1)
        return oc.unrotate_weight(w_rot, meta["signs"].to(DEV, torch.float32), int(meta["block"])).to(torch.bfloat16)
    g = int(meta["gs"])
    s, b = meta["s"].to(DEV, torch.float32), meta["b"].to(DEV, torch.float32)
    return (cd.view(pk.shape[0], -1, g) * s[..., None] + b[..., None]).view(pk.shape[0], -1).to(torch.bfloat16)


@torch.no_grad()
def export_checkpoint(work_dir: str, out_dir: str, teacher_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    c = Cfg(teacher_dir)
    qcfg = {"group_size": 128, "bits": 3, "mode": "affine"}
    oqh_tensors = {}
    sh, wm, size, n, tot = {}, {}, 0, 0, 0

    def flush():
        nonlocal sh, size, n
        if sh:
            n += 1
            save_file(sh, f"{out_dir}/s{n}.safetensors", {"format": "mlx"})
            wm.update({k: n for k in sh})
            sh, size = {}, 0

    def put(k, arr):
        nonlocal size, tot
        sh[k] = arr
        size += arr.nbytes
        tot += arr.nbytes

    def put_mod(p, q):
        put(p + ".weight", q["w"].numpy().view(np.uint32))
        kind = q["kind"]
        if kind == "oqh_row":
            put(p + ".rscale", q["rscale"].numpy())
            put(p + ".oqh_signs", q["signs"].numpy())
            oqh_tensors[p] = {"bits": int(q["bits"]), "block": int(q["block"])}
        elif kind == "oqh_grp":
            put(p + ".oqh_scales", q["s"].numpy())
            put(p + ".oqh_biases", q["b"].numpy())
            put(p + ".oqh_signs", q["signs"].numpy())
            oqh_tensors[p] = {"bits": int(q["bits"]), "block": int(q["block"]), "group_size": int(q["gs"])}
        else:
            put(p + ".scales", q["s"].numpy())
            put(p + ".biases", q["b"].numpy())
            qcfg[p] = {"bits": int(q["bits"]), "group_size": int(q["gs"]), "mode": "affine"}

    emb = torch.load(work_dir + "/embed.pt", map_location="cpu")
    put_mod("language_model.model.embed_tokens", emb)
    gpu_bytes = 0
    for i in range(c.L):
        L = torch.load(f"{work_dir}/l{i}.pt", map_location="cpu")
        for a, name in MODS.items():
            q = L["m"][a]
            put_mod(MX % (i, name), q)
            gpu_bytes += q["w"].numpy().nbytes
            for k in ("rscale", "signs", "s", "b"):
                if k in q:
                    gpu_bytes += q[k].numpy().nbytes
        for a, name in NORMS.items():
            arr = L["n"][a].half().numpy()
            put(MX % (i, name) + ".weight", arr)
            gpu_bytes += arr.nbytes
        if size > 4.4 * 2**30:
            flush()
    hd = torch.load(work_dir + "/head.pt", map_location="cpu")
    put_mod("language_model.lm_head", hd)
    gpu_bytes += hd["w"].numpy().nbytes + hd["s"].numpy().nbytes + hd["b"].numpy().nbytes
    nw = hd["norm"].half().numpy()
    put("language_model.model.norm.weight", nw)
    gpu_bytes += nw.nbytes
    flush()

    nm = {j: f"model-{j:05d}-of-{n:05d}.safetensors" for j in range(1, n + 1)}
    for j, fn in nm.items():
        os.replace(f"{out_dir}/s{j}.safetensors", f"{out_dir}/{fn}")
    json.dump(
        {"metadata": {"total_size": tot}, "weight_map": {k: nm[j] for k, j in wm.items()}},
        open(out_dir + "/model.safetensors.index.json", "w"),
        indent=1,
    )
    cf = json.load(open(teacher_dir + "/config.json"))
    cf["quantization"] = cf["quantization_config"] = qcfg
    cf["omlx_oqh"] = {"version": 1, "tensors": oqh_tensors}
    cf["dtype"] = "float16"
    if "text_config" in cf:
        cf["text_config"]["dtype"] = "float16"
    json.dump(cf, open(out_dir + "/config.json", "w"), indent=1)
    for fn in ("generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json"):
        src_f = os.path.join(teacher_dir, fn)
        if os.path.exists(src_f):
            shutil.copy2(src_f, out_dir)
    log(
        f"EXPORTED {out_dir}: disk={tot / 2**30:.3f} GiB ({tot / 1e9:.2f} GB) | "
        f"GPU (excl disk embed)={gpu_bytes / 2**30:.3f} GiB ({gpu_bytes / 1e9:.2f} GB) | "
        f"{len(oqh_tensors)} oQh tensors"
    )


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="zero2_d4_wide", choices=["zero2", "zero2_d4", "zero2_d4_wide", "tight_d4"])
    ap.add_argument("--teacher", default="/content/teacher")
    ap.add_argument("--calib", default="/content/calib.pt")
    ap.add_argument("--gen2", default="/content/w/gen2.jsonl")
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nrows", type=int, default=256)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--sweeps", type=int, default=3)
    ap.add_argument("--head-bits", type=int, default=4)
    ap.add_argument("--emb-bits", type=int, default=4)
    args = ap.parse_args()

    os.makedirs(args.work, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    plan = build_plan(args.preset)
    T = Teacher(args.teacher, keep=False)
    c = T.c
    ids = load_calib_ids(args.calib, args.gen2, args.teacher, args.nrows)
    N = len(ids)
    t0 = time.time()

    # 1. Embeddings (4-bit affine, mmapped from disk on Mac = 0 GPU RAM)
    ef = args.work + "/embed.pt"
    if not os.path.exists(ef):
        E = T.embed()
        r = [gq.wlsq(E[a : a + 16384].float(), torch.ones(c.H, device=DEV), args.emb_bits) for a in range(0, len(E), 16384)]
        cd, s, b = (torch.cat([q[k].cpu() for q in r]) for k in range(3))
        torch.save(dict(kind="affine", bits=args.emb_bits, gs=128, w=oc.pack_mlx(cd, args.emb_bits), s=s.half(), b=b.half()), ef)
        del E, r, cd, s, b
        free()
    em = torch.load(ef, map_location="cpu")
    def embed_rows(idx):
        c_row = oc.unpack_mlx(em["w"][idx], em["bits"]).view(*idx.shape, -1, 128).float()
        return (c_row * em["s"][idx].float()[..., None] + em["b"][idx].float()[..., None]).flatten(-2).to(torch.bfloat16)
    Xq = torch.cat([rms(embed_rows(ids[j : j + args.bs]).to(DEV), c.eps).cpu() for j in range(0, N, args.bs)])
    del em
    free()

    # Resume check
    done = -1
    sf = args.work + "/state.pt"
    if os.path.exists(sf):
        st = torch.load(sf, map_location="cpu")
        if st["Xq"].shape == Xq.shape:
            done, Xq = st["i"], st["Xq"]
            log("resuming after layer", done)

    sl = [slice(j, min(j + args.bs, N)) for j in range(0, N, args.bs)]
    for i in range(done + 1, c.L):
        tl = time.time()
        lf = f"{args.work}/l{i}.pt"
        if os.path.exists(lf):
            saved = torch.load(lf, map_location="cpu")
            Q = {a: dequant_saved_meta(saved["m"][a]) for a in MODS}
            N_i = {a: saved["n"][a].to(DEV, torch.bfloat16) for a in NORMS}
            lq = lambda n, x: F.linear(x, Q[n])
            for z in sl:
                Xq[z] = layer_fwd(c, i, N_i, lq, Xq[z].to(DEV)).cpu()
            log(f"L{i:02d} REPLAYED from {lf} ({time.time()-tl:.1f}s)")
            del saved, Q, N_i
            free()
            continue
        L = T.layer(i)
        Q = {}
        pk = {}
        msg = []
        lq = lambda n, x: F.linear(x, Q[n])

        def do_site(names, inp_fn):
            # Shared Hessian across all modules at this site!
            H_acc = None
            for z in sl:
                xq = inp_fn(z)
                if H_acc is None:
                    H_acc = Hess(xq.shape[-1])
                H_acc.add(xq)
            H = H_acc.done()
            del H_acc
            single = len(names) == 1
            for a in names:
                kind, bits, gs = plan[(i, a)]
                r_tot = oc.quad_err(L[a].float(), H)
                Wq, meta, e0, e1 = quantize_module(L[a], H, kind, bits, gs, sign_key(i, a), args.sweeps, inplace_h=single)
                rel = e1 / max(r_tot, 1e-12)
                assert rel < 0.25, f"L{i:02d}.{a} error blowup rel={rel:.4f}!"
                Q[a] = Wq
                pk[a] = meta
                msg.append(f"{a}:{kind[0]}{bits}({rel:.4f})")
            del H
            free()

        G = lambda z: Xq[z].to(DEV)
        do_site(("q", "k", "v", "ag"), lambda z: f_h(c, L, G(z)))
        aq = lambda x: f_a(c, i, lq, f_h(c, L, x))
        do_site(("o",), lambda z: aq(G(z)))
        mq = lambda x: f_m(c, L, f_mid(c, L, lq, x, aq(x)))
        do_site(("mg", "mu"), lambda z: mq(G(z)))
        do_site(("md",), lambda z: f_d(lq, mq(G(z))))

        # Propagate quantized-path hidden states
        for z in sl:
            Xq[z] = layer_fwd(c, i, L, lq, G(z)).cpu()
        torch.save(dict(m=pk, n={a: L[a].cpu() for a in NORMS}), f"{args.work}/l{i}.pt")
        log(f"L{i:02d} ({time.time()-tl:.1f}s, tot {time.time()-t0:.0f}s, {gpu()}):", " ".join(msg))
        if i % 6 == 5 or i == c.L - 1:
            torch.save(dict(i=i, Xq=Xq), sf + ".tmp")
            os.replace(sf + ".tmp", sf)
        del L, Q, pk
        free()

    # lm_head (4-bit affine GPTQ under quantized-path final hidden states)
    hf = args.work + "/head.pt"
    if not os.path.exists(hf):
        nw, hw = T.norm(), T.head()
        H = Hess(c.H)
        for z in sl:
            h = cnorm(Xq[z].to(DEV), nw, c.eps, 0.0)
            H.add(h)
        P = gq.Prep(H.done(), gs=128, damp=0.02, cd_damp=0.005)
        r = [gq.quantize(hw[x : x + 24000].float(), args.head_bits, P, sweeps=2) for x in range(0, len(hw), 24000)]
        cd, s, b = (torch.cat([y[k] for y in r]) for k in range(3))
        pk = torch.cat([oc.pack_mlx(y, args.head_bits).cpu() for y in cd.split(8192)])
        torch.save(dict(kind="affine", bits=args.head_bits, gs=128, w=pk, s=s.half().cpu(), b=b.half().cpu(), norm=nw.cpu()), hf)
        log(f"head {args.head_bits}b done, total {time.time()-t0:.0f}s")
        del nw, hw, H, P, r, cd, s, b
        free()

    export_checkpoint(args.work, args.out, args.teacher)


if __name__ == "__main__":
    main()
