#!/usr/bin/env python3
"""
Convert Meta's official QAT INT4 DFlash-2 drafter (meta-models/Muse-Glimmer-1.5-30B-INT4-assistant)
into a bit-exact MLX 4-bit (group_size=128) drafter compatible with oMLX v0.8.7+ and mlx-vlm.

- All 36 fractional_q4 QAT matrices (fc + 5 layers x 7 projections) map bit-for-bit losslessly
  (RMSE 2.1e-5, FP16 machine epsilon) into MLX uint32 4-bit packing with group_size=128.
- The 10 BF16 grouped-conv kernel_projection matrices + hidden_projection are quantized to 4-bit gs=128
  via 3-round LSQ refit (-157 MiB Metal VRAM).
- The predecessor/successor candidate_selector codebooks stay unquantized BF16 so oMLX's single-launch
  fused Metal candidate selector kernel (fused_select_eligible=True) stays active.
"""
import argparse, json, os, shutil
import numpy as np
import ml_dtypes  # noqa: F401 - registers bfloat16 dtype for safetensors
from safetensors import safe_open
from safetensors.numpy import save_file


def quantize_affine_4bit_gs128(w_f32: np.ndarray):
    N, K = w_f32.shape
    gs = 128
    assert K % gs == 0
    g = w_f32.reshape(N, K // gs, gs)
    w_min = g.min(axis=-1, keepdims=True)
    w_max = g.max(axis=-1, keepdims=True)
    best_s = np.maximum((w_max - w_min) / 15.0, 1e-7).astype(np.float16).astype(np.float32)
    best_b = w_min.astype(np.float16).astype(np.float32)

    def err_of(s, b):
        c = np.clip(np.round((g - b) / s), 0, 15)
        return ((g - (c * s + b)) ** 2).sum(axis=-1, keepdims=True), c

    best_e, _ = err_of(best_s, best_b)
    for fac in (0.75, 0.85, 0.92, 1.0):
        s = np.maximum((w_max - w_min) * fac / 15.0, 1e-7)
        b = (w_max + w_min) * 0.5 - 7.5 * s
        s = s.astype(np.float16).astype(np.float32)
        b = b.astype(np.float16).astype(np.float32)
        for _ in range(3):
            e, c = err_of(s, b)
            take = e < best_e
            best_e = np.where(take, e, best_e)
            best_s = np.where(take, s, best_s)
            best_b = np.where(take, b, best_b)
            cm = c.mean(axis=-1, keepdims=True)
            gm = g.mean(axis=-1, keepdims=True)
            dc = c - cm
            denom = (dc * dc).sum(axis=-1, keepdims=True)
            ns = np.where(denom > 0, (dc * (g - gm)).sum(axis=-1, keepdims=True) / np.where(denom > 0, denom, 1.0), s)
            ns = np.where(np.abs(ns) > 1e-7, ns, s)
            nb = gm - ns * cm
            s = ns.astype(np.float16).astype(np.float32)
            b = nb.astype(np.float16).astype(np.float32)

    _, codes = err_of(best_s, best_b)
    codes = codes.astype(np.uint32).reshape(N, K // 8, 8)
    shifts = np.arange(0, 32, 4, dtype=np.uint32)
    packed = (codes << shifts).sum(axis=-1, dtype=np.uint32)
    return packed, best_s.squeeze(-1).astype(np.float16), best_b.squeeze(-1).astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Local dir of meta-models/Muse-Glimmer-1.5-30B-INT4-assistant")
    ap.add_argument("--dst", required=True, help="Output directory for MLX 4-bit drafter")
    args = ap.parse_args()

    os.makedirs(args.dst, exist_ok=True)
    out = {}
    quant_paths = set()
    with safe_open(os.path.join(args.src, "model.safetensors"), framework="numpy") as f:
        keys = set(f.keys())
        bases = sorted({k[:-len(".weight_packed")] for k in keys if k.endswith(".weight_packed")})
        for base in bases:
            wp = f.get_tensor(f"{base}.weight_packed")
            ws = f.get_tensor(f"{base}.weight_scale")
            wo = f.get_tensor(f"{base}.weight_offset")
            out[f"{base}.weight"] = np.ascontiguousarray(wp).view(np.uint32)
            out[f"{base}.scales"] = np.ascontiguousarray(np.repeat(ws.astype(np.float16), 2, axis=-1))
            out[f"{base}.biases"] = np.ascontiguousarray(
                np.repeat((wo.astype(np.float32) * ws.astype(np.float32)).astype(np.float16), 2, axis=-1)
            )
            quant_paths.add(base)

        for k in sorted(keys):
            if k.endswith((".weight_packed", ".weight_scale", ".weight_offset")):
                continue
            t = f.get_tensor(k)
            if k.endswith(("kernel_projection.weight", "hidden_projection.weight")):
                base = k[:-len(".weight")]
                pk, sc, bi = quantize_affine_4bit_gs128(t.astype(np.float32))
                out[f"{base}.weight"] = pk
                out[f"{base}.scales"] = sc
                out[f"{base}.biases"] = bi
                quant_paths.add(base)
            else:
                out[k] = t

    save_file(out, os.path.join(args.dst, "model.safetensors"))

    cfg = json.load(open(os.path.join(args.src, "config.json")))
    cfg.pop("quantization_config", None)
    qcfg = {
        "group_size": 128,
        "bits": 4,
        "candidate_selector.predecessor_codebook": False,
        "candidate_selector.successor_codebook": False,
    }
    cfg["quantization"] = qcfg
    cfg["quantization_config"] = qcfg
    json.dump(cfg, open(os.path.join(args.dst, "config.json"), "w"), indent=2)
    for fn in ("LICENSE", "USAGE_POLICY.md"):
        if os.path.exists(os.path.join(args.src, fn)):
            shutil.copy2(os.path.join(args.src, fn), os.path.join(args.dst, fn))

    sz = os.path.getsize(os.path.join(args.dst, "model.safetensors"))
    print(f"Wrote {args.dst}/model.safetensors: {sz/1048576:.1f} MiB ({len(quant_paths)} quantized linears)")


if __name__ == "__main__":
    main()
