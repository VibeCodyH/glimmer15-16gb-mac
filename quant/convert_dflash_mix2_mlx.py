#!/usr/bin/env python3
"""
Build the winning 1.11 GiB (1,134 MiB) Meta QAT MLX DFlash-2 drafter (dflash-Meta-QAT-MLX-Mix2)
for 16 GB Apple Silicon Macs:

- Keeps fc + all 20 self_attn projections (q/k/v/o across 5 layers) BIT-EXACT Meta QAT 4-bit (gs=128).
- Quantizes the 10 BF16 grouped-conv kernel_projection + hidden_projection to oQe 4-bit (gs=128).
- Quantizes the 15 drafter MLP matrices to oQe 2-bit (gs=64) (-416 MiB vs full 4-bit, -650 MiB vs Meta GGUF).
- Keeps predecessor_codebook & successor_codebook in BF16 so oMLX's single-launch fused Metal
  candidate selector kernel (fused_select_eligible=True) stays active.
"""
import argparse, ctypes, json, os, shutil
import numpy as np
import ml_dtypes  # noqa: F401
from safetensors import safe_open
from safetensors.numpy import save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Local dir of meta-models/Muse-Glimmer-1.5-30B-INT4-assistant")
    ap.add_argument("--dst", required=True, help="Output directory for dflash-Meta-QAT-MLX-Mix2")
    default_lib = os.path.join(os.path.dirname(os.path.abspath(__file__)), "liboqe_wls.so")
    ap.add_argument("--lib", default=os.environ.get("OQE_LIB", default_lib), help="Compiled liboqe_wls.so")
    ap.add_argument("--mlp-bits", type=int, default=2, choices=[2, 3])
    ap.add_argument("--mlp-gs", type=int, default=64, choices=[64, 128])
    args = ap.parse_args()

    lib = ctypes.CDLL(args.lib)
    lib.oqe_quantize_affine.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.oqe_quantize_affine.restype = ctypes.c_double

    os.makedirs(args.dst, exist_ok=True)
    out = {}
    qcfg = {
        "group_size": 128,
        "bits": 4,
        "mode": "affine",
        "candidate_selector.predecessor_codebook": False,
        "candidate_selector.successor_codebook": False,
    }
    with safe_open(os.path.join(args.src, "model.safetensors"), framework="numpy") as f:
        keys = set(f.keys())
        bases = sorted({k[:-len(".weight_packed")] for k in keys if k.endswith(".weight_packed")})
        for base in bases:
            wp = f.get_tensor(f"{base}.weight_packed")
            ws = f.get_tensor(f"{base}.weight_scale")
            wo = f.get_tensor(f"{base}.weight_offset")
            if ".mlp." in base:
                N, K_half = wp.shape
                K = K_half * 2
                q_meta = np.stack([(wp & 0x0F).astype(np.float32), (wp >> 4).astype(np.float32)], axis=-1).reshape(N, K)
                w_f32 = np.ascontiguousarray(
                    ((q_meta.reshape(N, K // 256, 256) + wo.astype(np.float32)[..., None]) * ws.astype(np.float32)[..., None]).reshape(N, K)
                )
                pk = np.empty((N, K * args.mlp_bits // 32), dtype=np.uint32)
                sc = np.empty((N, K // args.mlp_gs), dtype=np.uint16)
                bi = np.empty((N, K // args.mlp_gs), dtype=np.uint16)
                lib.oqe_quantize_affine(w_f32.ctypes.data, 0, N, K, args.mlp_bits, args.mlp_gs, 8, 5, pk.ctypes.data, sc.ctypes.data, bi.ctypes.data)
                out[f"{base}.weight"] = pk
                out[f"{base}.scales"] = sc.view(np.float16)
                out[f"{base}.biases"] = bi.view(np.float16)
                qcfg[base] = {"bits": args.mlp_bits, "group_size": args.mlp_gs, "mode": "affine"}
            else:
                out[f"{base}.weight"] = np.ascontiguousarray(wp).view(np.uint32)
                out[f"{base}.scales"] = np.ascontiguousarray(np.repeat(ws.astype(np.float16), 2, axis=-1))
                out[f"{base}.biases"] = np.ascontiguousarray(
                    np.repeat((wo.astype(np.float32) * ws.astype(np.float32)).astype(np.float16), 2, axis=-1)
                )
        for k in sorted(keys):
            if k.endswith((".weight_packed", ".weight_scale", ".weight_offset")):
                continue
            t = f.get_tensor(k)
            if k.endswith(("kernel_projection.weight", "hidden_projection.weight")):
                base = k[:-len(".weight")]
                w_f32 = np.ascontiguousarray(t.astype(np.float32))
                N, K = w_f32.shape
                pk = np.empty((N, K * 4 // 32), dtype=np.uint32)
                sc = np.empty((N, K // 128), dtype=np.uint16)
                bi = np.empty((N, K // 128), dtype=np.uint16)
                lib.oqe_quantize_affine(w_f32.ctypes.data, 0, N, K, 4, 128, 8, 5, pk.ctypes.data, sc.ctypes.data, bi.ctypes.data)
                out[f"{base}.weight"] = pk
                out[f"{base}.scales"] = sc.view(np.float16)
                out[f"{base}.biases"] = bi.view(np.float16)
            else:
                out[k] = t

    dst_sf = os.path.join(args.dst, "model.safetensors")
    save_file(out, dst_sf)
    cfg = json.load(open(os.path.join(args.src, "config.json")))
    cfg.pop("quantization_config", None)
    cfg["quantization"] = qcfg
    cfg["quantization_config"] = qcfg
    json.dump(cfg, open(os.path.join(args.dst, "config.json"), "w"), indent=2)
    for fn in ("LICENSE", "USAGE_POLICY.md"):
        if os.path.exists(os.path.join(args.src, fn)):
            shutil.copy2(os.path.join(args.src, fn), os.path.join(args.dst, fn))
    print(f"Wrote {dst_sf}: {os.path.getsize(dst_sf)/1048576:.1f} MiB")


if __name__ == "__main__":
    main()
