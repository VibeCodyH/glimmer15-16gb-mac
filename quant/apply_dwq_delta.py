#!/usr/bin/env python3
"""
Apply a compact DWQ scale+bias+norm delta (.safetensors) onto an existing MLX checkpoint
to produce a new MLX checkpoint directory with identical packed uint32 codes and updated FP16 scales/biases/norms.
"""
import argparse, json, os, shutil, time
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Original MLX model dir (e.g. Muse-Glimmer-1.5-30B-oQe-9.2G-MLX)")
    ap.add_argument("--delta", required=True, help="Path to dwq_delta.safetensors")
    ap.add_argument("--dst", required=True, help="Output MLX model dir")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.dst, exist_ok=True)

    # Load delta tensors as numpy fp16
    delta = {}
    with safe_open(args.delta, framework="numpy") as f:
        for k in f.keys():
            arr = f.get_tensor(k)
            delta[k] = arr.astype(np.float16) if arr.dtype != np.float16 else arr
    print(f"Loaded {len(delta)} delta tensors from {args.delta}", flush=True)

    # Copy all non-safetensors metadata files
    for fn in os.listdir(args.src):
        sp = os.path.join(args.src, fn)
        dp = os.path.join(args.dst, fn)
        if os.path.isfile(sp) and not fn.endswith(".safetensors"):
            shutil.copy2(sp, dp)

    idx = json.load(open(os.path.join(args.src, "model.safetensors.index.json")))
    wmap = idx["weight_map"]
    shards = sorted(set(wmap.values()))

    replaced = 0
    max_delta_scale = 0.0
    for sh in shards:
        tensors = {}
        with safe_open(os.path.join(args.src, sh), framework="numpy") as f:
            for k in f.keys():
                orig = f.get_tensor(k)
                if k in delta:
                    d = delta[k]
                    assert d.shape == orig.shape, f"Shape mismatch for {k}: {d.shape} vs {orig.shape}"
                    diff = float(np.max(np.abs(d.astype(np.float32) - orig.astype(np.float32))))
                    if diff > max_delta_scale:
                        max_delta_scale = diff
                    tensors[k] = d
                    replaced += 1
                else:
                    tensors[k] = orig
        out_sh = os.path.join(args.dst, sh)
        save_file(tensors, out_sh)
        print(f"  Wrote {sh} ({os.path.getsize(out_sh)/1048576:.1f} MiB)", flush=True)

    print(f"DONE in {time.time()-t0:.1f}s! Replaced {replaced}/{len(delta)} tensors, max_abs_change={max_delta_scale:.5f}")


if __name__ == "__main__":
    main()
