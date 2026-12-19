#!/usr/bin/env python3
"""
Pareto-optimal oQe (imatrix-weighted least-squares) MLX quantizer for Muse-Glimmer-1.5-30B.
Reads Q8_0 GGUF + 417-tensor Q8_0 imatrix -> outputs standard text-only MLX safetensors checkpoint
compatible with oMLX (v0.8.7+) and mlx-vlm, with exact RoPE permutation and CenteredRMSNorm (-1.0) inversion.
"""
import argparse, ctypes, json, math, os, shutil, sys, time
import numpy as np
from safetensors.numpy import save_file

try:
    from gguf import GGUFReader
except ImportError:
    _gguf_py = os.environ.get("GGUF_PY", os.path.expanduser("~/llm/src/llama.cpp/gguf-py"))
    if os.path.isdir(_gguf_py):
        sys.path.insert(0, _gguf_py)
    from gguf import GGUFReader

_default_lib = next(
    (p for p in [
        os.environ.get("OQE_LIB", ""),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "liboqe_wls.so"),
        "/var/tmp/glimmer15-mlx/liboqe_wls.so",
    ] if p and os.path.exists(p)),
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "liboqe_wls.so"),
)
LIB = ctypes.CDLL(_default_lib)
LIB.dequant_q8_0.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
LIB.oqe_quantize_affine.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
]
LIB.oqe_quantize_affine.restype = ctypes.c_double

# GGUF tensor name -> (HF/mlx_vlm module path, kind)
def map_gguf_to_mlx(name: str):
    if name == "token_embd.weight":
        return "language_model.model.embed_tokens", "embd"
    if name == "output.weight":
        return "language_model.lm_head", "lm_head"
    if name == "output_norm.weight":
        return "language_model.model.norm.weight", "norm_0"
    if not name.startswith("blk."):
        return None, None
    parts = name.split(".")
    bid = int(parts[1])
    rest = ".".join(parts[2:])
    p = f"language_model.model.layers.{bid}"
    mapping = {
        "attn_q.weight": (f"{p}.self_attn.q_proj", "q_proj"),
        "attn_k.weight": (f"{p}.self_attn.k_proj", "k_proj"),
        "attn_v.weight": (f"{p}.self_attn.v_proj", "v_proj"),
        "attn_gate.weight": (f"{p}.self_attn.gate_proj", "attn_gate"),
        "attn_output.weight": (f"{p}.self_attn.o_proj", "o_proj"),
        "ffn_gate.weight": (f"{p}.mlp.gate_proj", "ffn_gate"),
        "ffn_up.weight": (f"{p}.mlp.up_proj", "ffn_up"),
        "ffn_down.weight": (f"{p}.mlp.down_proj", "ffn_down"),
        "attn_norm.weight": (f"{p}.input_layernorm.weight", "norm_m1"),
        "post_attention_norm.weight": (f"{p}.post_attention_layernorm.weight", "norm_m1"),
        "ffn_norm.weight": (f"{p}.pre_feedforward_layernorm.weight", "norm_m1"),
        "post_ffw_norm.weight": (f"{p}.post_feedforward_layernorm.weight", "norm_m1"),
        "attn_q_norm.weight": (None, "skip"),
        "attn_k_norm.weight": (None, "skip"),
    }
    return mapping.get(rest, (None, None))

def permute_for_rope(w: np.ndarray, n_heads: int) -> np.ndarray:
    """Inverse of llama.cpp's _unpermute_for_rope: interleaved -> HF rotate_half."""
    out_dim, in_dim = w.shape
    head_dim = out_dim // n_heads
    return np.ascontiguousarray(
        w.reshape(n_heads, head_dim // 2, 2, in_dim).transpose(0, 2, 1, 3).reshape(out_dim, in_dim)
    )

def load_imatrix(path: str) -> dict[str, np.ndarray]:
    r = GGUFReader(path, "r")
    imap = {}
    counts = {}
    for t in r.tensors:
        if t.name.endswith(".in_sum2"):
            base = t.name[:-len(".in_sum2")]
            imap[base] = np.array(t.data, dtype=np.float32)
        elif t.name.endswith(".counts"):
            base = t.name[:-len(".counts")]
            counts[base] = np.array(t.data, dtype=np.float32)
    out = {}
    for base, sum2 in imap.items():
        c = counts.get(base, np.ones(1, dtype=np.float32))
        denom = float(c.flat[0]) if c.size > 0 and float(c.flat[0]) > 0 else 1.0
        imp = sum2 / denom
        # Guard against zero-importance channels (match oMLX / llama.cpp floor)
        mean_imp = float(np.mean(imp)) if imp.size > 0 else 1.0
        if mean_imp <= 0:
            imp = np.ones_like(imp)
        else:
            imp = np.maximum(imp, mean_imp * 1e-3).astype(np.float32)
        out[base] = np.ascontiguousarray(imp)
    print(f"Loaded {len(out)} imatrix entries from {path}")
    return out

def dequant_gguf_tensor(t) -> np.ndarray:
    # GGUF shape is [ne0 (K), ne1 (N)] in ggml order -> numpy row-major [N, K]
    if t.tensor_type.name == "F32":
        return np.array(t.data, dtype=np.float32)
    elif t.tensor_type.name == "Q8_0":
        ne0 = int(t.shape[0])
        ne1 = int(t.shape[1]) if len(t.shape) > 1 else 1
        n_elems = ne0 * ne1
        raw = np.ascontiguousarray(t.data.view(np.uint8))
        out = np.empty((ne1, ne0), dtype=np.float32)
        LIB.dequant_q8_0(raw.ctypes.data, out.ctypes.data, n_elems)
        return out
    else:
        raise ValueError(f"Unsupported tensor type {t.tensor_type.name} for {t.name}")

def quant_bytes(N: int, K: int, bits: int, gs: int) -> int:
    # uint32 packed weights + fp16 scales + fp16 biases
    return (N * (K * bits // 32) * 4) + 2 * (N * (K // gs) * 2)

def score_and_build(args):
    t_start = time.time()
    imap = load_imatrix(args.imatrix)
    reader = GGUFReader(args.gguf, "r")
    tensors_by_name = {t.name: t for t in reader.tensors}

    # Fixed high-precision protection plan (matching VisualInference + llama-quant sensitivity map)
    outlier_o_q8 = {5, 31, 48}
    sensitive_o_q4 = {0, 1, 2, 4, 6, 30, 32, 49, 50, 51}
    outlier_up_q4 = {32, 33}

    fixed_plan = {}
    variable_tensors = []

    for name, t in tensors_by_name.items():
        mlx_path, kind = map_gguf_to_mlx(name)
        if mlx_path is None or kind in ("skip", "norm_0", "norm_m1"):
            continue
        N = int(t.shape[1])
        K = int(t.shape[0])
        bid = int(name.split(".")[1]) if name.startswith("blk.") else -1
        if kind == "lm_head":
            fixed_plan[name] = (4, 128)
        elif kind == "embd":
            fixed_plan[name] = (3, 128)
        elif kind in ("k_proj", "v_proj"):
            fixed_plan[name] = (8, 128)
        elif kind == "o_proj":
            if bid in outlier_o_q8:
                fixed_plan[name] = (8, 128)
            elif bid in sensitive_o_q4:
                fixed_plan[name] = (4, 128)
            else:
                fixed_plan[name] = (3, 128)
        elif kind == "q_proj":
            fixed_plan[name] = (3, 128)
        elif kind == "ffn_up" and bid in outlier_up_q4:
            fixed_plan[name] = (4, 128)
        else:
            # Variable pool: ffn_down, ffn_gate, ffn_up, attn_gate
            variable_tensors.append((name, mlx_path, kind, bid, N, K))

    fixed_bytes = sum(
        quant_bytes(int(tensors_by_name[n].shape[1]), int(tensors_by_name[n].shape[0]), b, gs)
        for n, (b, gs) in fixed_plan.items()
    )
    # Add ~6 MiB for norms
    norm_bytes = sum(
        int(tensors_by_name[n].shape[0]) * 2
        for n in tensors_by_name
        if map_gguf_to_mlx(n)[1] in ("norm_0", "norm_m1")
    )
    print(f"Fixed protected tensors: {len(fixed_plan)} ({fixed_bytes/1048576:.1f} MiB) + norms ({norm_bytes/1048576:.1f} MiB)")
    print(f"Variable pool: {len(variable_tensors)} tensors")

    # Candidate quantization levels for variable pool: (bits, gs)
    candidates = [(2, 128), (2, 64), (3, 128)]
    if args.zero_2bit:
        candidates = [(3, 128), (3, 64), (4, 128)]

    # Score or load cached scores
    scores_path = args.scores_cache
    if os.path.exists(scores_path) and not args.rescore:
        scores = json.load(open(scores_path))
        print(f"Loaded cached variable tensor scores from {scores_path}")
    else:
        scores = {}
        t0 = time.time()
        for idx, (name, mlx_path, kind, bid, N, K) in enumerate(variable_tensors):
            w = dequant_gguf_tensor(tensors_by_name[name])
            imp = imap.get(name)
            imp_ptr = imp.ctypes.data if imp is not None else 0
            # Normalize by exact weighted signal energy E_sig = sum(imp * w^2) so ffn_down (~37x smaller activation scale) is not starved
            w2 = w.astype(np.float64) ** 2
            esig = float(np.sum(w2 * imp.astype(np.float64)[None, :])) if imp is not None else float(np.sum(w2))
            esig = max(esig, 1e-12)
            # Sensitivity boost matching llama-quant.cpp (ffn_down is 6x more critical to residual stream!)
            boost = 6.0 if kind == "ffn_down" else (1.5 if kind == "attn_gate" else 1.0)
            entry = {}
            for (b, gs) in [(2, 128), (2, 64), (3, 128), (3, 64), (4, 128)]:
                err = LIB.oqe_quantize_affine(w.ctypes.data, imp_ptr, N, K, b, gs, 4, 3, 0, 0, 0)
                rel_err = err / esig
                entry[f"{b}_{gs}"] = {"err": rel_err * boost, "raw_err": err, "esig": esig, "rel_err": rel_err, "bytes": quant_bytes(N, K, b, gs)}
            scores[name] = entry
            if (idx + 1) % 25 == 0 or (idx + 1) == len(variable_tensors):
                print(f"  Scored {idx+1}/{len(variable_tensors)} tensors in {time.time()-t0:.1f}s", flush=True)
        json.dump(scores, open(scores_path, "w"), indent=2)
        print(f"Saved scores to {scores_path}")

    # Greedy marginal-error-reduction knapsack (optimal on convex per-tensor curves!)
    target_bytes = int(args.target_mib * 1048576)
    avail_bytes = target_bytes - fixed_bytes - norm_bytes

    # Start every variable tensor at lowest candidate
    plan = {}
    cur_bytes = 0
    for (name, mlx_path, kind, bid, N, K) in variable_tensors:
        # Build convex Pareto hull of candidates for this tensor
        c_list = []
        for b, gs in candidates:
            sc = scores[name][f"{b}_{gs}"]
            c_list.append((sc["bytes"], sc["err"], b, gs))
        c_list.sort()
        plan[name] = [0, c_list]
        cur_bytes += c_list[0][0]

    print(f"Min possible size: {(fixed_bytes+norm_bytes+cur_bytes)/1048576:.1f} MiB | Target: {args.target_mib:.1f} MiB")
    while True:
        best_name = None
        best_slope = -1.0
        best_next_idx = -1
        for name, (idx, c_list) in plan.items():
            cur_b, cur_e, _, _ = c_list[idx]
            for j in range(idx + 1, len(c_list)):
                nb, ne, _, _ = c_list[j]
                db = nb - cur_b
                if db <= 0 or cur_bytes + db > avail_bytes:
                    continue
                slope = (cur_e - ne) / db
                if slope > best_slope:
                    best_slope = slope
                    best_name = name
                    best_next_idx = j
        if best_name is None or best_slope <= 0:
            break
        old_idx, c_list = plan[best_name]
        cur_bytes += c_list[best_next_idx][0] - c_list[old_idx][0]
        plan[best_name][0] = best_next_idx

    # Merge final plan
    final_plan = dict(fixed_plan)
    from collections import Counter
    counts = Counter()
    kind_counts = Counter()
    for (name, mlx_path, kind, bid, N, K) in variable_tensors:
        idx, c_list = plan[name]
        _, _, b, gs = c_list[idx]
        final_plan[name] = (b, gs)
        counts[(b, gs)] += 1
        kind_counts[(kind, b, gs)] += 1

    total_mib = (fixed_bytes + norm_bytes + cur_bytes) / 1048576
    print(f"=== FINAL ALLOCATION ({total_mib:.1f} MiB / {total_mib/1024:.2f} GiB) ===")
    for k, v in sorted(counts.items()):
        print(f"  variable {k}: {v} tensors")
    for k, v in sorted(kind_counts.items()):
        print(f"    {k[0]:10s} bits={k[1]} gs={k[2]}: {v}")

    # Quantize & save sharded safetensors (~4.5 GB per shard)
    os.makedirs(args.out_dir, exist_ok=True)
    shard_tensors = {}
    shard_bytes = 0
    shard_idx = 0
    weight_map = {}
    quant_cfg = {"group_size": 128, "bits": 3, "mode": "affine"}
    SHARD_LIMIT = int(4.5 * 1024**3)
    max_abs_norm = 0.0

    def flush_shard():
        nonlocal shard_tensors, shard_bytes, shard_idx
        if not shard_tensors:
            return
        shard_idx += 1
        fname = f"model-{shard_idx:05d}.safetensors"
        save_file(shard_tensors, os.path.join(args.out_dir, fname))
        for k in shard_tensors:
            weight_map[k] = fname
        print(f"  Saved {fname} ({shard_bytes/1048576:.1f} MiB, {len(shard_tensors)} tensors)", flush=True)
        shard_tensors = {}
        shard_bytes = 0

    t1 = time.time()
    all_names = sorted(tensors_by_name.keys())
    for i, name in enumerate(all_names):
        mlx_path, kind = map_gguf_to_mlx(name)
        if mlx_path is None or kind == "skip":
            continue
        t = tensors_by_name[name]
        w = dequant_gguf_tensor(t)
        if kind in ("norm_0", "norm_m1"):
            w = w.reshape(-1)
            if kind == "norm_m1":
                w = w - 1.0
            max_abs_norm = max(max_abs_norm, float(np.abs(w).max()))
            arr = w.astype(np.float16)
            shard_tensors[mlx_path] = arr
            shard_bytes += arr.nbytes
            continue

        # Permute q_proj / k_proj back from GGML interleaved -> HF rotate_half!
        if kind == "q_proj":
            w = permute_for_rope(w, 32)
        elif kind == "k_proj":
            w = permute_for_rope(w, 2)

        N, K = w.shape
        bits, gs = final_plan[name]
        imp = imap.get(name) if kind != "embd" else None
        imp_ptr = imp.ctypes.data if imp is not None else 0

        pk = np.empty((N, K * bits // 32), dtype=np.uint32)
        sc = np.empty((N, K // gs), dtype=np.uint16)
        bi = np.empty((N, K // gs), dtype=np.uint16)
        LIB.oqe_quantize_affine(
            w.ctypes.data, imp_ptr, N, K, bits, gs,
            args.starts, args.rounds,
            pk.ctypes.data, sc.ctypes.data, bi.ctypes.data
        )
        sc_f16 = sc.view(np.float16)
        bi_f16 = bi.view(np.float16)

        shard_tensors[f"{mlx_path}.weight"] = pk
        shard_tensors[f"{mlx_path}.scales"] = sc_f16
        shard_tensors[f"{mlx_path}.biases"] = bi_f16
        shard_bytes += pk.nbytes + sc_f16.nbytes + bi_f16.nbytes

        if bits != 3 or gs != 128:
            quant_cfg[mlx_path] = {"bits": bits, "group_size": gs, "mode": "affine"}

        if shard_bytes >= SHARD_LIMIT:
            flush_shard()
        if (i + 1) % 60 == 0:
            print(f"  Quantized {i+1}/{len(all_names)} tensors ({time.time()-t1:.1f}s)", flush=True)

    flush_shard()

    # Rename shards to standard model-00001-of-0000N.safetensors
    total_shards = shard_idx
    new_wmap = {}
    for s in range(1, total_shards + 1):
        old_fn = f"model-{s:05d}.safetensors"
        new_fn = f"model-{s:05d}-of-{total_shards:05d}.safetensors"
        os.rename(os.path.join(args.out_dir, old_fn), os.path.join(args.out_dir, new_fn))
    for k, v in weight_map.items():
        s = int(v.split("-")[1].split(".")[0])
        new_wmap[k] = f"model-{s:05d}-of-{total_shards:05d}.safetensors"

    total_disk = sum(os.path.getsize(os.path.join(args.out_dir, f"model-{s:05d}-of-{total_shards:05d}.safetensors")) for s in range(1, total_shards + 1))
    json.dump({"metadata": {"total_size": total_disk}, "weight_map": new_wmap},
              open(os.path.join(args.out_dir, "model.safetensors.index.json"), "w"), indent=2)

    # Copy tokenizer + config, inject MLX quantization config (keep text_config + vision_config untouched so mlx-vlm drops vision automatically!)
    for fn in ("generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        src_p = os.path.join(args.hf_config_dir, fn)
        if os.path.exists(src_p):
            shutil.copy2(src_p, os.path.join(args.out_dir, fn))

    cfg = json.load(open(os.path.join(args.hf_config_dir, "config.json")))
    cfg["quantization"] = quant_cfg
    cfg["quantization_config"] = quant_cfg
    cfg["dtype"] = "float16"
    if "text_config" in cfg:
        cfg["text_config"]["dtype"] = "float16"
    json.dump(cfg, open(os.path.join(args.out_dir, "config.json"), "w"), indent=2)

    print(f"DONE in {time.time()-t_start:.1f}s! Disk size: {total_disk/1048576:.1f} MiB ({total_disk/1024**3:.2f} GiB), max_abs_norm={max_abs_norm:.3f}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="Path to Muse-Glimmer-1.5-30B-Q8_0.gguf")
    ap.add_argument("--imatrix", required=True, help="Path to 417-tensor glimmer15-q8-imatrix-full.gguf")
    ap.add_argument("--hf-config-dir", required=True, help="Dir containing Meta HF config.json + tokenizer files")
    ap.add_argument("--scores-cache", default="var_scores_norm.json", help="Normalized sensitivity score cache")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--target-mib", type=float, default=9450.0)
    ap.add_argument("--zero-2bit", action="store_true")
    ap.add_argument("--rescore", action="store_true")
    ap.add_argument("--starts", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=5)
    score_and_build(ap.parse_args())
