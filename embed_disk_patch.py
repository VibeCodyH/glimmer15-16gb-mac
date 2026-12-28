"""Read token embeddings straight from the model file, one row per token, instead of keeping the table in memory.
Same numbers as cpu_embed_patch.py (which copies the whole table into RAM); macOS can drop these pages for free."""
import json, mmap, os, struct
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from cpu_embed_patch import CpuQuantizedEmbedding

class DiskQuantizedEmbedding(CpuQuantizedEmbedding):
    def __init__(self, q, path, key):
        nn.Module.__init__(self)
        self.bits, self.group_size, self.mode = int(q.bits), int(q.group_size), "affine"
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
        z = {}
        for k, t in (("weight", "U32"), ("scales", "F16"), ("biases", "F16")):
            v = h[f"{key}.{k}"]
            if v["dtype"] != t: raise ValueError(f"{key}.{k} is {v['dtype']}, expected {t}")
            z[k] = np.memmap(path, {"U32": np.uint32, "F16": np.float16}[t], "r", 8 + n + v["data_offsets"][0], tuple(v["shape"]))
            z[k]._mmap.madvise(mmap.MADV_RANDOM)
        self._weight_np, self._scales_np, self._biases_np = z["weight"], np.array(z["scales"]), np.array(z["biases"])
        self._out_dtype = q.scales.dtype; self._V = z["weight"].shape[0]; self._H = z["scales"].shape[1] * self.group_size
        self.num_embeddings, self.dims = self._V, self._H

def embed_from_disk(model, d):
    inner = getattr(getattr(model, "language_model", model), "model", None); q = getattr(inner, "embed_tokens", None)
    if not isinstance(q, nn.QuantizedEmbedding): return False
    d = str(d); ix = os.path.join(d, "model.safetensors.index.json"); key = "language_model.model.embed_tokens"
    f = json.load(open(ix))["weight_map"][key + ".weight"] if os.path.exists(ix) else "model.safetensors"
    inner.embed_tokens = DiskQuantizedEmbedding(q, os.path.join(d, f), key); del q; mx.clear_cache(); return True
