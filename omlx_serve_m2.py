#!/usr/bin/env python3
"""16 GB Apple M2 Pro tuned launcher for oMLX v0.8.7+:
1. Keeps stock MLX quantized_matmul for B=8 verify (avoids +37% slower M3-Ultra verify_qmm on 16-core G14).
2. Sets DFlash _KEPT_REQUESTS = 0 so finished requests do not hoard ~300 MB of dead drafter context on 16 GB UMA.
3. Optional G15_CPU_EMBED=1 (enabled by default in serve.sh): offloads embed_tokens QuantizedEmbedding to CPU
   NumPy (-521 MiB Metal GPU, bit-exact 0.00e+00 diff), unlocking full 5K+ prefill on zero-2-bit oQe-10.8G-MLX
   and eliminating short-prompt prefill throttling on oQe-9.2G-MLX + DFlash-2.
"""
import os
import sys

import omlx.patches.qwen35_verify_qmm as qv
import omlx.speculative.dflash.drafter as dfd

qv.apply_verify_qmm_patch = lambda: False
qv.set_verify_qmm_armed = lambda flag, **kw: None
dfd._KEPT_REQUESTS = 0

if os.environ.get("G15_CPU_EMBED", "0") == "1":
    _here = os.path.dirname(os.path.abspath(__file__))
    if _here not in sys.path:
        sys.path.insert(0, _here)
    import mlx_vlm.utils as _vlm_utils
    from cpu_embed_patch import offload_embed_tokens_to_cpu

    _orig_load_model = _vlm_utils.load_model

    def _wrapped_load_model(*args, **kwargs):
        model = _orig_load_model(*args, **kwargs)
        try:
            if offload_embed_tokens_to_cpu(model):
                print(
                    "[G15_CPU_EMBED] Offloaded embed_tokens to CPU NumPy (-521 MiB Metal GPU, bit-exact)",
                    flush=True,
                )
        except Exception as exc:
            print(f"[G15_CPU_EMBED] Warning: {exc}", flush=True)
        return model

    _vlm_utils.load_model = _wrapped_load_model

from omlx.cli import main

if __name__ == "__main__":
    sys.exit(main())
