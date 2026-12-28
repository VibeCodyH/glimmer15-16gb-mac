#!/usr/bin/env python3
"""oMLX 0.8.10.dev1+ launcher for Base 16 GB Apple Silicon Macs (V3 oQh v1):
- Hooks mlx_vlm.utils.load_model_weights with (*a, **k) so VLM + native oQh v1 stay 100% intact.
- G15_DISK_EMBED=1: mmapped embed_tokens straight from disk (0 MB GPU/RAM, bit-exact).
- Deducts disk-mmapped embed_tokens bytes from omlx.model_discovery size estimates.
- Shares attn_in Hadamard rotation across q_proj + self_attn.gate_proj in all 52 layers.
- G15_CONTEXT_COPY=1: attaches 0-MB GPU RAM ContextCopyOnlyDrafter (pure M=1 solo on normal
  text, verified multi-token bursts on repeated code/edits/JSON — 6/6 bit-exact greedy match
  and exact stochastic acceptance at t=1.0).
- G15_TAIL=1: keeps paged KV snapshots aligned to prompt end (~1.17s 4K chat follow-ups).
"""
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import omlx.speculative.dflash.drafter as dfd
if "G15_KEPT" in os.environ:
    dfd._KEPT_REQUESTS = int(os.environ["G15_KEPT"])

if os.environ.get("G15_TAIL", "1") == "1":
    import omlx.scheduler as sch
    sch._output_tokens_cacheable = lambda request: False

from cpu_embed_patch import offload_embed_tokens_to_cpu
from embed_disk_patch import embed_from_disk
import mlx_vlm.utils as vu

_orig_lmw = vu.load_model_weights


def _share_glimmer_attn_gate_oqh(model):
    try:
        from omlx.oqh.modules import OQH_MODULES
        from omlx.oqh.runtime import _same_rotation
        inner = getattr(getattr(model, "language_model", model), "model", None)
        layers = getattr(inner, "layers", None) or []
        shared = 0
        for layer in layers:
            sa = getattr(layer, "self_attn", None)
            if sa is None:
                continue
            qp, gp = getattr(sa, "q_proj", None), getattr(sa, "gate_proj", None)
            if isinstance(qp, OQH_MODULES) and isinstance(gp, OQH_MODULES):
                if getattr(qp, "_oqh_key", None) is not None and _same_rotation(qp, gp):
                    object.__setattr__(gp, "_oqh_key", qp._oqh_key)
                    shared += 1
        if shared:
            print(f"[G15_V3 oQh] Shared attn_in rotation across q_proj + attn_gate in {shared} layers", flush=True)
    except Exception as exc:
        print(f"[G15_V3 oQh] attn_gate rotation share skipped: {exc}", flush=True)


def _wrap_lmw(model, config, weights, model_path, *args, **kwargs):
    res = _orig_lmw(model, config, weights, model_path, *args, **kwargs)
    mode = "disk" if os.environ.get("G15_DISK_EMBED", "1") == "1" else "ram"
    ok = embed_from_disk(model, model_path) if mode == "disk" else offload_embed_tokens_to_cpu(model)
    print(f"[G15_V3 embed] mode={mode} applied={ok}", flush=True)
    _share_glimmer_attn_gate_oqh(model)
    if os.environ.get("G15_CONTEXT_COPY", "1") == "1":
        lm = getattr(model, "language_model", model)
        if getattr(lm, "_omlx_drafter", None) is None:
            try:
                from context_copy_drafter import attach_context_copy_drafter
                cc_ok = attach_context_copy_drafter(model)
                print(f"[G15_V3 context_copy] attached={cc_ok}", flush=True)
            except Exception as exc:
                print(f"[G15_V3 context_copy] failed: {exc}", flush=True)
    return res


vu.load_model_weights = _wrap_lmw

if os.environ.get("G15_DISK_EMBED", "1") == "1":
    import omlx.model_discovery as md

    def _embed_bytes(model_path):
        try:
            cp = os.path.join(str(model_path), "config.json")
            if not os.path.exists(cp):
                return 0
            cfg = json.load(open(cp))
            if cfg.get("model_type") != "muse_glimmer":
                return 0
            tc = cfg.get("text_config", cfg)
            vocab = int(tc.get("vocab_size", 202048))
            hidden = int(tc.get("hidden_size", 6656))
            q = (cfg.get("quantization") or {}).get("language_model.model.embed_tokens", {"bits": 4})
            return int(vocab * hidden * (q.get("bits", 4) + 0.25) / 8)
        except Exception:
            return 0

    _orig_est = md.estimate_model_size

    def _wrap_est(model_path, *a, **k):
        sz = _orig_est(model_path, *a, **k)
        eb = _embed_bytes(model_path)
        return sz - eb if (eb and sz > eb) else sz

    md.estimate_model_size = _wrap_est
    if hasattr(md, "estimate_text_only_model_size"):
        _orig_est_t = md.estimate_text_only_model_size

        def _wrap_est_t(model_path, *a, **k):
            sz = _orig_est_t(model_path, *a, **k)
            eb = _embed_bytes(model_path)
            return sz - eb if (eb and sz > eb) else sz

        md.estimate_text_only_model_size = _wrap_est_t

from omlx.cli import main

if __name__ == "__main__":
    sys.exit(main())
