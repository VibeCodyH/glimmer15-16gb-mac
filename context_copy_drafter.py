"""Zero-RAM ContextCopy-only speculator for oMLX 0.8.10+ on 16 GB Macs.

Uses oMLX's built-in suffix-lookup prompt copier (`context_copy.py`) WITHOUT loading a
1.16 GB DFlash-2 model or allocating ~0.95 GB of drafter KV/capture buffers (0 MB GPU RAM!).
- On normal generation (math, chat, new code): drafts 0 tokens -> pure M=1 solo forward (14.8 tok/s).
- On repeated text (code edits, refactoring, JSON/tool schemas, file quoting): proposes 7..63
  copied tokens verified in one exact target forward (exact greedy AND exact t=1.0 Leviathan/Chen).
"""
from __future__ import annotations

import contextlib
import mlx.core as mx


class ContextCopyOnlyDrafter:
    """Minimal zero-RAM drafter adapter implementing oMLX 0.8.10's full drafter protocol."""

    def __init__(self, last_layer_idx: int = 51, depth: int = 7):
        self.target_layer_ids = [last_layer_idx]
        self.depth = depth
        self.block_size = depth + 1
        self.context_copy = True
        self.wide_after_one_window = True
        self.adaptive = False
        self.kind = "context_copy"
        self.scope_uids = None
        self.source_path = None
        self.window = 1

    @contextlib.contextmanager
    def decode_scope(self, uids):
        prev = self.scope_uids
        self.scope_uids = uids
        try:
            yield
        finally:
            self.scope_uids = prev

    def depth_controller_factory(self, *a, **k):
        return None

    def depth_sizer(self, *a, **k):
        return None

    def observe(self, *a, **k) -> None:
        return None

    def extend_context(self, *a, **k) -> None:
        return None

    def adopt_predraft(self, *a, **k) -> None:
        return None

    def adopt_predraft_batch(self, *a, **k) -> None:
        return None

    def predraft_batch(self, *a, **k) -> None:
        return None

    def discard_predraft(self, *a, **k) -> None:
        return None

    def accept_verified_tokens(self, *a, **k) -> None:
        return None

    def bind(self, *a, **k) -> None:
        return None

    def bind_uid(self, *a, **k) -> None:
        return None

    def prepare_request(self, *a, **k) -> None:
        return None

    def seed_request(self, *a, **k) -> None:
        return None

    def release(self, *a, **k) -> None:
        return None

    def release_request(self, *a, **k) -> None:
        return None

    def reset(self, *a, **k) -> None:
        return None

    def reset_rows(self, *a, **k) -> None:
        return None

    def clear(self, *a, **k) -> None:
        return None

    def update(self, *a, **k) -> None:
        return None

    def draft(self, jobs) -> None:
        """No prompt-copy match on this cycle -> emit 0 drafts so backbone runs pure M=1 solo."""
        empty = mx.zeros((0,), dtype=mx.uint32)
        for job in jobs:
            state = job[1]
            state.drafts = empty
            state.draft_lps = []
            state.draft_accept_lps = []
            state.copy_drafts = False
            if hasattr(state, "block_ids"):
                state.block_ids = []


def attach_context_copy_drafter(model) -> bool:
    """Attach zero-RAM ContextCopyOnlyDrafter to a loaded Muse Glimmer model."""
    lm = getattr(model, "language_model", model)
    layers = getattr(getattr(lm, "model", None), "layers", None)
    if not layers:
        return False
    from omlx.patches.mlx_lm_mtp import batch_generator as bg, drafter_target
    bg.apply()
    drafter_target.apply(lm)
    drafter = ContextCopyOnlyDrafter(last_layer_idx=len(layers) - 1, depth=7)
    lm._omlx_drafter = drafter
    lm._omlx_mtp_decode_enabled = True
    lm._omlx_mtp_multi_request = False
    lm._omlx_mtp_batch_rollback = True
    lm._omlx_mtp_chain = True
    lm._omlx_mtp_depth = drafter.depth
    lm._omlx_mtp_head_clone = False
    lm._omlx_mtp_wide_copy_rows = 64
    return True
