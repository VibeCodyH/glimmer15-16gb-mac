#!/usr/bin/env python3
"""16 GB Apple M2 Pro tuned launcher for oMLX v0.8.7:
1. Keeps stock MLX quantized_matmul for B=8 verify (avoids +37% slower M3-Ultra verify_qmm on 16-core G14).
2. Sets DFlash _KEPT_REQUESTS = 0 so finished requests do not hoard ~300 MB of dead drafter context on 16 GB UMA.
"""
import sys
import omlx.patches.qwen35_verify_qmm as qv
import omlx.speculative.dflash.drafter as dfd
qv.apply_verify_qmm_patch = lambda: False
qv.set_verify_qmm_armed = lambda flag, **kw: None
dfd._KEPT_REQUESTS = 0
from omlx.cli import main
if __name__ == "__main__":
    sys.exit(main())
