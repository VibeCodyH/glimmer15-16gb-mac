"""Exact 256-block signed Walsh-Hadamard (oQh v1) Hessian-aware quantizer.

Matches oMLX's OqhLinear and OqhAffineLinear bit-for-bit:
  - OqhLinear (bits < 4 or row-scale mode):
      W_rot = rscale[:, None] * (q - (2**bits - 1) / 2)
      y = fwht_256(x * oqh_signs) @ W_rot.T
  - OqhAffineLinear (group-scale mode, typically 4-bit):
      W_rot = oqh_scales * q + oqh_biases   (gs = 128)
      y = fwht_256(x * oqh_signs) @ W_rot.T
"""
from __future__ import annotations

import math
import zlib
import numpy as np
import torch

BLOCK = 256


def make_signs(key: str, n: int) -> np.ndarray:
    """Matches omlx.oqh.format.make_signs verbatim: deterministic +-1 int8 [n]."""
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    return rng.choice(np.array([-1, 1], dtype=np.int8), size=n)


def hadamard_matrix(b: int = BLOCK, device=None, dtype=torch.float32) -> torch.Tensor:
    """Normalized Sylvester Walsh-Hadamard matrix H_b (H_b = H_b^T, H_b^2 = I)."""
    h = torch.tensor([[1.0]], dtype=torch.float64)
    while h.shape[0] < b:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = h / math.sqrt(b)
    return h.to(device=device, dtype=dtype)


_H_CACHE: dict[tuple, torch.Tensor] = {}


def _get_H(b: int, device, dtype) -> torch.Tensor:
    k = (b, str(device), dtype)
    if k not in _H_CACHE:
        _H_CACHE[k] = hadamard_matrix(b, device=device, dtype=dtype)
    return _H_CACHE[k]


def fwht_last(x: torch.Tensor, block: int = BLOCK) -> torch.Tensor:
    """Normalized block Walsh-Hadamard transform along the last dimension."""
    H = _get_H(block, x.device, x.dtype)
    orig = x.shape
    return (x.reshape(-1, block) @ H).reshape(orig)


def rotate_weight(W: torch.Tensor, signs: torch.Tensor, block: int = BLOCK) -> torch.Tensor:
    """Rotate plain-basis weight W [N, K] into oQh basis: fwht(W * signs)."""
    s = signs.reshape(1, -1).to(device=W.device, dtype=W.dtype)
    return fwht_last(W * s, block)


def unrotate_weight(W_rot: torch.Tensor, signs: torch.Tensor, block: int = BLOCK) -> torch.Tensor:
    """Inverse of rotate_weight: fwht(W_rot) * signs."""
    s = signs.reshape(1, -1).to(device=W_rot.device, dtype=W_rot.dtype)
    return fwht_last(W_rot, block) * s


def rotate_hessian(H_mat: torch.Tensor, signs: torch.Tensor, block: int = BLOCK, inplace: bool = False) -> torch.Tensor:
    """Orthogonal similarity transform H_rot = H_b S H_mat S H_b."""
    K = H_mat.shape[0]
    s = signs.reshape(-1).to(device=H_mat.device, dtype=H_mat.dtype)
    Hb = _get_H(block, H_mat.device, H_mat.dtype)
    # Apply S on both sides
    if inplace:
        H_mat.mul_(s[:, None]).mul_(s[None, :])
        M = H_mat
    else:
        M = H_mat * s[:, None] * s[None, :]
    # Apply H_b on right (columns) then left (rows)
    nb = K // block
    M = (M.reshape(K, nb, block) @ Hb).reshape(K, K)
    M = (Hb @ M.reshape(nb, block, K)).reshape(K, K)
    M = 0.5 * (M + M.T)
    return M


def _f16(t: torch.Tensor) -> torch.Tensor:
    return t.half().float()


def init_rscale_wls(W: torch.Tensor, diag: torch.Tensor, bits: int, rounds: int = 8) -> torch.Tensor:
    """Weighted least-squares optimal single symmetric row scale rscale for W ~ s * (q - c)."""
    nb = (1 << bits) - 1
    c = nb / 2.0
    N, K = W.shape
    dev = W.device
    d = diag.float().clamp(min=1e-12)
    # RMS-based multi-start grid (for Gaussian N(0,1): optimal 2b=0.996, 3b=0.586, 4b=0.335)
    rms = ((W.square() * d).sum(1) / d.sum()).sqrt().clamp(min=1e-7)
    base_mult = {2: 0.996, 3: 0.586, 4: 0.335}.get(bits, 2.0 / nb)
    factors = torch.tensor([0.65, 0.80, 0.92, 1.00, 1.08, 1.20, 1.38], device=dev) * base_mult
    s = (rms[None, :] * factors[:, None]).clamp(min=1e-7)  # [S, N]

    best_e = torch.full((N,), float("inf"), device=dev)
    best_s = s[3].clone()
    idx = torch.arange(N, device=dev)
    for _ in range(rounds + 1):
        # Process in chunks of candidates to keep VRAM tiny for huge N
        for ci in range(s.shape[0]):
            sc = s[ci]  # [N]
            q = (W / sc[:, None] + c).round_().clamp_(0, nb)
            z = q - c
            err = ((z * sc[:, None] - W).square_() * d).sum(1)
            better = err < best_e
            best_e = torch.where(better, err, best_e)
            best_s = torch.where(better, sc, best_s)
            num = (W * z * d).sum(1)
            den = (z.square() * d).sum(1).clamp(min=1e-20)
            ns = (num / den).clamp(min=1e-7)
            s[ci] = ns
    return _f16(best_s).clamp(min=1e-6)


class OqhPrep:
    """Permuted rotated Hessian + upper Cholesky inverse factor U (global actorder, low-VRAM)."""

    def __init__(self, H_rot: torch.Tensor, damp: float = 0.02, cd_damp: float = 0.005):
        K = H_rot.shape[0]
        H = H_rot.float()
        d = H.diagonal().clone()
        dead = d <= 0
        if dead.any():
            fill = d[~dead].mean() if (~dead).any() else torch.tensor(1.0, device=H.device)
            H[dead, dead] = fill
            d = H.diagonal().clone()
        self.perm = torch.argsort(d, descending=True, stable=True)
        H = H[self.perm][:, self.perm].contiguous()
        mean = float(d.mean().clamp(min=1e-12).item())
        while True:
            A = H.flip(0, 1).double()
            A.diagonal().add_(float(damp * mean))
            L, info = torch.linalg.cholesky_ex(A)
            del A
            if int(info) == 0:
                break
            del L
            damp += 0.02
            assert damp < 1.0, "OqhPrep Cholesky failed"
        # In-place triangular inverse saves 3.2 GB at K=19968!
        eye = torch.eye(K, device=L.device, dtype=torch.float64)
        torch.linalg.solve_triangular(L, eye, upper=False, out=eye)
        del L
        self.U = eye.flip(0, 1).float().contiguous()
        del eye
        self.cd_add = float(cd_damp * mean)
        H.diagonal().add_(self.cd_add)
        self.Hr = H
        self.damp = damp


def quad_err(R: torch.Tensor, H: torch.Tensor, chunk: int = 4096) -> float:
    return sum(((R[i : i + chunk] @ H) * R[i : i + chunk]).sum().item() for i in range(0, R.shape[0], chunk))


def quad_err_prep(R: torch.Tensor, P: OqhPrep, chunk: int = 4096) -> float:
    e_hr = quad_err(R, P.Hr, chunk=chunk)
    return max(0.0, e_hr - P.cd_add * R.square().sum().item())


def refit_rscale(W: torch.Tensor, codes: torch.Tensor, rscale: torch.Tensor, P: OqhPrep, bits: int) -> torch.Tensor:
    """Exact closed-form full-Hessian optimal FP16 rscale per row."""
    c = ((1 << bits) - 1) / 2.0
    Z = codes.float() - c
    Hr = P.Hr
    N = W.shape[0]
    new_s = torch.empty_like(rscale)
    chunk = 4096
    for i in range(0, N, chunk):
        z = Z[i : i + chunk]
        w = W[i : i + chunk]
        zH = z @ Hr
        num = (zH * w).sum(1)
        den = (zH * z).sum(1).clamp(min=1e-20)
        cand = _f16((num / den).clamp(min=1e-6))
        old = rscale[i : i + chunk]
        # Accept only if FP16-rounded scale strictly improves full-Hessian objective
        e_old = old * old * den - 2.0 * old * num
        e_new = cand * cand * den - 2.0 * cand * num
        new_s[i : i + chunk] = torch.where(e_new < e_old, cand, old)
    return new_s


def sweep_oqh(W: torch.Tensor, codes: torch.Tensor, rscale: torch.Tensor, P: OqhPrep, bits: int, blk: int = 128) -> int:
    """One exact coordinate-descent pass over codes under full Hessian Hr."""
    nb = float((1 << bits) - 1)
    c = nb / 2.0
    Hr = P.Hr
    Q = (codes.float() - c) * rscale[:, None]
    G = (Q - W) @ Hr
    K = W.shape[1]
    moved = 0
    for a in range(0, K, blk):
        e = min(K, a + blk)
        Hb = Hr[a:e, a:e]
        hd = Hb.diagonal()
        Gb = G[:, a:e].clone()
        q = Q[:, a:e]
        D = torch.zeros_like(Gb)
        cc = codes[:, a:e]
        for j in range(e - a):
            cand = ((q[:, j] - Gb[:, j] / hd[j]) / rscale + c).round_().clamp_(0.0, nb)
            dl = (cand - c) * rscale - q[:, j]
            Gb.addr_(dl, Hb[j])
            D[:, j] = dl
            cc[:, j] = cand.to(torch.uint8)
        moved += int((D != 0).sum().item())
        G.addmm_(D, Hr[a:e])
    return moved


def quantize_oqh_rowscale(W_rot: torch.Tensor, bits: int, P: OqhPrep, sweeps: int = 4, blk: int = 128, free_u: bool = True):
    """Block-GPTQ + full-Hessian rscale refit + CD sweeps for OqhLinear (single rscale per row).

    Returns (codes_uint8 [N, K], rscale_f16 [N], error_trace) in original column order.
    """
    W = W_rot[:, P.perm].float()
    N, K = W.shape
    nb = float((1 << bits) - 1)
    c = nb / 2.0
    dev = W.device

    # Initial rscale weighted by inverse diagonal of U^2 (exact GPTQ diagonal importance)
    imp = 1.0 / P.U.diagonal().square().clamp(min=1e-12)
    rscale = init_rscale_wls(W, imp, bits)

    codes = torch.empty((N, K), dtype=torch.uint8, device=dev)
    Wk = W.clone()
    for a in range(0, K, blk):
        e = min(K, a + blk)
        sub = Wk[:, a:e].clone()
        Ub = P.U[a:e, a:e]
        du = Ub.diagonal()
        E = torch.empty_like(sub)
        for j in range(e - a):
            w = sub[:, j]
            q = (w / rscale + c).round_().clamp_(0.0, nb)
            dq = (q - c) * rscale
            er = (w - dq) / du[j]
            E[:, j] = er
            codes[:, a + j] = q.to(torch.uint8)
            if j + 1 < e - a:
                sub[:, j + 1 :].addr_(er, Ub[j, j + 1 :], alpha=-1.0)
        if e < K:
            Wk[:, e:].addmm_(E, P.U[a:e, e:], alpha=-1.0)
    del Wk
    if free_u:
        P.U = None

    trace = [quad_err_prep((codes.float() - c) * rscale[:, None] - W, P)]
    for _ in range(sweeps):
        rscale = refit_rscale(W, codes, rscale, P, bits)
        sweep_oqh(W, codes, rscale, P, bits, blk=blk)
        trace.append(quad_err_prep((codes.float() - c) * rscale[:, None] - W, P))
    if sweeps:
        rscale = refit_rscale(W, codes, rscale, P, bits)
        trace.append(quad_err_prep((codes.float() - c) * rscale[:, None] - W, P))

    co = torch.empty_like(codes)
    co[:, P.perm] = codes
    return co, rscale.half(), trace


def pack_mlx(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """uint8 codes [N, K] -> MLX little-endian packed int32 [N, K * bits // 32]."""
    N, K = codes.shape
    if bits == 8:
        return codes.contiguous().view(torch.int32)
    if bits in (2, 4):
        n = 8 // bits
        c = codes.view(N, -1, n)
        o = c[..., 0].clone()
        for i in range(1, n):
            o |= c[..., i] << (bits * i)
        return o.contiguous().view(torch.int32)
    if bits == 3:
        c = codes.view(N, -1, 8).int()
        w = sum(c[..., i] << (3 * i) for i in range(8))
        return (
            torch.stack([(w >> (8 * i)) & 255 for i in range(3)], -1)
            .to(torch.uint8)
            .flatten(1)
            .contiguous()
            .view(torch.int32)
        )
    raise ValueError(f"Unsupported bits: {bits}")


def unpack_mlx(packed: torch.Tensor, bits: int) -> torch.Tensor:
    """MLX little-endian packed int32 -> uint8 codes [N, K]."""
    if bits == 8:
        return packed.view(torch.uint8)
    if bits in (2, 4):
        b = packed.view(torch.uint8)
        sh = torch.arange(0, 8, bits, device=packed.device, dtype=torch.uint8)
        return ((b[..., None] >> sh) & ((1 << bits) - 1)).flatten(-2)
    if bits == 3:
        b = packed.view(torch.uint8).view(*packed.shape[:-1], -1, 3).int()
        w = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)
        sh = torch.arange(0, 24, 3, device=packed.device, dtype=torch.int32)
        return ((w[..., None] >> sh) & 7).to(torch.uint8).flatten(-2)
    raise ValueError(f"Unsupported bits: {bits}")
