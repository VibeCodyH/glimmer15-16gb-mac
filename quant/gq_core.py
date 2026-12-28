"""Hessian-aware affine quantizer for MLX-format weights: w ~ s*code + b, one (s, b) pair per `gs` consecutive inputs.
GPTQ (group-aware order) -> alternate [joint per-row scale/bias refit under the full Hessian, coordinate-descent code sweep]."""
import torch

def lsq_affine(G, d, bits, rounds=6):
    nb = 2 ** bits - 1; N, gs = G.shape
    f = torch.tensor([.45, .55, .65, .75, .85, .95, 1.05], device=G.device)[:, None]
    lo, hi = G.amin(1), G.amax(1)
    s = ((hi - lo)[None] * f / nb).clamp(min=1e-8); b = ((hi + lo)[None] - s * nb) / 2
    best_e = torch.full((N,), float("inf"), device=G.device); bs, bb = s[0].clone(), b[0].clone()
    Sw = d.sum(); Sg = (G * d).sum(1)
    for _ in range(rounds + 1):
        c = ((G[None] - b[..., None]) / s[..., None]).round_().clamp_(0, nb)
        e = ((c * s[..., None] + b[..., None] - G[None]).square_() * d).sum(-1)
        m, i = e.min(0); up = m < best_e; idx = torch.arange(N, device=G.device)
        best_e = torch.where(up, m, best_e); bs = torch.where(up, s[i, idx], bs); bb = torch.where(up, b[i, idx], bb)
        cd = c * d; Sc = cd.sum(-1); Scc = (cd * c).sum(-1); Scg = (cd * G[None]).sum(-1)
        det = Sw * Scc - Sc * Sc; ok = det > 1e-12 * Sw * Sw
        ns = torch.where(ok, (Sw * Scg - Sc * Sg) / det.clamp(min=1e-30), s); ns = torch.where(ns.abs() < 1e-8, s, ns)
        s, b = ns, (Sg - ns * Sc) / Sw
    return bs, bb

f16 = lambda t: t.half().float()

def order(diag, gs):
    d = diag.view(-1, gs); inner = d.argsort(dim=1, descending=True, stable=True)
    go = d.amax(1).argsort(dim=0, descending=True, stable=True)
    return (inner + torch.arange(d.shape[0], device=d.device)[:, None] * gs)[go].reshape(-1), go

def quad(R, H, chunk=4096):
    return sum(((R[i:i + chunk] @ H) * R[i:i + chunk]).sum().item() for i in range(0, R.shape[0], chunk))

class Prep:
    """Permuted Hessian + inverse factor, shared by every tensor that reads the same input."""
    def __init__(self, H, gs=128, damp=0.03, cd_damp=0.005, dt=torch.float32):
        self.gs = gs; d = H.diagonal().clone(); dead = d <= 0
        if dead.any(): H = H.clone(); H[dead, dead] = d[~dead].mean(); d = H.diagonal().clone()
        self.perm, self.go = order(d, gs); H = H[self.perm][:, self.perm]; mean = d.mean(); K = H.shape[0]
        self.H = H; self.Hr = H.clone(); self.Hr.diagonal().add_(cd_damp * mean)
        # Upper factor U of the inverse (H^-1 = U'U): factor H back to front, then invert the triangle. Backward stable, so one step in single precision is enough next to the damping.
        while True:
            A = H.flip(0, 1).to(dt); A.diagonal().add_(float(damp * mean)); L, info = torch.linalg.cholesky_ex(A); del A
            if int(info) == 0: break
            damp += 0.02; assert damp < 1
        L = torch.linalg.solve_triangular(L, torch.eye(K, device=L.device, dtype=dt), upper=False); self.U = L.flip(0, 1).float(); self.damp = damp

def dq(codes, S, B, gs):
    return (codes.view(codes.shape[0], -1, gs).float() * S[..., None] + B[..., None]).view(codes.shape[0], -1)

def refit(W, codes, S, B, P):
    N, K = W.shape; gs = P.gs; ng = K // gs; Hr = P.Hr; WH = W @ Hr
    A11 = Hr.view(ng, gs, ng, gs).sum((1, 3)).double(); Hp = Hr.view(K, ng, gs).permute(1, 0, 2); n = max(8, int(1.6e8 // (K * ng)))
    for i in range(0, N, n):
        C = codes[i:i + n].view(-1, ng, gs).float(); m = C.shape[0]
        HC = torch.bmm(Hp, C.permute(1, 2, 0)).permute(2, 1, 0).reshape(m, ng, gs, ng)
        Acc = torch.einsum("nga,ngah->ngh", C, HC).double(); A1c = HC.sum(2).double(); wh = WH[i:i + n].view(m, ng, gs)
        A = torch.cat([torch.cat([Acc, A1c.transpose(1, 2)], 2), torch.cat([A1c, A11.expand(m, ng, ng)], 2)], 1)
        rhs = torch.cat([(C * wh).sum(-1), wh.sum(-1)], 1).double(); t0 = torch.cat([S[i:i + n], B[i:i + n]], 1).double()
        J = A.clone(); J.diagonal(dim1=1, dim2=2).mul_(1 + 1e-4).add_(1e-9 * A.diagonal(dim1=1, dim2=2).mean(1, keepdim=True))
        L, info = torch.linalg.cholesky_ex(J); r = rhs - torch.einsum("nij,nj->ni", A, t0)
        t1 = f16((t0 + torch.cholesky_solve(r[..., None], L)[..., 0]).float()).double()
        obj = lambda t: (t * torch.einsum("nij,nj->ni", A, t)).sum(1) - 2 * (t * rhs).sum(1)
        ok = (info == 0) & torch.isfinite(t1).all(1) & (t1[:, :ng].abs() > 1e-7).all(1); t1 = torch.where(ok[:, None], t1, t0)
        t = torch.where((obj(t1) < obj(t0))[:, None], t1, t0).float(); S[i:i + n], B[i:i + n] = t[:, :ng], t[:, ng:]

def sweep(W, codes, S, B, P, nb):
    """One coordinate-descent pass. nb: per-row max code, so tensors with different bit widths can share a pass."""
    gs, Hr = P.gs, P.Hr; Q = dq(codes, S, B, gs); G = (Q - W) @ Hr; moved = 0
    for g in range(W.shape[1] // gs):
        a, e = g * gs, (g + 1) * gs; Hb = Hr[a:e, a:e]; hd = Hb.diagonal(); Gb = G[:, a:e].clone(); q = Q[:, a:e]; s, b = S[:, g], B[:, g]
        D = torch.zeros_like(Gb); cc = codes[:, a:e]
        for i in range(gs):
            c = torch.minimum(((q[:, i] - Gb[:, i] / hd[i] - b) / s).round_().clamp_(min=0), nb); dl = c * s + b - q[:, i]
            Gb.addr_(dl, Hb[i]); D[:, i] = dl; cc[:, i] = c.to(torch.uint8)
        moved += (D != 0).sum(); G.addmm_(D, Hr[a:e])
    return moved

def quantize(W, bits, P, sweeps=3):
    """W: [N, K] float32 target; bits: int or per-row tensor. Returns codes/scales/biases in original column order and the undamped error."""
    gs = P.gs; W = W[:, P.perm]; N, K = W.shape; ng = K // gs; dev = W.device
    bv = torch.full((N,), bits, device=dev) if isinstance(bits, int) else bits
    nb = (2.0 ** bv - 1).float(); groups = [(int(x), (bv == x).nonzero()[:, 0]) for x in bv.unique()]
    codes = torch.empty(N, K, dtype=torch.uint8, device=dev); S = torch.empty(N, ng, device=dev); B = torch.empty(N, ng, device=dev); Wk = W.clone()
    for g in range(ng):
        a, e = g * gs, (g + 1) * gs; blk = Wk[:, a:e].clone(); Ub = P.U[a:e, a:e]; du = Ub.diagonal(); s = torch.empty(N, device=dev); b = torch.empty(N, device=dev)
        for x, rows in groups: s[rows], b[rows] = lsq_affine(blk[rows], 1 / du.square(), x)
        s, b = f16(s), f16(b); s = torch.where(s.abs() < 1e-7, torch.full_like(s, 1e-6), s); S[:, g], B[:, g] = s, b; E = torch.empty_like(blk)
        for i in range(gs):
            w = blk[:, i]; c = torch.minimum(((w - b) / s).round_().clamp_(min=0), nb); er = (w - c * s - b) / du[i]; E[:, i] = er
            codes[:, a + i] = c.to(torch.uint8)
            if i + 1 < gs: blk[:, i + 1:].addr_(er, Ub[i, i + 1:], alpha=-1)
        if e < K: Wk[:, e:].addmm_(E, P.U[a:e, e:], alpha=-1)
    del Wk; trace = [quad(dq(codes, S, B, gs) - W, P.H)]
    for _ in range(sweeps):
        refit(W, codes, S, B, P); sweep(W, codes, S, B, P, nb); trace.append(quad(dq(codes, S, B, gs) - W, P.H))
    if sweeps: refit(W, codes, S, B, P); trace.append(quad(dq(codes, S, B, gs) - W, P.H))
    co = torch.empty_like(codes); co[:, P.perm] = codes; so = torch.empty_like(S); so[:, P.go] = S; bo = torch.empty_like(B); bo[:, P.go] = B
    return co, so, bo, trace

def wlsq(W, diag, bits, gs=128):
    """V1's method: per-group weighted least squares, diagonal importance only."""
    N, K = W.shape; S = []; B = []; C = []
    for g in range(K // gs):
        x = W[:, g * gs:(g + 1) * gs]; d = diag[g * gs:(g + 1) * gs].clamp(min=diag.mean() * 1e-3); s, b = lsq_affine(x, d, bits); s, b = f16(s), f16(b)
        C.append(((x - b[:, None]) / s[:, None]).round().clamp(0, 2 ** bits - 1).to(torch.uint8)); S.append(s); B.append(b)
    return torch.cat(C, 1), torch.stack(S, 1), torch.stack(B, 1)

def pack(codes, bits):
    """uint8 codes -> MLX little-endian uint32 rows."""
    import numpy as np
    c = codes.cpu().numpy(); N, K = c.shape
    if bits == 8: return c.copy().view(np.uint32)
    b = ((c[:, :, None] >> np.arange(bits, dtype=np.uint8)) & 1).reshape(N, K * bits)
    return np.packbits(b, axis=1, bitorder="little").reshape(N, -1).view(np.uint32).copy()
