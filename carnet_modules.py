"""CARNet architecture skeleton.

"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _resize_like(x, ref):
    if x.shape[2:] == ref.shape[2:]:
        return x
    return F.interpolate(x, size=ref.shape[2:], mode="bilinear", align_corners=False)


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, d=1, groups=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, k, s, p, dilation=d, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class CandidateBank(nn.Module):
    """Generates eight candidate features across (LI, TC, IC, NV, CB).

    Internal candidate operators are omitted in this pre-publication skeleton.
    """

    def __init__(self, in_ch, cand_ch=64):
        super().__init__()
        self.in_ch = in_ch
        self.cand_ch = cand_ch

    def forward(self, r, a):
        raise NotImplementedError("Candidate operators will be released after publication.")


class SACPR(nn.Module):
    def __init__(self, in_ch, cand_ch=64, out_ch=128, num_paths=8, refine_attn=None):
        super().__init__()
        self.num_paths = num_paths
        self.bank = CandidateBank(in_ch, cand_ch)
        self.router = nn.Sequential(
            ConvBNReLU(cand_ch * num_paths, cand_ch, k=3, p=1),
            nn.Conv2d(cand_ch, num_paths, kernel_size=1),
        )
        self.proj = ConvBNReLU(cand_ch, out_ch, k=3, p=1)
        self.attn = refine_attn if refine_attn is not None else nn.Identity()

    def forward(self, r, a):
        cands = self.bank(r, a)
        ref = cands[0]
        cands = [_resize_like(c, ref) for c in cands]

        logits = self.router(torch.cat(cands, dim=1))
        w = F.softmax(logits, dim=1).unsqueeze(2)
        fused = (torch.stack(cands, dim=1) * w).sum(dim=1)
        return self.attn(self.proj(fused))


class DCPM(nn.Module):
    """Cross-level dual-context block (channel context + spatial prototypes)."""

    def __init__(self, dim=128, proto_size=None):
        super().__init__()
        self.dim = dim
        self.proto_size = proto_size
        self.q_proj = nn.Conv2d(dim, dim, kernel_size=1)
        self.kv_proj = nn.Conv2d(dim, dim * 2, kernel_size=1)
        self.t_proj = nn.Conv2d(dim, dim, kernel_size=1)
        self.refine = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=1),
        )

    def _channel_context(self, q, k, v):
        raise NotImplementedError("Released after publication.")

    def _spatial_prototype(self, q, k, v):
        raise NotImplementedError("Released after publication.")

    def forward(self, f_q, f_kv, f_t):
        f_q = _resize_like(f_q, f_t)
        f_kv = _resize_like(f_kv, f_t)

        q = self.q_proj(f_q)
        k, v = torch.chunk(self.kv_proj(f_kv), 2, dim=1)
        z = self.t_proj(f_t)

        y_c = self._channel_context(q, k, v)
        y_s = self._spatial_prototype(q, k, v)
        return self.refine(y_c + y_s + z)


class LKBranch(nn.Module):
    def __init__(self, ch, k, d):
        super().__init__()
        pad = (k - 1) // 2
        self.dw = nn.Conv2d(ch, ch, kernel_size=k, padding=pad, groups=ch)
        self.dw_dil = nn.Conv2d(ch, ch, kernel_size=k, padding=pad * d, dilation=d, groups=ch)
        self.pw = nn.Conv2d(ch, ch, kernel_size=1)

    def forward(self, x):
        return x * self.pw(self.dw_dil(self.dw(x)))


class SLCA(nn.Module):
    def __init__(self, ch, scales=((5, 2), (7, 3), (11, 4))):
        super().__init__()
        self.local_branch = ConvBNReLU(ch, ch, k=1, p=0)
        self.lk_branches = nn.ModuleList(
            [LKBranch(ch, k, d) for k, d in scales]
        )

    def _select_and_fuse(self, branches):
        raise NotImplementedError("Scale selection will be released after publication.")

    def forward(self, x):
        branches = [self.local_branch(x)] + [b(x) for b in self.lk_branches]
        return self._select_and_fuse(branches)


class CARNet(nn.Module):
    def __init__(
        self,
        rgb_encoder,
        aux_encoder,
        enc_chs=(256, 512, 1024, 2048),
        feat_ch=128,
        sacpr_cand_ch=64,
    ):
        super().__init__()
        self.aux_adapter = nn.Conv2d(1, 3, kernel_size=1)
        self.rgb_encoder = rgb_encoder
        self.aux_encoder = aux_encoder

        self.sacpr = nn.ModuleList(
            [SACPR(c, cand_ch=sacpr_cand_ch, out_ch=feat_ch) for c in enc_chs]
        )
        self.dcpm = nn.ModuleList([DCPM(dim=feat_ch) for _ in range(4)])

        self.slca4 = SLCA(feat_ch)
        self.slca3 = SLCA(feat_ch * 2)
        self.slca2 = SLCA(feat_ch * 3)
        self.slca1 = SLCA(feat_ch * 4)

        self.heads = nn.ModuleList(
            [nn.Conv2d(c, 1, kernel_size=1) for c in (feat_ch * 4, feat_ch * 3, feat_ch * 2, feat_ch)]
        )

    def forward(self, rgb, aux):
        aux = _resize_like(aux, rgb)
        if aux.shape[1] == 1:
            aux = self.aux_adapter(aux)

        r = self.rgb_encoder(rgb)
        a = self.aux_encoder(aux)
        f = [m(ri, ai) for m, ri, ai in zip(self.sacpr, r, a)]

        g4 = self.dcpm[3](f[1], f[2], f[3])
        g3 = self.dcpm[2](f[0], f[1], f[2])
        g2 = self.dcpm[1](f[0], f[1], f[1])
        g1 = self.dcpm[0](f[0], f[0], f[0])

        m4 = self.slca4(g4)
        m3 = self.slca3(torch.cat([g3, _resize_like(m4, g3)], dim=1))
        m2 = self.slca2(torch.cat([g2, _resize_like(m3, g2)], dim=1))
        m1 = self.slca1(torch.cat([g1, _resize_like(m2, g1)], dim=1))

        out_size = rgb.shape[2:]
        return tuple(
            F.interpolate(head(feat), size=out_size, mode="bilinear", align_corners=False)
            for head, feat in zip(self.heads, (m1, m2, m3, m4))
        )
