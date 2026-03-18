import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import DropPath, trunc_normal_

# CES blocks 

class ConvFFN1D(nn.Module):
    def __init__(self, dim, exp_ratio=2):
        super().__init__()
        hidden = int(dim * exp_ratio)
        self.norm = nn.BatchNorm1d(dim)
        self.proj = nn.Conv1d(dim, hidden, kernel_size=1)
        self.dwc = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, groups=hidden)
        self.fc2 = nn.Conv1d(hidden, dim, kernel_size=1)
        self.act = nn.GELU()
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv1d):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm1d):
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.)

    def forward(self, x):
        shortcut = x
        x = self.norm(x)
        x = self.proj(x)
        x = self.act(x)
        x = self.dwc(x)
        x = self.act(x)
        x = self.fc2(x)
        return x + shortcut


class ConvAttention1D(nn.Module):
    def __init__(self, dim, pdim=None, lk_size=13, sk_size=3):
        super().__init__()
        self.dim = dim
        self.pdim = pdim if pdim is not None else dim // 2
        assert 1 <= self.pdim <= dim

        self.lk_size = lk_size
        self.sk_size = sk_size

        # static large-kernel depthwise filter
        self.lk_filter = nn.Parameter(torch.randn(self.pdim, 1, lk_size))
        nn.init.orthogonal_(self.lk_filter)

        # dynamic kernel generator
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.dwc_proj = nn.Sequential(
            nn.Conv1d(self.pdim, max(self.pdim // 2, 1), kernel_size=1),
            nn.GELU(),
            nn.Conv1d(max(self.pdim // 2, 1), self.pdim * sk_size, kernel_size=1),
        )

        nn.init.zeros_(self.dwc_proj[-1].weight)
        nn.init.zeros_(self.dwc_proj[-1].bias)

        self.norm = nn.BatchNorm1d(dim)
        self.aggr = nn.Conv1d(dim, dim, kernel_size=1)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv1d):
            if m is self.dwc_proj[-1]:
                return
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm1d):
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.)

    def forward(self, x):
        # x: [B, C, T]
        B, C, T = x.shape
        x = self.norm(x)

        x1, x2 = x[:, :self.pdim, :], x[:, self.pdim:, :]

        # static large-kernel DWConv
        x1_static = F.conv1d(
            x1, self.lk_filter,
            padding=self.lk_size // 2,
            groups=self.pdim
        )

        # dynamic DWConv per (batch, channel)
        g = self.global_pool(x1)   # [B, pdim, 1]
        dyn = self.dwc_proj(g)     # [B, pdim*sk, 1]
        dyn = dyn.view(B * self.pdim, 1, self.sk_size)

        x1_reshape = x1.reshape(1, B * self.pdim, T)
        x1_dyn = F.conv1d(
            x1_reshape,
            dyn,
            padding=self.sk_size // 2,
            groups=B * self.pdim
        )
        x1_dyn = x1_dyn.reshape(B, self.pdim, T)

        x_cat = torch.cat([x1_static + x1_dyn, x2], dim=1)
        return self.aggr(x_cat)


class CESIQBlock1D(nn.Module):
    def __init__(self, dim, drop_path=0.0, exp_ratio=2, lk_size=13, sk_size=3, pdim_ratio=0.5):
        super().__init__()
        self.ffn = ConvFFN1D(dim, exp_ratio=exp_ratio)
        self.attn = ConvAttention1D(dim, pdim=int(dim * pdim_ratio), lk_size=lk_size, sk_size=sk_size)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        x = self.ffn(x)
        x = x + self.drop_path(self.attn(x))
        return x


class CESBackbone1DSeq(nn.Module):
    """
    Return sequence features: [B, C, T]
    """
    def __init__(
        self,
        in_ch=2,
        embed_dim=64,
        depth=6,
        drop_path_rate=0.2,
        exp_ratio=2,
        lk_size=13,
        sk_size=3,
        pdim_ratio=0.5,
    ):
        super().__init__()
        self.in_norm = nn.BatchNorm1d(in_ch)
        self.stem = nn.Conv1d(in_ch, embed_dim, kernel_size=5, padding=2)

        blocks = []
        for i in range(depth):
            dpr = drop_path_rate * i / max(depth - 1, 1)
            blocks.append(
                CESIQBlock1D(
                    dim=embed_dim,
                    drop_path=dpr,
                    exp_ratio=exp_ratio,
                    lk_size=lk_size,
                    sk_size=sk_size,
                    pdim_ratio=pdim_ratio,
                )
            )
        self.blocks = nn.Sequential(*blocks)
        self.out_norm = nn.BatchNorm1d(embed_dim)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv1d):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm1d):
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.)

    def forward(self, x):
        # x: [B, in_ch, T]
        x = self.in_norm(x)
        x = self.stem(x)
        x = self.blocks(x)
        x = self.out_norm(x)
        return x  # [B, C, T]


# Learnable Positional Encoding

class LearnablePosEnc1D(nn.Module):
    def __init__(self, dim, base_len=128):
        super().__init__()
        self.base_len = base_len
        self.pe = nn.Parameter(torch.zeros(1, base_len, dim))
        trunc_normal_(self.pe, std=.02)

    def forward(self, x):
        # x: [B, T, C]
        B, T, C = x.shape
        if T == self.base_len:
            return x + self.pe
        pe = self.pe.transpose(1, 2)  # [1, C, T0]
        pe = F.interpolate(pe, size=T, mode="linear", align_corners=False)
        pe = pe.transpose(1, 2)       # [1, T, C]
        return x + pe


# Cross-Attention Fusion 

class CrossAttnFusion(nn.Module):
    """
    IQ as Query, AdP as Key/Value
    tokens: [B, T, C]
    """
    def __init__(self, dim, num_heads=4, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)

        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=attn_drop,
            batch_first=True,
        )
        self.proj_drop = nn.Dropout(proj_drop)

        self.ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
            nn.Dropout(proj_drop),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.ffn.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, iq_tokens, ap_tokens):
        # iq_tokens/ap_tokens: [B, T, C]
        q = self.norm_q(iq_tokens)
        kv = self.norm_kv(ap_tokens)

        attn_out, _ = self.attn(q, kv, kv, need_weights=False)  # [B,T,C]
        attn_out = self.proj_drop(attn_out)
        x = iq_tokens + attn_out
        x = x + self.ffn(x)
        return x  # fused tokens [B,T,C]


class CACESNet(nn.Module):
    def __init__(
        self,
        num_classes=11,
        embed_dim=64,
        depth=6,
        drop_path_rate=0.2,
        exp_ratio=2,
        lk_size=13,
        sk_size=3,
        pdim_ratio=0.5,
        num_heads=4,
        base_len=128,
        attn_drop=0.0,
        proj_drop=0.0,
    ):
        super().__init__()

        # IQ: [B,2,T]
        self.backbone_iq = CESBackbone1DSeq(
            in_ch=2,
            embed_dim=embed_dim,
            depth=depth,
            drop_path_rate=drop_path_rate,
            exp_ratio=exp_ratio,
            lk_size=lk_size,
            sk_size=sk_size,
            pdim_ratio=pdim_ratio,
        )

        # AP: [B,2,T] (Amp + ΔPhase)
        self.backbone_ap = CESBackbone1DSeq(
            in_ch=2,
            embed_dim=embed_dim,
            depth=depth,
            drop_path_rate=drop_path_rate,
            exp_ratio=exp_ratio,
            lk_size=lk_size,
            sk_size=sk_size,
            pdim_ratio=pdim_ratio,
        )

        # tokens norm before fusion
        self.tok_norm_iq = nn.LayerNorm(embed_dim)
        self.tok_norm_ap = nn.LayerNorm(embed_dim)

        # positional encoding
        self.pos_iq = LearnablePosEnc1D(embed_dim, base_len=base_len)
        self.pos_ap = LearnablePosEnc1D(embed_dim, base_len=base_len)

        # cross-attn fusion
        self.fusion = CrossAttnFusion(
            dim=embed_dim,
            num_heads=num_heads,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
        )

        # heads (main + aux)
        self.head_main = nn.Linear(embed_dim, num_classes)
        self.head_iq_aux = nn.Linear(embed_dim, num_classes)
        self.head_ap_aux = nn.Linear(embed_dim, num_classes)

        self._init_heads()

    def _init_heads(self):
        for m in [self.tok_norm_iq, self.tok_norm_ap]:
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

        trunc_normal_(self.head_main.weight, std=.02)
        nn.init.constant_(self.head_main.bias, 0)
        trunc_normal_(self.head_iq_aux.weight, std=.02)
        nn.init.constant_(self.head_iq_aux.bias, 0)
        trunc_normal_(self.head_ap_aux.weight, std=.02)
        nn.init.constant_(self.head_ap_aux.bias, 0)

    @staticmethod
    def _gap(feat_btC):
        # feat: [B,T,C] -> [B,C]
        return feat_btC.mean(dim=1)

    def forward(self, x_iq, x_ap):
        """
        x_iq: [B,2,T]
        x_ap: [B,2,T]  (Amp + ΔPhase)
        """
        # backbone seq features: [B,C,T]
        fiq = self.backbone_iq(x_iq)
        fap = self.backbone_ap(x_ap)

        # to tokens: [B,T,C]
        iq_tokens = fiq.permute(0, 2, 1).contiguous()
        ap_tokens = fap.permute(0, 2, 1).contiguous()

        # layernorm on tokens
        iq_tokens = self.tok_norm_iq(iq_tokens)
        ap_tokens = self.tok_norm_ap(ap_tokens)

        # add positional encoding
        iq_tokens = self.pos_iq(iq_tokens)
        ap_tokens = self.pos_ap(ap_tokens)

        # cross-attn fusion: IQ as Q, AP as K/V, residual on IQ
        fused_tokens = self.fusion(iq_tokens, ap_tokens)  # [B,T,C]

        # pooled embeddings
        e_fused = self._gap(fused_tokens)
        e_iq = self._gap(iq_tokens)
        e_ap = self._gap(ap_tokens)

        pred_main = self.head_main(e_fused)

        if self.training:
            pred_iq = self.head_iq_aux(e_iq)
            pred_ap = self.head_ap_aux(e_ap)
            return pred_main, pred_iq, pred_ap

        return pred_main


if __name__ == "__main__":
    B, T = 8, 128
    x_iq = torch.randn(B, 2, T)
    x_ap = torch.randn(B, 2, T)
    y = torch.randint(0, 11, (B,))

    model = CACESNet(num_classes=11, embed_dim=64, depth=6, num_heads=4, base_len=128)
    model.train()
    out = model(x_iq, x_ap)
    print([o.shape for o in out])

    model.eval()
    pred = model(x_iq, x_ap)
    print(pred.shape)
