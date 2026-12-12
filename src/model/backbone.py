"""MedNeXt encoder and the vessel-guided tokeniser that turns its feature maps into transformer tokens."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MedNeXtBlock(nn.Module):
    """Depthwise conv -> GroupNorm -> 1x1 expand -> GELU -> 1x1 compress (+ residual)."""

    def __init__(self, in_channels, out_channels, exp_r=4, kernel_size=3, do_res=True):
        super().__init__()
        self.do_res = do_res
        self.conv1 = nn.Conv3d(in_channels, in_channels, kernel_size, stride=1,
                               padding=kernel_size // 2, groups=in_channels)
        self.norm = nn.GroupNorm(num_groups=in_channels, num_channels=in_channels)
        self.conv2 = nn.Conv3d(in_channels, exp_r * in_channels, kernel_size=1)
        self.act = nn.GELU()
        self.conv3 = nn.Conv3d(exp_r * in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        x1 = self.conv3(self.act(self.conv2(self.norm(self.conv1(x)))))
        return x + x1 if self.do_res else x1


class MedNeXtDownBlock(MedNeXtBlock):
    """MedNeXt block with a strided depthwise conv and a strided 1x1 residual projection."""

    def __init__(self, in_channels, out_channels, stride=2, exp_r=4, kernel_size=3):
        super().__init__(in_channels, out_channels, exp_r, kernel_size, do_res=False)
        self.res_conv = nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=stride)
        self.conv1 = nn.Conv3d(in_channels, in_channels, kernel_size, stride=stride,
                               padding=kernel_size // 2, groups=in_channels)

    def forward(self, x):
        return super().forward(x) + self.res_conv(x)


class MedNeXtStage(nn.Module):
    def __init__(self, in_c, out_c, n_blocks, stride, exp_r, kernel_size):
        super().__init__()
        if stride > 1:
            self.down = MedNeXtDownBlock(in_c, out_c, stride, exp_r, kernel_size)
        else:
            assert in_c == out_c
            self.down = None
        self.trunk = nn.ModuleList([
            MedNeXtBlock(out_c, out_c, exp_r, kernel_size) for _ in range(n_blocks)
        ])

    def forward(self, x):
        if self.down is not None:
            x = self.down(x)
        for block in self.trunk:
            x = block(x)
        return x


class ChannelLastLayerNorm(nn.Module):
    """LayerNorm over the channel axis of a (B, C, D, H, W) tensor."""

    def __init__(self, num_channels):
        super().__init__()
        self.norm = nn.LayerNorm(num_channels)

    def forward(self, x):
        return self.norm(x.movedim(1, -1)).movedim(-1, 1)


def voxel_grid(d, h, w, device):
    """(d*h*w, 3) integer (z, y, x) indices in C order."""
    zz, yy, xx = torch.meshgrid(
        torch.arange(d, device=device), torch.arange(h, device=device),
        torch.arange(w, device=device), indexing="ij",
    )
    return torch.stack([zz, yy, xx], dim=-1).reshape(-1, 3)


class MedNeXtBackbone(nn.Module):
    """MedNeXt encoder exposing three feature levels (strides 8, 16 and 32 by default).

    Besides the features it provides the vessel-guided tokeniser:
      * `compute_vessel_masks`: which feature cells contain enough artery/vein voxels;
      * `token_coordinates`: centre of every feature cell in input voxels, scaled by spacing;
      * `mask_and_flatten`: projects each level to d_model, adds artery/vein type and level
        embeddings, and gathers the kept tokens into a padded (B, T, d_model) sequence.
    """

    def __init__(self, cfg):
        super().__init__()
        bcfg = cfg.MODEL.BACKBONE
        vcfg = cfg.MODEL.VESSEL_TOKENS
        d_model = cfg.MODEL.D_MODEL
        widths = list(bcfg.N_FILTERS_PER_STAGE)
        n_blocks = list(bcfg.N_BLOCKS_PER_STAGE)
        strides = list(bcfg.STRIDES)
        exp_r = list(bcfg.EXP_R)
        self.expose_stages = list(bcfg.EXPOSE_STAGES)

        self.stem = nn.Sequential(
            nn.Conv3d(1, widths[0], kernel_size=1),
            nn.GroupNorm(num_groups=widths[0], num_channels=widths[0]),
        )
        self.stages = nn.ModuleList()
        prev_c = widths[0]
        for out_c, nb, s, e in zip(widths, n_blocks, strides, exp_r):
            self.stages.append(MedNeXtStage(prev_c, out_c, nb, s, e, bcfg.KERNEL_SIZE))
            prev_c = out_c

        cum, cum_all = 1, []
        for s in strides:
            cum *= s
            cum_all.append(cum)
        self.cumulative_strides = [cum_all[i] for i in self.expose_stages]
        self.layer_hidden_dims = [widths[i] for i in self.expose_stages]

        self.input_proj_list = nn.ModuleList([
            nn.Sequential(nn.Conv3d(c, d_model, kernel_size=1), ChannelLastLayerNorm(d_model))
            for c in self.layer_hidden_dims
        ])
        for proj in self.input_proj_list:
            nn.init.xavier_uniform_(proj[0].weight, gain=1)
            nn.init.constant_(proj[0].bias, 0)
        self.vessel_type_embed = nn.Embedding(2, d_model)

        self.thresholds = list(vcfg.MID_LEVEL_THRESHOLD)
        self.d_model = d_model

    def encode_multiscale_feats(self, x):
        x = self.stem(x)
        feats = []
        for stage in self.stages:
            x = stage(x)
            feats.append(x)
        return [feats[i] for i in self.expose_stages]

    def compute_vessel_masks(self, vessel_seg, feats, generator=None):
        """Per level: binary token mask (B, 1, d, h, w) and artery / vessel fractions (B, d*h*w).

        Fractions come from trilinearly resizing the artery and vein maps to the level grid.
        A cell is kept when artery + vein >= MID_LEVEL_THRESHOLD[level]; the finest level also
        requires an artery majority. The coarsest level keeps every cell. A level left empty
        gets one random cell (drawn from `generator` when given).
        """
        artery = (vessel_seg == 1).float().detach()
        vein = (vessel_seg == 2).float().detach()
        masks, artery_fracs, vessel_fracs = [], [], []
        for i, feat in enumerate(feats):
            size = tuple(feat.shape[-3:])
            a = F.interpolate(artery, size=size, mode="trilinear", align_corners=False)
            v = F.interpolate(vein, size=size, mode="trilinear", align_corners=False)
            vessel = a + v
            mask = (vessel >= self.thresholds[min(i, len(self.thresholds) - 1)]).float()
            if i == 0:
                mask = mask * (a / (a + v + 1e-8) >= 0.5).float()
            if i == len(feats) - 1:
                mask = torch.ones_like(mask)
            for b in range(mask.shape[0]):
                if mask[b].sum() == 0:
                    d = torch.randint(0, mask.shape[2], (1,), generator=generator)
                    h = torch.randint(0, mask.shape[3], (1,), generator=generator)
                    w = torch.randint(0, mask.shape[4], (1,), generator=generator)
                    mask[b, 0, d, h, w] = 1.0
            masks.append(mask)
            artery_fracs.append((a / (vessel + 1e-8)).flatten(2).squeeze(1))
            vessel_fracs.append(vessel.flatten(2).squeeze(1))
        return masks, {"artery_fracs": artery_fracs, "vessel_fracs": vessel_fracs}

    def token_coordinates(self, feats, spacing):
        """Per level (B, d*h*w, 3): cell centres in input voxels times `spacing` (B, 3)."""
        coords = []
        for feat, stride in zip(feats, self.cumulative_strides):
            grid = voxel_grid(*feat.shape[-3:], device=feat.device).float()
            grid = grid * stride + (stride - 1) / 2.0
            coords.append(grid.unsqueeze(0) * spacing.unsqueeze(1))
        return coords

    def mask_and_flatten(self, feats, masks, vessel_info, level_embed, coords_per_level):
        """Kept tokens of all levels, level-major, zero-padded to the batch maximum.

        Returns feats (B, T, d), level embeddings (B, T, d), padding mask (B, T; True = pad)
        and coordinates (B, T, 3).
        """
        bsz = feats[0].shape[0]
        n_lvl = len(feats)
        artery_emb = self.vessel_type_embed.weight[0]
        vein_emb = self.vessel_type_embed.weight[1]
        f_l, p_l, m_l, c_l = [], [], [], []
        for lvl, feat in enumerate(feats):
            f = self.input_proj_list[lvl](feat).flatten(2).transpose(1, 2)
            n = f.shape[1]
            m = masks[lvl].flatten(2).squeeze(1).bool().reshape(bsz, -1)
            pe = torch.zeros(n, self.d_model, device=f.device, dtype=feat.dtype) + level_embed[lvl].unsqueeze(0)
            af = vessel_info["artery_fracs"][lvl].reshape(bsz, -1)
            vf = vessel_info["vessel_fracs"][lvl].reshape(bsz, -1)
            vt = af.unsqueeze(-1) * artery_emb + (1 - af).unsqueeze(-1) * vein_emb
            if lvl == n_lvl - 1:
                vt = vt * (vf >= 0.5).unsqueeze(-1).float()
            f_l.append(f + vt)
            p_l.append(pe.unsqueeze(0).expand(bsz, -1, -1))
            m_l.append(m)
            c_l.append(coords_per_level[lvl].to(f.device).reshape(bsz, n, -1))

        all_f = torch.cat(f_l, 1)
        all_p = torch.cat(p_l, 1)
        all_m = torch.cat(m_l, 1)
        n_keep = all_m.sum(1)
        max_len = int(n_keep.max())
        take = torch.sort((~all_m).to(torch.int8), dim=1, stable=True).indices[:, :max_len]
        pad_mask = torch.arange(max_len, device=all_f.device).unsqueeze(0) >= n_keep.unsqueeze(1)

        def gather(x):
            g = torch.gather(x, 1, take.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
            return g.masked_fill(pad_mask.unsqueeze(-1), 0)

        return gather(all_f), gather(all_p), pad_mask, gather(torch.cat(c_l, 1))
