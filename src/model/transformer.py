"""Detection transformer: RoPE encoder over vessel tokens and a query decoder with box heads."""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from src.model.rope import RotaryEmbedding3D, apply_rotary_emb


def get_clones(module, n):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(n)])


def get_activation_fn(name):
    return {"relu": F.relu, "gelu": F.gelu}[name]


def inverse_sigmoid(x, eps=1e-5):
    x = x.clamp(min=0, max=1)
    return torch.log(x.clamp(min=eps) / (1 - x).clamp(min=eps))


class MLPHead(nn.Module):
    """1x1-conv MLP over (B, C, N) with GroupNorm(1, C), ReLU and dropout after each hidden layer."""

    def __init__(self, input_dim, hidden_dims, output_dim, dropout=0.0):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers += [
                nn.Conv1d(prev, h, 1, bias=False),
                nn.GroupNorm(1, h),
                nn.ReLU(),
                nn.Dropout(p=dropout),
            ]
            prev = h
        layers.append(nn.Conv1d(prev, output_dim, 1))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class RoPEMultiheadAttention(nn.Module):
    """Multi-head attention whose queries and keys are rotated by 3D RoPE."""

    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, query, key, value, key_padding_mask=None, freqs_cis_q=None, freqs_cis_k=None):
        """query (B, Tq, D), key/value (B, Tk, D); key_padding_mask (B, Tk), True = ignore."""
        B, Tq, _ = query.shape
        Tk = key.shape[1]
        q = self.q_proj(query).view(B, Tq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(B, Tk, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(B, Tk, self.n_heads, self.head_dim).transpose(1, 2)
        if freqs_cis_q is not None:
            q, k = apply_rotary_emb(q, k, freqs_cis_q, freqs_cis_k if freqs_cis_k is not None else freqs_cis_q)

        attn_mask = None
        if key_padding_mask is not None:
            attn_mask = torch.zeros(B, 1, 1, Tk, device=key_padding_mask.device, dtype=q.dtype)
            attn_mask.masked_fill_(key_padding_mask[:, None, None, :], float("-inf"))

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(B, Tq, self.d_model)
        return self.out_proj(out)


class EncoderLayer(nn.Module):
    """Post-norm encoder layer. The level embedding is added to the features before every layer."""

    def __init__(self, d_model, d_ffn, dropout, activation, n_heads, rope_theta, rope_freq_scale):
        super().__init__()
        self.self_attn = RoPEMultiheadAttention(d_model, n_heads, dropout=dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.activation = get_activation_fn(activation)
        self.dropout2 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout3 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.rope_embed = RotaryEmbedding3D(d_model // n_heads, n_heads, rope_theta, rope_freq_scale)

    def forward(self, x, level_pe, key_padding_mask, coords):
        x = x + level_pe
        cis = self.rope_embed(coords)
        x2 = self.self_attn(x, x, x, key_padding_mask=key_padding_mask, freqs_cis_q=cis, freqs_cis_k=cis)
        x = self.norm1(x + self.dropout1(x2))
        x2 = self.linear2(self.dropout2(self.activation(self.linear1(x))))
        return self.norm2(x + self.dropout3(x2))


class Encoder(nn.Module):
    def __init__(self, layer, num_layers, use_checkpoint=False):
        super().__init__()
        self.layers = get_clones(layer, num_layers)
        self.use_checkpoint = use_checkpoint

    def forward(self, x, level_pe, key_padding_mask, coords):
        for layer in self.layers:
            if self.use_checkpoint and self.training:
                x = torch.utils.checkpoint.checkpoint(
                    layer, x, level_pe, key_padding_mask, coords, use_reentrant=False,
                )
            else:
                x = layer(x, level_pe, key_padding_mask, coords)
        return x


class DecoderLayer(nn.Module):
    """Query self-attention, cross-attention to the encoded tokens, FFN (post-norm)."""

    def __init__(self, d_model, d_ffn, dropout, activation, n_heads, rope_theta, rope_freq_scale):
        super().__init__()
        self.cross_attn = RoPEMultiheadAttention(d_model, n_heads, dropout=dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = RoPEMultiheadAttention(d_model, n_heads, dropout=dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.activation = get_activation_fn(activation)
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)
        self.rope_embed_query = RotaryEmbedding3D(d_model // n_heads, n_heads, rope_theta, rope_freq_scale)

    def forward(self, ref, ref_pos, memory, memory_pos, key_padding_mask, query_coords, memory_cis):
        query_cis = self.rope_embed_query(query_coords)
        ref = ref + ref_pos
        ref2 = self.self_attn(ref, ref, ref, freqs_cis_q=query_cis, freqs_cis_k=query_cis)
        ref = self.norm2(ref + self.dropout2(ref2))

        ref = ref + ref_pos
        memory = memory + memory_pos
        ref2 = self.cross_attn(
            ref, memory, memory, key_padding_mask=key_padding_mask,
            freqs_cis_q=query_cis, freqs_cis_k=memory_cis,
        )
        ref = self.norm1(ref + self.dropout1(ref2))

        ref2 = self.linear2(self.dropout3(self.activation(self.linear1(ref))))
        return self.norm3(ref + self.dropout4(ref2))


class Decoder(nn.Module):
    """Stack of decoder layers. The reference points stay fixed across layers; boxes are
    predicted from the last layer only (centre refined around the reference point)."""

    def __init__(self, layer, num_layers, d_model, num_classes, head_dropout):
        super().__init__()
        self.layers = get_clones(layer, num_layers)
        self.num_layers = num_layers
        hidden = [d_model, d_model]
        self.center_head = MLPHead(d_model, hidden, 3, head_dropout)
        self.size_head = MLPHead(d_model, hidden, 3, head_dropout)
        self.class_head = MLPHead(d_model, hidden, num_classes + 1, head_dropout)

    def forward(self, query, ref_loc, query_pos, memory, memory_pos, key_padding_mask,
                memory_cis, patch_size_mm):
        output = query
        query_coords = ref_loc * patch_size_mm.unsqueeze(1)
        for layer in self.layers:
            output = layer(output, query_pos, memory, memory_pos, key_padding_mask, query_coords, memory_cis)

        out = output.permute(0, 2, 1)
        center = (self.center_head(out).permute(0, 2, 1) + inverse_sigmoid(ref_loc)).sigmoid()
        class_logits = self.class_head(out).permute(0, 2, 1)
        size = self.size_head(out).permute(0, 2, 1).sigmoid()
        return [{
            "class_logits": class_logits,
            "size": size,
            "center": center,
            "pre_refinement_center": ref_loc,
            "class_probs": F.softmax(class_logits, dim=-1),
        }]


class DetectionTransformer(nn.Module):
    """CLS token + vessel tokens -> RoPE encoder -> query decoder.

    Token and query coordinates are in millimetres; see DetectionModel for how they are formed.
    """

    def __init__(self, cfg):
        super().__init__()
        tcfg = cfg.MODEL.TRANSFORMER
        dcfg = cfg.DETECTION
        d_model = cfg.MODEL.D_MODEL

        self.level_embed = nn.Parameter(torch.Tensor(tcfg.N_LEVELS, d_model))
        self.reference_points = nn.Linear(d_model, 3)
        self.cls_token = nn.Parameter(torch.zeros(d_model))
        self.cls_pos_embed = nn.Parameter(torch.zeros(d_model))

        layer_args = (
            d_model, tcfg.FFN_DIM, tcfg.DROPOUT, tcfg.ACTIVATION, tcfg.N_HEADS,
            tcfg.ROPE_BASE, float(tcfg.ROPE_FREQ_SCALE),
        )
        self.encoder = Encoder(EncoderLayer(*layer_args), tcfg.N_ENC_LAYERS, use_checkpoint=tcfg.USE_CHECKPOINT)
        self.decoder = Decoder(
            DecoderLayer(*layer_args), dcfg.DECODER.N_LAYERS, d_model,
            dcfg.NUM_CLASSES, dcfg.DECODER.HEAD_DROPOUT,
        )
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.reference_points.weight.data, gain=1.0)
        nn.init.constant_(self.reference_points.bias.data, 0.0)
        nn.init.normal_(self.level_embed)
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.cls_pos_embed, std=0.02)

    def forward(self, feats, pos_embs, query_embed, key_padding_mask, coords, patch_size_mm):
        """feats/pos_embs (B, T, D), key_padding_mask (B, T), coords (B, T, 3), patch_size_mm (B, 3)."""
        bs = feats.shape[0]
        cls = self.cls_token.view(1, 1, -1).expand(bs, -1, -1)
        cls_pos = self.cls_pos_embed.view(1, 1, -1).expand(bs, -1, -1)
        x = torch.cat([cls, feats], dim=1)
        pos = torch.cat([cls_pos, pos_embs], dim=1)
        mask = torch.cat([torch.zeros(bs, 1, device=key_padding_mask.device, dtype=key_padding_mask.dtype),
                          key_padding_mask], dim=1)
        coords_all = torch.cat([torch.zeros(bs, 1, 3, device=coords.device, dtype=coords.dtype), coords], dim=1)

        memory = self.encoder(x, pos, mask, coords_all)[:, 1:]
        memory_cis = self.encoder.layers[0].rope_embed(coords)

        ref_pos, ref = torch.split(query_embed, memory.shape[-1], dim=1)
        ref_pos = ref_pos.unsqueeze(0).expand(bs, -1, -1)
        ref = ref.unsqueeze(0).expand(bs, -1, -1)
        ref_loc = self.reference_points(ref_pos).sigmoid()

        return self.decoder(ref, ref_loc, ref_pos, memory, pos_embs, key_padding_mask, memory_cis, patch_size_mm)
