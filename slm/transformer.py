import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, block_size, attn_dropout=0.1, proj_dropout=0.1):
        super().__init__()

        assert embed_dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.block_size = block_size
        
        self.attn_dropout = nn.Dropout(attn_dropout)

        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)

        self.proj_dropout = nn.Dropout(proj_dropout)

    def forward(self, x, past_kv=None, use_cache=False):
        B, T, C = x.shape
        H = self.num_heads
        D = self.head_dim

        qkv = self.qkv(x)

        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(B, T, H, D).transpose(1, 2)
        k = k.view(B, T, H, D).transpose(1, 2)
        v = v.view(B, T, H, D).transpose(1, 2)
        
        if past_kv is not None:
            if T != 1:
                raise ValueError("KV cache currently supports one new token")

            past_k, past_v = past_kv

            k = torch.cat([past_k, k], dim=-2)
            v = torch.cat([past_v, v], dim=-2)

        if k.size(-2) > self.block_size:
            raise ValueError("Context length exceeded")

        present = (k, v) if use_cache else None

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.attn_dropout.p if self.training else 0.0,
            is_causal=(past_kv is None)
        )

        out = out.transpose(1, 2).contiguous()
        out = out.view(B, T, C)
        out = self.proj(out)
        out = self.proj_dropout(out)
        
        if use_cache:
            return out, present

        return out


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, block_size, ffn_multiplier=4, dropout=0.1):
        super().__init__()

        self.norm1 = nn.LayerNorm(embed_dim)
        self.attention = MultiHeadAttention(embed_dim, num_heads, block_size, attn_dropout=dropout, proj_dropout=dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_multiplier * embed_dim),
            nn.GELU(),
            nn.Linear(ffn_multiplier * embed_dim, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, past_kv=None, use_cache=False):
        if use_cache:
            attn_out, present = self.attention(
                self.norm1(x),
                past_kv=past_kv,
                use_cache=True
            )

        else:
            attn_out = self.attention(self.norm1(x))

        x = x + attn_out
        x = x + self.ffn(self.norm2(x))

        if use_cache:
            return x, present
            
        return x
