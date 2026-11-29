import torch
import torch.nn as nn
import torch.nn.functional as F
from slm.transformer import TransformerBlock

class GPT(nn.Module):
    def __init__(self, vocab_size, block_size, embed_dim=128, num_heads=4, num_layers=4, ffn_multiplier=4):
        super().__init__()

        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(block_size, embed_dim)
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, block_size, ffn_multiplier=ffn_multiplier)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size)

    def forward(self, idx, past_kvs=None, use_cache=False):
        B, T = idx.shape
        
        past_len = 0

        if past_kvs is not None:
            past_len = past_kvs[0][0].size(-2)

        if past_len + T > self.block_size:
            raise ValueError("Context length exceeds block_size")

        positions = torch.arange(past_len, past_len + T, device=idx.device)

        token_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(positions)

        x = token_emb + pos_emb
        
        new_kvs = []
        
        for i, block in enumerate(self.blocks):
            past_kv = past_kvs[i] if past_kvs is not None else None

            if use_cache:
                x, present = block(
                    x,
                    past_kv=past_kv,
                    use_cache=True
                )
                new_kvs.append(present)

            else:
                x = block(x)
        
        x = self.final_norm(x)
        logits = self.lm_head(x)
        
        if use_cache:
            return logits, new_kvs
        
        return logits
