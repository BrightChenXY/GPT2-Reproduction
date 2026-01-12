from dataclasses import dataclass
import torch
import torch.nn as nn
from torch.nn import functional as F


# -----------------------------------------------------------------------------------------
class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = (nn.Linear(config.n_embd, 4 * config.n_embd),)
        self.gelu = (nn.GELU(),)
        self.c_proj = (nn.Linear(4 * config.n_embd, config.n_embd),)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = nn.CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = nn.MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


@dataclass
class GPTConfig:
    vocab_size: int = 256
    block_size: int = 65
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(
            dict(
                # weights of the token embeddings
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                # weights of the position embeddings
                wpe=nn.Embedding(config.block_size, config.n_embd),
                # hidden layer
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                # final layer norm(new layer added by GPT-2)
                ln_f=nn.LayerNorm(config.n_embd),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # nn.ModuleDict({
        #     'wte': nn.Embedding(config.vocab_size, config.n_embd),
        #     'wpe': nn.Embedding(config.block_size, config.n_embd),
        #     'drop': nn.Dropout(0.1),
        #     'h': nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
        #     'ln_f': nn.LayerNorm(config.n_embd),
        # })

    #     self.apply(self._init_weights)

    # def _init_weights(self, module):
    #     if isinstance(module, nn.Linear):
    #         nn.init.normal_(module.weight, mean=0.0, std=0.02)
    #         if module.bias is not None:
    #             nn.init.zeros_(module.bias)
    #     elif isinstance(module, nn.Embedding):
    #         nn.init.normal_(module.weight, mean=0.0, std=0.02)

    # def forward(self, idx, targets=None):
    #     b, t = idx.size()
    #     assert t <= self.config.block_size, "Cannot forward, model block size is exhausted."

    #     token_embeddings = self.transformer['wte'](idx)
    #     position_embeddings = self.transformer['wpe'](torch.arange(t, device=idx.device).unsqueeze(0))
    #     x = self.transformer['drop'](token_embeddings + position_embeddings)

    #     for block in self.transformer['h']:
    #         x = block(x)

    #     x = self.transformer['ln_f'](x)
    #     logits = self.lm_head(x)

    #     if targets is not None:
    #         loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
    #         return logits, loss
    #     else:
    #         return logits
