from dataclasses import dataclass
import math
import torch
import torch.nn as nn
from torch.nn import functional as F


# -----------------------------------------------------------------------------------------
class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        # regularization
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        # not really a 'bias', more of a mask, but following the OpenAI/HF naming though
        self.register_buffer(
            "bias", torch.tril(torch.ones(config.block_size, config.block_size))
        ).view(1, 1, config.block_size, config.block_size)

    def forward(self, x):
        B, T, C = x.size()
        '''
        batch size, sequence length, embedding dimensionality (n_embd)
        calculate query, key, values for all heads in batch and move head forward to be the batch
        nh is "number of heads", he is "head size", and C (number of channels) = nh * hs
        e.g. in GPT-2 (124M), n_head = 12, hs = 64, so nh * ns = C = 768 channels in the Transformer
        '''
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        # attention (materializes the large (T,T) matrix for all the queries and keys)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs
        # output projection
        y = self.c_proj(y)
        return y


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)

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
    vocab_size: int = 1024  # max sequence length
    block_size: int = 50257 # number of tokens: 50,000 BPE merges + 256 bytes tokens + 1 <|endoftext|> token
    n_layer: int = 12       # number of layers
    n_head: int = 12         # number of heads
    n_embd: int = 768       # embedding dimension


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
