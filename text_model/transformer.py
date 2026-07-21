"""
Step 4: the transformer itself, built from scratch.

This is a small decoder-only transformer - the same family of architecture as
GPT. Given a sequence of token ids, it predicts a probability distribution
over what the *next* token should be. Stack that prediction step
autoregressively (feed each prediction back in as input) and you get text
generation - which is exactly what 06_generate.py will do.

The building blocks, in the order data flows through them:

  1. Token embedding  - look up a learned vector for each token id.
  2. Positional embedding - add a learned vector for each position (1st,
     2nd, 3rd... token), since attention on its own has no sense of order.
  3. A stack of Transformer "blocks", each containing:
       a. Causal multi-head self-attention - each token looks back at
          earlier tokens (never future ones - that's "causal") and decides,
          via learned attention weights, which earlier tokens are most
          relevant to predicting what comes next.
       b. A small feedforward network applied to each position independently,
          giving the model extra capacity to process what attention gathered.
       c. Residual ("skip") connections and LayerNorm around both (a) and
          (b), which make deep networks like this much easier to train.
  4. A final linear layer projecting back to vocabulary-size logits (raw
     scores for "how likely is each possible next token").

We use `nn.Linear`/`nn.Embedding`/`nn.LayerNorm` as basic building blocks
(no point reimplementing matrix multiplication itself) but the attention
mechanism and transformer block are written out explicitly rather than
calling `nn.MultiheadAttention` or `nn.TransformerDecoder`, so every step is
visible.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 128   # max sequence length the model can attend over
    n_layer: int = 4        # number of transformer blocks stacked
    n_head: int = 4         # number of attention heads per block
    n_embd: int = 192       # embedding dimension ("width" of the model)
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention, written explicitly (no nn.MultiheadAttention).

    "Self"-attention because tokens attend to other tokens in the same
    sequence. "Causal" because token i is only allowed to attend to tokens
    <= i - otherwise the model could "cheat" by peeking at the very token
    it's supposed to predict.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head

        # One combined projection producing queries, keys, and values at once.
        self.qkv_proj = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.out_proj = nn.Linear(config.n_embd, config.n_embd)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Precompute the causal mask once (a lower-triangular matrix of 1s).
        # Registered as a buffer so it moves with the model (e.g. to a GPU)
        # but isn't treated as a trainable parameter.
        mask = torch.tril(torch.ones(config.block_size, config.block_size))
        self.register_buffer("causal_mask", mask.view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.shape  # batch size, sequence length, embedding dim

        qkv = self.qkv_proj(x)  # (B, T, 3*C)
        q, k, v = qkv.split(C, dim=2)

        # Reshape (B, T, C) -> (B, n_head, T, head_dim) so each head attends
        # independently, each learning to focus on different kinds of
        # relationships between tokens (e.g. one head might learn to track
        # "which issue was mentioned", another "what verb tense to use").
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention: how much should each token "attend to"
        # every other token? Scores are scaled down by sqrt(head_dim) so the
        # softmax doesn't saturate as head_dim grows.
        attn_scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, n_head, T, T)

        # Block future positions by setting their score to -infinity before
        # the softmax, so they get exactly zero attention weight.
        attn_scores = attn_scores.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        out = attn_weights @ v  # (B, n_head, T, head_dim) - weighted sum of value vectors
        out = out.transpose(1, 2).contiguous().view(B, T, C)  # merge heads back together

        return self.resid_dropout(self.out_proj(out))


class FeedForward(nn.Module):
    """Position-wise MLP: processes each token's vector independently.

    Attention mixes information *between* tokens; this gives the model extra
    processing capacity to transform that mixed information, applied
    identically at every position.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        hidden = 4 * config.n_embd  # the classic "4x widen then project back" GPT ratio
        self.net = nn.Sequential(
            nn.Linear(config.n_embd, hidden),
            nn.GELU(),
            nn.Linear(hidden, config.n_embd),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """One transformer block: attention, then feedforward, each with a
    residual connection and a LayerNorm beforehand ("pre-norm", the modern
    standard - it keeps gradients well-behaved in deep stacks)."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.ff = FeedForward(config)

    def forward(self, x):
        # Residual ("skip") connections: add the block's output to its input
        # rather than replacing it, so gradients have a direct path backward
        # through the whole network even if a given block hasn't learned
        # anything useful yet.
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class GPT(nn.Module):
    """The full model: embeddings -> stack of blocks -> output projection."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_final = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.config.block_size, "sequence longer than block_size"

        positions = torch.arange(T, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)
        x = self.dropout(x)

        for block in self.blocks:
            x = block(x)
        x = self.ln_final(x)

        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # Compare every position's predicted distribution against the
            # actual next token, averaged over the whole batch and sequence.
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """Autoregressively sample new tokens, one at a time, feeding each
        prediction back in as input for the next step."""
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size:]  # only the last block_size tokens fit
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-6)  # only need next-token prediction

            if top_k is not None:
                # Zero out (via -inf) all but the top_k most likely next tokens,
                # so we don't occasionally sample something wildly off-topic.
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)  # sample, don't just take the max
            idx = torch.cat([idx, next_id], dim=1)
        return idx


if __name__ == "__main__":
    # A quick smoke test with random weights and a tiny made-up vocabulary,
    # just to confirm shapes flow through correctly end-to-end.
    config = GPTConfig(vocab_size=100, block_size=16, n_layer=2, n_head=2, n_embd=32)
    model = GPT(config)

    batch = torch.randint(0, 100, (4, 16))
    targets = torch.randint(0, 100, (4, 16))
    logits, loss = model(batch, targets)
    print("logits shape:", logits.shape, "(batch, sequence, vocab_size)")
    print("loss:", loss.item())

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model has {n_params:,} parameters (this is a tiny smoke-test config).")

    generated = model.generate(torch.zeros((1, 1), dtype=torch.long), max_new_tokens=10)
    print("generated token ids:", generated.tolist())
