# ═══════════════════════════════════════════════════════════════════
# transformer.py — Cognitive Core | Step 2: Transformer Architecture
# ═══════════════════════════════════════════════════════════════════
#
# A GPT-style transformer: reads a sequence of token IDs and predicts
# the next token at every position. This is what learns category theory.
#
# Data flow:
#   token IDs → embeddings → N × TransformerBlock → LM head → logits
#
# Note: PyTorch requires nn.Module subclasses for neural networks.
# We use the minimum necessary: 4 small classes, each one concept.
# ═══════════════════════════════════════════════════════════════════

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ── CONFIG ──────────────────────────────────────────────────────────
# All hyperparameters in one place — change these to scale the model
CONFIG = {
    "vocab_size"  : 4000,   # overwritten at runtime with actual vocab size
    "d_model"     : 256,    # every token is represented as a vector of this size
    "n_heads"     : 4,      # attention heads (d_model must be divisible by n_heads)
    "n_layers"    : 4,      # number of transformer blocks stacked on top of each other
    "d_ff"        : 1024,   # feed-forward hidden size (4 × d_model is standard)
    "context_len" : 512,    # max number of tokens the model can see at once
    "dropout"     : 0.1,    # 10% of neurons randomly zeroed during training (regularization)
}


# ── BLOCK 1: CAUSAL SELF-ATTENTION ──────────────────────────────────
#
# This is the core mechanism of the transformer.
# Each token "looks at" all previous tokens to gather context before
# predicting the next one. "Causal" means it cannot peek at future tokens.
#
# Example in category theory:
#   "A functor F : C → ..."
#   When predicting the token after "→", the model attends to
#   "functor", "F", "C", "→" — all the context it has seen so far.
class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout, context_len):
        super().__init__()
        self.n_heads = n_heads
        self.d_head  = d_model // n_heads  # each head processes a slice of d_model

        # Projects input into Query, Key, Value — all at once for efficiency
        # Q: "what am I looking for?"
        # K: "what do I contain?"
        # V: "what do I contribute if attended to?"
        self.qkv      = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout  = dropout

    def forward(self, x):
        B, T, C = x.shape  # batch size, sequence length, d_model

        # Compute Q, K, V and split into (batch, heads, seq, d_head)
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        # F.scaled_dot_product_attention handles:
        #   • scaling by 1/√d_head (prevents vanishing gradients)
        #   • causal masking (is_causal=True blocks future token attention)
        #   • softmax + dropout
        # This is the most efficient implementation available in PyTorch 2.x
        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )

        # Merge heads back and project to d_model
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


# ── BLOCK 2: FEED-FORWARD NETWORK ───────────────────────────────────
#
# After attention collects context from other tokens, the FFN processes
# each token independently. The expansion to d_ff (4× d_model) gives
# the model capacity to store and transform knowledge.
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),               # smooth activation standard in modern transformers
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


# ── BLOCK 3: TRANSFORMER BLOCK ──────────────────────────────────────
#
# One full layer of the transformer. Stacking N of these is the model.
# Each block wraps attention and FFN with:
#   • LayerNorm before each sub-layer (pre-norm: more stable training)
#   • Residual connection: x = x + sublayer(x)
#     Without residuals, gradients vanish in deep networks.
class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout, context_len):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn  = CausalSelfAttention(d_model, n_heads, dropout, context_len)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff    = FeedForward(d_model, d_ff, dropout)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))  # attend to context, add back to x
        x = x + self.ff(self.norm2(x))    # transform, add back to x
        return x


# ── BLOCK 4: FULL MODEL ─────────────────────────────────────────────
#
# Puts everything together:
#   token IDs → embeddings (what) + positional embeddings (where)
#             → N transformer blocks
#             → logits over vocabulary (what comes next?)
class CognitiveCoreModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        V  = cfg["vocab_size"]
        D  = cfg["d_model"]
        CL = cfg["context_len"]

        # Each token ID maps to a learned vector of size d_model
        self.tok_emb = nn.Embedding(V, D)

        # Each position 0..CL-1 also maps to a learned vector
        # Without this, "F → G" and "G → F" look identical to the model
        self.pos_emb = nn.Embedding(CL, D)

        self.drop = nn.Dropout(cfg["dropout"])

        self.blocks = nn.ModuleList([
            TransformerBlock(D, cfg["n_heads"], cfg["d_ff"], cfg["dropout"], CL)
            for _ in range(cfg["n_layers"])
        ])

        self.norm = nn.LayerNorm(D)

        # Projects final d_model vectors → scores over the full vocabulary
        self.lm_head = nn.Linear(D, V, bias=False)

        # Weight tying: lm_head shares weights with tok_emb
        # The embedding learns "what does token X mean as input"
        # The lm_head asks "how likely is token X as output"
        # Tying them saves ~1M parameters and improves training stability
        self.lm_head.weight = self.tok_emb.weight

        # Initialize weights: small random values for stable training start
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        B, T = token_ids.shape
        positions = torch.arange(T, device=token_ids.device)

        # Token meaning + position information combined
        x = self.drop(self.tok_emb(token_ids) + self.pos_emb(positions))

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)
        return self.lm_head(x)  # shape: (B, T, vocab_size)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
