# ═══════════════════════════════════════════════════════════════════
# trainer.py — Cognitive Core | Step 3: Training Loop
# ═══════════════════════════════════════════════════════════════════
#
# Teaches the model to predict the next token in a sequence.
# Given "a functor f : c", it learns to predict "→"; given the full
# "a functor f : c →", it learns to predict "d"; and so on.
#
# Loss function: cross-entropy between the predicted distribution and
# the actual next token. Loss = 0 means perfect prediction.
# In practice, loss ~1-2 on real data means the model has learned well.
#
# Data flow per training step:
#   sequence [t0, t1, ..., tN]
#     input  → [t0, t1, ..., tN-1]    (all but last)
#     target → [t1, t2, ..., tN]      (all but first — shifted by 1)
#   model predicts each tI+1 given t0..tI, loss penalizes wrong predictions
# ═══════════════════════════════════════════════════════════════════

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from tokenizer import encode, decode


def prepare_data(corpus: list[str], vocab: dict) -> list[list[int]]:
    # Encode each sentence into a token ID sequence with BOS and EOS
    # BOS = "a new sequence is starting"
    # EOS = "this is the end — stop generating here"
    sequences = []
    for text in corpus:
        ids = encode(text, vocab, add_bos=True, add_eos=True)
        if len(ids) >= 2:   # need at least 2 tokens to form an (input, target) pair
            sequences.append(ids)

    total_tokens = sum(len(s) for s in sequences)
    print(f"Training sequences : {len(sequences)}")
    print(f"Total tokens       : {total_tokens}")
    print(f"Avg sequence length: {total_tokens / len(sequences):.1f} tokens")
    return sequences


def train(model, sequences: list[list[int]], config: dict,
          epochs: int = 100, lr: float = 3e-4) -> None:

    # AdamW = Adam optimizer with weight decay
    # weight_decay=0.01 adds a small penalty for large weights (prevents overfitting)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    model.train()   # enables dropout during training

    print(f"\nTraining for {epochs} epochs (lr={lr})...")

    for epoch in range(epochs):
        total_loss = 0.0

        for seq in sequences:
            # input  = every token except the last  → what the model sees
            # target = every token except the first → what the model must predict
            x = torch.tensor([seq[:-1]])   # shape: (1, T)
            y = torch.tensor([seq[1:]])    # shape: (1, T)

            logits = model(x)              # shape: (1, T, vocab_size)

            # cross_entropy expects (N, vocab_size) vs (N,)
            # view(-1) flattens the batch × sequence dimensions together
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                y.view(-1),
            )

            optimizer.zero_grad()   # clear gradients from the previous step
            loss.backward()         # compute new gradients via backpropagation

            # Gradient clipping: if gradient norm > 1.0, scale it down
            # Prevents the "exploding gradient" problem in deep networks
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()        # move each weight in the direction that reduces loss
            total_loss += loss.item()

        avg_loss = total_loss / len(sequences)

        # Print every 10 epochs to keep output readable
        if epoch == 0 or (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1:4d}/{epochs}  loss: {avg_loss:.4f}")


def generate(model, vocab: dict, prompt: str,
             max_new_tokens: int = 20, temperature: float = 0.8,
             return_new_only: bool = False) -> str:
    # temperature < 1.0 → sharper distribution, more focused output
    # temperature > 1.0 → flatter distribution, more random output
    # temperature = 0.0 → greedy: always pick the single highest-probability token
    # return_new_only=True → return only generated tokens, not the prompt

    model.eval()   # disables dropout during generation
    token_ids = encode(prompt, vocab, add_bos=True)
    prompt_len = len(token_ids)              # remember where the prompt ends
    context_len = model.pos_emb.num_embeddings   # max tokens the model supports

    with torch.no_grad():
        for _ in range(max_new_tokens):
            ids_in = token_ids[-context_len:]           # trim to context window
            x      = torch.tensor([ids_in])
            logits = model(x)                           # (1, T, vocab_size)
            next_logits = logits[0, -1, :]              # predictions at the last position

            if temperature == 0.0:
                next_id = next_logits.argmax().item()   # greedy pick
            else:
                probs   = F.softmax(next_logits / temperature, dim=-1)
                next_id = torch.multinomial(probs, 1).item()   # sample

            if next_id == vocab["<EOS>"]:
                break
            token_ids.append(next_id)

    if return_new_only:
        return decode(token_ids[prompt_len:], vocab)   # only tokens added after the prompt
    return decode(token_ids[1:], vocab)   # skip BOS, return full sequence
