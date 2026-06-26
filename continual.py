# ═══════════════════════════════════════════════════════════════════
# continual.py — Cognitive Core | Step 4: Continual Learning
# ═══════════════════════════════════════════════════════════════════
#
# Problem: when a neural network learns new information, it tends to
# overwrite weights used for old knowledge — called "catastrophic
# forgetting." A model trained on topic B forgets topic A.
#
# Two complementary solutions used here:
#
#   1. EWC — Elastic Weight Consolidation
#      After each training phase, measure how important each weight
#      was to that task (via Fisher Information). When learning the
#      next task, add a penalty that resists changing high-importance
#      weights. Think: "don't touch what's working."
#
#      EWC loss = task_loss + λ/2 · Σ_i F_i · (θ_i − θ*_i)²
#        F_i  = Fisher importance of weight i
#        θ_i  = current value of weight i
#        θ*_i = value of weight i after previous training (the anchor)
#        λ    = how hard we enforce the constraint
#
#   2. Replay Buffer
#      Keep a small pool of old training sequences. When learning new
#      material, mix in replayed old sequences so the model rehearses.
#      Think: "occasionally review your notes."
#
# Together these let the model accumulate knowledge over time without
# forgetting earlier training — true continual learning.
# ═══════════════════════════════════════════════════════════════════

import random
import torch
import torch.nn.functional as F
from torch.optim import AdamW


def compute_fisher(model, sequences: list[list[int]]) -> dict:
    # Fisher diagonal: for each weight, how much does the loss change
    # when we perturb it? Computed as average squared gradient.
    # High value → weight is load-bearing for this corpus → protect it.
    model.eval()
    fisher = {n: torch.zeros_like(p)
              for n, p in model.named_parameters() if p.requires_grad}

    for seq in sequences:
        x = torch.tensor([seq[:-1]])
        y = torch.tensor([seq[1:]])

        model.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        loss.backward()

        for n, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                fisher[n] += p.grad.detach() ** 2   # squared gradient per weight

    for n in fisher:
        fisher[n] /= len(sequences)   # normalize to get the average

    print(f"Fisher computed over {len(sequences)} sequences.")
    return fisher


def capture_params(model) -> dict:
    # Snapshot current weights — this becomes the anchor θ* for EWC.
    # .clone() is critical: without it we'd just store a reference that
    # changes as training continues.
    return {n: p.data.clone() for n, p in model.named_parameters() if p.requires_grad}


def ewc_penalty(model, fisher: dict, old_params: dict, lam: float) -> torch.Tensor:
    # λ/2 · Σ_i F_i · (θ_i - θ*_i)²
    # This term is added to the task loss during new training.
    # Weights with high Fisher importance are penalized heavily for drifting.
    penalty = torch.tensor(0.0)
    for n, p in model.named_parameters():
        if n in fisher:
            penalty += (fisher[n] * (p - old_params[n]) ** 2).sum()
    return (lam / 2.0) * penalty


# ── REPLAY BUFFER ─────────────────────────────────────────────────────
# A fixed-size pool of past training sequences stored as plain lists.
# Uses reservoir sampling to stay statistically representative when full.

def make_buffer(max_size: int = 200) -> dict:
    return {"sequences": [], "max_size": max_size}


def buffer_add(buffer: dict, sequences: list[list[int]]) -> None:
    for seq in sequences:
        if len(buffer["sequences"]) < buffer["max_size"]:
            buffer["sequences"].append(seq)
        else:
            # Randomly replace an existing entry — keeps buffer representative
            idx = random.randint(0, buffer["max_size"] - 1)
            buffer["sequences"][idx] = seq


def buffer_sample(buffer: dict, n: int) -> list[list[int]]:
    n = min(n, len(buffer["sequences"]))
    return random.sample(buffer["sequences"], n) if n > 0 else []


# ── CHECKPOINT ────────────────────────────────────────────────────────

def save_checkpoint(model, fisher: dict, old_params: dict,
                    path: str = "checkpoint.pt") -> None:
    # Store everything needed to resume continual learning later:
    # the model weights, the Fisher importances, and the weight anchors.
    torch.save({
        "model"      : model.state_dict(),
        "fisher"     : fisher,
        "old_params" : old_params,
    }, path)
    print(f"Checkpoint saved: {path}")


def load_checkpoint(model, path: str = "checkpoint.pt") -> tuple[dict, dict]:
    ckpt = torch.load(path, weights_only=True)
    model.load_state_dict(ckpt["model"])
    return ckpt["fisher"], ckpt["old_params"]


# ── CONTINUAL TRAINING LOOP ───────────────────────────────────────────

def train_continual(model, new_sequences: list[list[int]],
                    fisher: dict, old_params: dict,
                    buffer: dict, config: dict,
                    epochs: int = 50, lr: float = 1e-4, lam: float = 500) -> None:

    # Lower lr than initial training: we want cautious updates so EWC
    # has a chance to do its job before weights drift too far.
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    use_ewc   = fisher is not None and len(fisher) > 0

    print(f"Continual training: {len(new_sequences)} new  +  "
          f"{len(buffer['sequences'])} replay  "
          f"(EWC λ={lam if use_ewc else 'off'}, lr={lr})")

    model.train()

    for epoch in range(epochs):
        # Equal mix of new sequences and replayed old ones
        replay   = buffer_sample(buffer, n=len(new_sequences))
        combined = new_sequences + replay
        random.shuffle(combined)

        total_task = 0.0
        total_ewc  = 0.0

        for seq in combined:
            x = torch.tensor([seq[:-1]])
            y = torch.tensor([seq[1:]])

            logits    = model(x)
            task_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))

            # EWC term: pulls weights back toward the old anchor
            ewc_loss  = ewc_penalty(model, fisher, old_params, lam) if use_ewc \
                        else torch.tensor(0.0)

            loss = task_loss + ewc_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_task += task_loss.item()
            total_ewc  += ewc_loss.item()

        n = len(combined)
        if epoch == 0 or (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1:4d}/{epochs}  "
                  f"task: {total_task/n:.4f}  "
                  f"ewc: {total_ewc/n:.4f}")


# ── ONLINE CORRECTION ─────────────────────────────────────────────────

def learn_from_correction(model, vocab, prompt: str, correction: str,
                           fisher: dict, old_params: dict, buffer: dict,
                           steps: int = 30, lr: float = 5e-4, lam: float = 500) -> None:
    # Online learning from a single (prompt, correction) pair.
    # Trains directly on the pair with EWC protection — fast enough to use
    # interactively after each bad agent answer, without touching the full buffer.
    # Higher lr than continual training because we want this specific correction
    # to actually stick, but EWC prevents it from overwriting general CT knowledge.
    from tokenizer import encode

    full_text = prompt.strip() + " " + correction.strip()
    ids = encode(full_text, vocab, add_bos=True, add_eos=True)
    if len(ids) < 2:
        print("  Correction too short — skipping.")
        return

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    use_ewc   = fisher is not None and len(fisher) > 0
    model.train()

    x = torch.tensor([ids[:-1]])
    y = torch.tensor([ids[1:]])

    task_loss = torch.tensor(0.0)
    for _ in range(steps):
        logits    = model(x)
        task_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        ewc_loss  = ewc_penalty(model, fisher, old_params, lam) if use_ewc \
                    else torch.tensor(0.0)

        optimizer.zero_grad()
        (task_loss + ewc_loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    # Add corrected pair to replay buffer so future training reinforces it
    buffer_add(buffer, [ids])
    print(f"  Learned correction ({steps} steps, final loss: {task_loss.item():.4f})")
