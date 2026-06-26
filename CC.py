# ═══════════════════════════════════════════════════════════════════
# CC.py — Cognitive Core | Category Theory Specialist
# ═══════════════════════════════════════════════════════════════════
#
# Build order:
#   [0] data_pipeline.py    — fetch & clean real CT text
#   [1] tokenizer.py        — text ↔ integer IDs
#   [2] transformer.py      — neural network architecture
#   [3] trainer.py          — training loop
#   [4] continual.py        — continual learning
#   [5] knowledge_graph.py  — structured concept storage
#   [6] agent.py            — query → graph + transformer → answer  ← just built
# ═══════════════════════════════════════════════════════════════════

import os
import torch
from tokenizer import build_vocab, encode, decode, save_vocab, load_vocab
from transformer import CognitiveCoreModel, CONFIG
from trainer import prepare_data, train, generate
from continual import (compute_fisher, capture_params, make_buffer,
                       buffer_add, save_checkpoint, load_checkpoint,
                       train_continual, learn_from_correction)
from data_pipeline import fetch_abstracts, save_corpus, load_corpus
from knowledge_graph import (seed_ct_graph, add_node, add_edge,
                              query_node, query_by_rel, neighbors,
                              save_graph, load_graph)
from agent import answer, print_answer

torch.set_num_threads(3)   # 2 cores only — slow but cool; safe for long runs

# ── SAMPLE CORPUS ───────────────────────────────────────────────────
# Kept as a fallback only — the real corpus is fetched in Step 0.
SAMPLE_CORPUS = [
    "A functor F : C → D maps objects and morphisms between categories.",
    "A natural transformation η : F ⇒ G assigns to each object X a morphism ηX : F(X) → G(X).",
    "The composition of morphisms f ∘ g must be associative.",
    "An adjunction F ⊣ G means Hom(F(A), B) ≅ Hom(A, G(B)).",
    "A monad on C is a functor T : C → C with natural transformations η : Id ⇒ T and μ : T ∘ T ⇒ T.",
    "A category C consists of objects ob(C) and morphisms Arr(C).",
    "The identity morphism id : X → X exists for every object X.",
    "Two functors are naturally isomorphic if a natural isomorphism exists between them.",
    "Limits and colimits are defined via universal properties.",
    "An equivalence of categories requires G ∘ F ≅ Id and F ∘ G ≅ Id.",
]

if __name__ == "__main__":

    # ── STEP 0: DATA PIPELINE ────────────────────────────────────────
    print("─── Step 0: Data Pipeline ───")
    # First run: fetches from arXiv and saves corpus.txt (~30s, requires internet)
    # Every run after: loads from corpus.txt instantly
    try:
        corpus = load_corpus()
        total_words = sum(len(t.split()) for t in corpus)
        print(f"Corpus loaded: {len(corpus)} texts, ~{total_words:,} words (from corpus.txt)")
    except FileNotFoundError:
        corpus = fetch_abstracts(max_results=500)
        save_corpus(corpus)

    # ── STEP 1: VOCABULARY ───────────────────────────────────────────
    print("\n─── Step 1: Tokenizer ───")
    # Load cached vocab if available — rebuilding from 500 texts is slow
    if os.path.exists("vocab.json"):
        vocab = load_vocab()
        print(f"Vocabulary loaded: {len(vocab)} tokens (from vocab.json)")
    else:
        # min_freq=2: token must appear in ≥2 texts to filter noise/author names
        vocab = build_vocab(corpus, min_freq=2)
        print(f"Vocabulary size : {len(vocab)} tokens")
        save_vocab(vocab)

    # ── STEP 2: MODEL ────────────────────────────────────────────────
    print("\n─── Step 2: Transformer ───")
    CONFIG["vocab_size"] = len(vocab)
    model = CognitiveCoreModel(CONFIG)
    n_params = model.count_parameters()
    print(f"Parameters      : {n_params:,}")
    print(f"Model size      : {n_params * 4 / 1024**2:.1f} MB  (float32)")
    print(f"Config          : {CONFIG['n_layers']} layers | "
          f"d_model={CONFIG['d_model']} | "
          f"{CONFIG['n_heads']} heads | "
          f"context={CONFIG['context_len']} tokens")

    # ── STEPS 3 & 4: TRAIN OR LOAD ───────────────────────────────────
    # If a checkpoint exists, load trained weights and skip all training.
    # Delete checkpoint.pt to force a full retrain from scratch.
    if os.path.exists("checkpoint.pt"):
        print("\n─── Checkpoint found — loading trained model ───")
        fisher, old_params = load_checkpoint(model, "checkpoint.pt")
        print("Steps 3 & 4 skipped (already trained).")

        # Reload replay buffer so corrections from past sessions are preserved
        if os.path.exists("buffer.pt"):
            buffer = torch.load("buffer.pt", weights_only=False)
            print(f"Buffer loaded   : {len(buffer['sequences'])} sequences")
        else:
            buffer = make_buffer(max_size=200)

        # Repair Fisher if the buffer is too small (e.g., broken by a prior bad update).
        # Fisher must be computed over the full corpus to properly protect CT knowledge.
        if len(buffer["sequences"]) < 50:
            print("Buffer too small — repairing Fisher over corpus sequences...")
            sequences = prepare_data(corpus, vocab)
            buffer_add(buffer, sequences)
            fisher     = compute_fisher(model, buffer["sequences"])
            old_params = capture_params(model)
            save_checkpoint(model, fisher, old_params)
            torch.save(buffer, "buffer.pt")

    else:
        # ── STEP 3: TRAINING ─────────────────────────────────────────
        print("\n─── Step 3: Training ───")
        sequences = prepare_data(corpus, vocab)
        train(model, sequences, CONFIG, epochs=100, lr=3e-4)

        fisher     = compute_fisher(model, sequences)
        old_params = capture_params(model)
        save_checkpoint(model, fisher, old_params)

        # ── STEP 4: CONTINUAL LEARNING ───────────────────────────────
        print("\n─── Step 4: Continual Learning ───")
        NEW_DATA = [
            "A functor preserves the composition and identity of morphisms.",
            "A topos is a category that behaves like sets.",
            "Kan extensions generalize limits, colimits, and adjunctions.",
        ]
        new_sequences = prepare_data(NEW_DATA, vocab)

        buffer = make_buffer(max_size=200)
        buffer_add(buffer, sequences)

        train_continual(model, new_sequences, fisher, old_params, buffer, CONFIG,
                        epochs=50, lr=1e-4, lam=500)

        combined_sequences = sequences + new_sequences
        new_fisher         = compute_fisher(model, combined_sequences)
        new_old_params     = capture_params(model)
        buffer_add(buffer, new_sequences)
        save_checkpoint(model, new_fisher, new_old_params)
        torch.save(buffer, "buffer.pt")   # persist buffer for future correction sessions

    # ── GENERATION TEST ──────────────────────────────────────────────
    # Always runs — shows current model quality regardless of load vs train
    print("\n─── Generation test (temperature=0.8) ───")
    test_prompts = [
        "a functor",
        "a category c consists of",
        "the composition of morphisms",
    ]
    for prompt in test_prompts:
        output = generate(model, vocab, prompt, max_new_tokens=15, temperature=0.8)
        print(f"  prompt: {prompt!r}")
        print(f"  output: {output!r}")
        print()

    # ── STEP 5: KNOWLEDGE GRAPH ───────────────────────────────────────
    # Always runs — fast dict operations, no computation
    print("\n─── Step 5: Knowledge Graph ───")
    graph = seed_ct_graph()
    save_graph(graph)

    print(f"\nNodes ({len(graph['nodes'])}):")
    for name, info in graph["nodes"].items():
        print(f"  [{info['type']:10s}] {name}")

    print("\nTaxonomy (is_a relations):")
    for src, dst in query_by_rel(graph, "is_a"):
        print(f"  {src} → {dst}")

    print("\nDualities (dual_of relations):")
    for src, dst in query_by_rel(graph, "dual_of"):
        print(f"  {src} ↔ {dst}")

    print("\nQuery: 'functor'")
    node = query_node(graph, "functor")
    print(f"  Description : {node['desc']}")
    print(f"  Outgoing    : {[(e['rel'], e['dst']) for e in node['edges_out']]}")
    print(f"  Incoming    : {[(e['src'], e['rel']) for e in node['edges_in']]}")
    print(f"  Neighbors   : {neighbors(graph, 'functor')}")

    # ── STEP 6: AGENT INTERFACE + CORRECTION LOOP ────────────────────
    # Combines graph retrieval (hard facts) with transformer generation (fluent text).
    # After each answer, you can type a correction — the model trains on it immediately
    # using EWC so it learns without forgetting earlier CT knowledge.
    print("\n─── Step 6: Agent Interface ───")
    print("(After each answer, type a correction or press Enter to skip)\n")

    test_queries = [
        "what is a functor?",
        "how does a monad relate to an adjunction?",
        "what are limits and colimits?",
        "explain natural transformation",
    ]

    corrections_made = 0
    for q in test_queries:
        result = answer(q, model, vocab, graph, max_tokens=30, temperature=0.8)
        print_answer(result)
        fix = input("  Correction (or Enter to skip): ").strip()
        if fix:
            # Use result["prompt"] — the graph-augmented prompt the transformer actually saw.
            # Training on the raw question would create a mismatch since the agent
            # never passes the raw question to the transformer.
            learn_from_correction(model, vocab, result["prompt"], fix, fisher, old_params, buffer, steps=50)
            corrections_made += 1

    # After all corrections: rebuild Fisher over the full corpus so CT knowledge stays protected.
    # Using only the correction sequences for Fisher would weaken protection of the original training.
    if corrections_made > 0:
        print(f"\n{corrections_made} correction(s) applied — updating model...")
        corpus_sequences = prepare_data(corpus, vocab)
        buffer_add(buffer, corpus_sequences)    # repopulate buffer with corpus + corrections
        fisher     = compute_fisher(model, buffer["sequences"])
        old_params = capture_params(model)
        save_checkpoint(model, fisher, old_params)
        torch.save(buffer, "buffer.pt")
        print("Model updated. Run again to see if corrections improved the answers.")



