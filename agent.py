# ═══════════════════════════════════════════════════════════════════
# agent.py — Cognitive Core | Step 6: Agent Interface
# ═══════════════════════════════════════════════════════════════════
#
# Bridges the two knowledge systems:
#   - Knowledge graph : structured facts (explicit, precise)
#   - Transformer     : language generation (implicit, fluent)
#
# Pipeline for each query:
#   1. extract_concepts — find CT terms mentioned in the question
#   2. retrieve_facts   — pull descriptions + edges from the graph
#   3. augment_prompt   — prepend graph facts before the question
#   4. generate         — run the transformer on the augmented prompt
#
# Why augment the prompt with graph facts?
#   The transformer has limited training (20 epochs, ~500 abstracts).
#   Injecting graph facts directly into the input window gives the model
#   accurate context it can "read" before generating — like open-book retrieval.
# ═══════════════════════════════════════════════════════════════════

from knowledge_graph import query_node
from trainer import generate as transformer_generate


def extract_concepts(question: str, graph: dict) -> list[str]:
    # Substring match: "limits" contains "limit", "adjunctions" contains "adjunction"
    # Note: simple substring — "category" also matches "categorical", good enough for now
    q = question.lower()
    found = []
    for name in graph["nodes"]:
        # normalize underscores: "natural_transformation" → "natural transformation"
        readable = name.replace("_", " ")
        if readable in q or name in q:
            found.append(name)
    return found


def retrieve_facts(concepts: list[str], graph: dict, max_edges: int = 2) -> list[str]:
    # Build a short list of plain-text facts for the found concepts.
    # Each fact is either a definition sentence or a "X rel Y" relation.
    facts = []
    for concept in concepts:
        node = query_node(graph, concept)
        if node is None:
            continue
        facts.append(node["desc"])   # one-line definition from the graph
        for edge in node["edges_out"][:max_edges]:
            # "natural transformation relates functor"
            src = concept.replace("_", " ")
            rel = edge["rel"].replace("_", " ")
            dst = edge["dst"].replace("_", " ")
            facts.append(f"{src} {rel} {dst}")
    return facts


def answer(question: str, model, vocab: dict, graph: dict,
           max_tokens: int = 40, temperature: float = 0.8) -> dict:

    # Step 1: which CT concepts does this question mention?
    concepts = extract_concepts(question, graph)

    # Step 2: structured facts for those concepts (from the graph)
    facts = retrieve_facts(concepts, graph, max_edges=2)

    # Step 3: build the prompt.
    # The model was trained on academic prose, not Q&A — it generates better
    # when the prompt ends with a completion-style prefix rather than a question.
    # We use the first graph fact (the definition) as the completion seed,
    # with remaining facts as supporting context before it.
    if facts:
        support   = ". ".join(facts[1:4])          # supporting edges as context
        seed      = facts[0]                        # definition sentence as the start
        prompt    = (support + ". " if support else "") + seed
    else:
        # No known concepts — fall back to continuing the question directly
        prompt = question

    # Step 4: transformer generates fluent continuation from the augmented prompt.
    # return_new_only=True strips the injected context — we only show what the model added.
    generated = transformer_generate(
        model, vocab, prompt,
        max_new_tokens=max_tokens, temperature=temperature,
        return_new_only=True
    )

    return {
        "question" : question,
        "concepts" : concepts,
        "facts"    : facts,
        "prompt"   : prompt,    # the exact string passed to the transformer — needed for corrections
        "answer"   : generated,
    }


def print_answer(result: dict) -> None:
    print(f"\n  Q: {result['question']}")
    if result["concepts"]:
        print(f"  Concepts  : {result['concepts']}")
    if result["facts"]:
        print(f"  Graph facts:")
        for f in result["facts"]:
            print(f"    · {f}")
    print(f"  Answer    : {result['answer']}")
