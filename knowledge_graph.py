# ═══════════════════════════════════════════════════════════════════
# knowledge_graph.py — Cognitive Core | Step 5: Knowledge Graph
# ═══════════════════════════════════════════════════════════════════
#
# The transformer holds implicit knowledge in its weights — statistical
# patterns learned from text. The knowledge graph holds explicit facts
# as structured triples: (source, relation, destination).
#
# Example triples:
#   ("functor",  "maps",         "category")
#   ("monad",    "is_a",         "functor")
#   ("limit",    "dual_of",      "colimit")
#   ("functor",  "preserves",    "composition")
#
# Graph structure (plain dict — no classes):
# {
#   "nodes": {
#     "functor": {"type": "concept", "desc": "A map between categories..."},
#     ...
#   },
#   "edges": [
#     {"src": "functor", "rel": "maps", "dst": "category"},
#     ...
#   ]
# }
#
# In Step 6 (agent), both systems cooperate:
#   query → graph lookup (hard facts) + transformer (reasoning/language)
# ═══════════════════════════════════════════════════════════════════

import json
from pathlib import Path


def make_graph() -> dict:
    return {"nodes": {}, "edges": []}


def add_node(graph: dict, name: str,
             node_type: str = "concept", desc: str = "") -> None:
    graph["nodes"][name] = {"type": node_type, "desc": desc}


def add_edge(graph: dict, src: str, rel: str, dst: str) -> None:
    graph["edges"].append({"src": src, "rel": rel, "dst": dst})


def query_node(graph: dict, name: str) -> dict | None:
    if name not in graph["nodes"]:
        return None
    node = dict(graph["nodes"][name])
    # Collect all edges where this concept appears as source or destination
    node["edges_out"] = [e for e in graph["edges"] if e["src"] == name]
    node["edges_in"]  = [e for e in graph["edges"] if e["dst"] == name]
    return node


def neighbors(graph: dict, name: str) -> list[str]:
    # All concepts directly connected to this one (undirected)
    result = set()
    for e in graph["edges"]:
        if e["src"] == name:
            result.add(e["dst"])
        elif e["dst"] == name:
            result.add(e["src"])
    return sorted(result)


def query_by_rel(graph: dict, rel: str) -> list[tuple[str, str]]:
    # Return all (src, dst) pairs for a given relation type
    return [(e["src"], e["dst"]) for e in graph["edges"] if e["rel"] == rel]


def save_graph(graph: dict, path: str = "knowledge_graph.json") -> None:
    Path(path).write_text(json.dumps(graph, indent=2, ensure_ascii=False))
    n_nodes = len(graph["nodes"])
    n_edges = len(graph["edges"])
    print(f"Graph saved: {n_nodes} nodes, {n_edges} edges → {path}")


def load_graph(path: str = "knowledge_graph.json") -> dict:
    return json.loads(Path(path).read_text())


# ── SEED GRAPH ────────────────────────────────────────────────────────
# Hand-crafted core CT ontology. This is the starting point.
# Later, the agent will extend it by extracting facts from the corpus
# and from its own generated answers.

def seed_ct_graph() -> dict:
    graph = make_graph()

    # ── NODES: core concepts ─────────────────────────────────────────
    add_node(graph, "category", "concept",
             "A collection of objects and morphisms with associative composition and identity laws.")
    add_node(graph, "object", "concept",
             "A constituent of a category; the 'things' that morphisms connect.")
    add_node(graph, "morphism", "concept",
             "A structure-preserving arrow between two objects in a category.")
    add_node(graph, "functor", "concept",
             "A map between categories that preserves objects, morphisms, composition, and identity.")
    add_node(graph, "natural_transformation", "concept",
             "A family of morphisms η_X : F(X) → G(X) that coherently relates two functors F and G.")
    add_node(graph, "natural_isomorphism", "concept",
             "A natural transformation whose every component morphism is an isomorphism.")
    add_node(graph, "adjunction", "concept",
             "A pair F ⊣ G of functors with a natural bijection Hom(F(A),B) ≅ Hom(A,G(B)).")
    add_node(graph, "monad", "concept",
             "An endofunctor T : C → C with unit η : Id ⇒ T and multiplication μ : T∘T ⇒ T.")
    add_node(graph, "limit", "concept",
             "A universal cone over a diagram; generalizes products, equalizers, pullbacks.")
    add_node(graph, "colimit", "concept",
             "The dual of a limit; a universal cocone under a diagram.")
    add_node(graph, "equivalence", "concept",
             "Functors F,G with G∘F ≅ Id_C and F∘G ≅ Id_D; the correct notion of 'sameness' for categories.")

    # ── NODES: structural properties ────────────────────────────────
    add_node(graph, "composition", "property",
             "The operation ∘ combining f:A→B and g:B→C into g∘f:A→C.")
    add_node(graph, "identity", "property",
             "The morphism id_X : X → X that acts as a unit for composition on both sides.")
    add_node(graph, "associativity", "property",
             "h∘(g∘f) = (h∘g)∘f for all composable morphisms — required by category axioms.")
    add_node(graph, "universal_property", "property",
             "A characterization of an object by the morphisms into or out of it, unique up to isomorphism.")

    # ── EDGES ─────────────────────────────────────────────────────────

    # Category structure
    add_edge(graph, "category",              "consists_of", "object")
    add_edge(graph, "category",              "consists_of", "morphism")
    add_edge(graph, "morphism",              "satisfies",   "associativity")
    add_edge(graph, "morphism",              "has",         "identity")

    # Functor
    add_edge(graph, "functor",               "maps",        "category")
    add_edge(graph, "functor",               "preserves",   "composition")
    add_edge(graph, "functor",               "preserves",   "identity")

    # Natural transformation
    add_edge(graph, "natural_transformation","relates",     "functor")
    add_edge(graph, "natural_isomorphism",   "is_a",        "natural_transformation")

    # Adjunction & monad
    add_edge(graph, "adjunction",            "involves",    "functor")
    add_edge(graph, "monad",                 "is_a",        "functor")
    add_edge(graph, "monad",                 "has",         "natural_transformation")
    add_edge(graph, "adjunction",            "induces",     "monad")

    # Limits & colimits
    add_edge(graph, "limit",                 "dual_of",     "colimit")
    add_edge(graph, "limit",                 "defined_by",  "universal_property")
    add_edge(graph, "colimit",               "defined_by",  "universal_property")

    # Equivalence
    add_edge(graph, "equivalence",           "involves",    "functor")
    add_edge(graph, "equivalence",           "requires",    "natural_isomorphism")

    return graph
