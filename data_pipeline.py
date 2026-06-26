# ═══════════════════════════════════════════════════════════════════
# data_pipeline.py — Cognitive Core | Data Pipeline
# ═══════════════════════════════════════════════════════════════════
#
# Fetches Category Theory paper abstracts from arXiv, cleans them,
# and saves them to corpus.txt for training.
#
# arXiv provides a free search API (no auth needed) returning Atom XML.
# We hit it once, save the result, and load from disk on every run after.
#
# Cleaning: arXiv abstracts contain light LaTeX (inline math, \cite, etc.)
# We map common LaTeX commands to Unicode CT symbols where possible,
# strip the rest, and normalize whitespace.
# ═══════════════════════════════════════════════════════════════════

import re
import time
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path


# Map LaTeX math commands → Unicode symbols already in our CT_SYMBOLS list
# Applied before any other cleaning so the tokenizer recognizes them
LATEX_MAP = {
    r"\to"              : "→",
    r"\rightarrow"      : "→",
    r"\leftarrow"       : "←",
    r"\Rightarrow"      : "⇒",
    r"\Leftarrow"       : "⇐",
    r"\Leftrightarrow"  : "⇔",
    r"\leftrightarrow"  : "↔",
    r"\circ"            : "∘",
    r"\otimes"          : "⊗",
    r"\oplus"           : "⊕",
    r"\times"           : "×",
    r"\cong"            : "≅",
    r"\simeq"           : "≃",
    r"\equiv"           : "≡",
    r"\neq"             : "≠",
    r"\in"              : "∈",
    r"\notin"           : "∉",
    r"\subset"          : "⊂",
    r"\subseteq"        : "⊆",
    r"\forall"          : "∀",
    r"\exists"          : "∃",
    r"\emptyset"        : "∅",
    r"\varnothing"      : "∅",
    r"\dashv"           : "⊣",
    r"\Hom"             : "Hom",
    r"\hom"             : "Hom",
    r"\id"              : "id",
}


def clean_text(text: str) -> str:
    # 1. Apply LaTeX → Unicode/plain mappings first (order matters)
    for latex, sym in LATEX_MAP.items():
        text = text.replace(latex, sym)

    # 2. Strip display math environments \begin{...}...\end{...}
    text = re.sub(r"\\begin\{[^}]+\}.*?\\end\{[^}]+\}", " ", text, flags=re.DOTALL)

    # 3. \mathcal{C} → C,  \mathbb{Z} → Z,  \mathbf{x} → x,  etc.
    text = re.sub(r"\\math(?:cal|bb|bf|rm|it|sf)\{([^}]{1,12})\}", r"\1", text)

    # 4. \operatorname{Hom} → Hom
    text = re.sub(r"\\operatorname\*?\{([^}]{1,20})\}", r"\1", text)

    # 5. \emph{word} → word,  \textbf{word} → word,  etc.
    text = re.sub(r"\\(?:emph|textbf|textit|texttt|text)\{([^}]+)\}", r"\1", text)

    # 6. Remove \cite{...}, \ref{...}, \label{...}, \eqref{...}
    text = re.sub(r"\\(?:cite|ref|label|eqref)\{[^}]*\}", "", text)

    # 7. Strip $...$ and $$...$$ delimiters but keep the math content
    text = re.sub(r"\$\$(.+?)\$\$", r" \1 ", text, flags=re.DOTALL)
    text = re.sub(r"\$(.+?)\$", r" \1 ", text)

    # 8. Remaining \command → command (e.g. \infty → infty, \alpha → alpha)
    #    Better to keep the word than silently drop it
    text = re.sub(r"\\([a-zA-Z]+)", r"\1", text)

    # 9. Remove LaTeX grouping braces
    text = re.sub(r"[{}]", "", text)

    # 10. Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def fetch_abstracts(max_results: int = 500,
                    category: str = "math.CT") -> list[str]:
    # arXiv search API — free, no key, returns Atom XML
    # Each entry has <title> and <summary> (abstract)
    # We combine them: "Title. Abstract text."
    params = urllib.parse.urlencode({
        "search_query" : f"cat:{category}",
        "start"        : 0,
        "max_results"  : max_results,
        "sortBy"       : "submittedDate",
        "sortOrder"    : "descending",
    })
    url = f"http://export.arxiv.org/api/query?{params}"

    print(f"Fetching up to {max_results} abstracts from arXiv ({category})...")
    print(f"  URL: {url[:80]}...")

    with urllib.request.urlopen(url, timeout=60) as resp:
        xml_data = resp.read()

    root = ET.fromstring(xml_data)
    ns   = {"atom": "http://www.w3.org/2005/Atom"}

    texts = []
    for entry in root.findall("atom:entry", ns):
        title_el   = entry.find("atom:title", ns)
        summary_el = entry.find("atom:summary", ns)

        parts = []
        if title_el is not None and title_el.text:
            parts.append(clean_text(title_el.text.strip()))
        if summary_el is not None and summary_el.text:
            parts.append(clean_text(summary_el.text.strip().replace("\n", " ")))

        text = " ".join(parts)
        if len(text) > 50:   # skip empty or near-empty entries
            texts.append(text)

    print(f"Fetched {len(texts)} abstracts.")
    return texts


def save_corpus(texts: list[str], path: str = "corpus.txt") -> None:
    # One text per line — simple format, easy to extend with more sources later
    Path(path).write_text("\n".join(texts), encoding="utf-8")
    total_words = sum(len(t.split()) for t in texts)
    print(f"Corpus saved: {len(texts)} texts, ~{total_words:,} words → {path}")


def load_corpus(path: str = "corpus.txt") -> list[str]:
    return Path(path).read_text(encoding="utf-8").splitlines()
