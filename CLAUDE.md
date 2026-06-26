#Project Overview

- **Purpose**: Building a very optimized local AI that can become expert in a specific field and capable of true continual learning. 
- **Tech stack**: Python 3.14.5


- **Command Limit**: Never execute multi-line bash loops, test coverage suites, or system installation commands without asking for my confirmation first.
- **Verbal Explanations**: Be clear and concise when explaining the code modifications you make. Instead, add python #comments in the code explaining the modifications you are making.
- **Efficient Code Testing**: You can test the code implementations you make but in a credit efficient way. NEVER use heavy background execution loops or inline multiline bash tests (`python -c "..."`) to verify code without permission.


## Coding style
- **Code Simplicity**: Write the simplest, most direct code possible to achieve the goal. Do not make classes.


##Communication
- **Clarity**: In our chat, if you don't understand something in my prompt or have a doubt, don't hesitate to ask me.


## Environment
- Run scripts with `venv/bin/python` (PyTorch lives in the venv). In VSCode: select `./venv/bin/python` as the interpreter via `Ctrl+Shift+P → Python: Select Interpreter`.

## File(s)

1. **CC.py** — main orchestrator; imports all modules and runs the full pipeline.
0. **data_pipeline.py** — Step 0: fetches arXiv math.CT abstracts, strips LaTeX, saves `corpus.txt`. `fetch_abstracts`, `clean_text`, `save_corpus`, `load_corpus`.
2. **tokenizer.py** — Step 1: converts text ↔ integer IDs. Domain-specific vocab for English + category theory symbols.
3. **transformer.py** — Step 2: GPT-style transformer (3.3M params, 12.6 MB). 4 layers, d_model=256, 4 heads. Config dict at top of file.
4. **trainer.py** — Step 3: training loop. `prepare_data` encodes corpus, `train` runs backprop with AdamW, `generate` samples text from a prompt.
5. **continual.py** — Step 4: continual learning. Fisher Information + EWC penalty + replay buffer + `train_continual`. Checkpoint: `checkpoint.pt`.
6. **knowledge_graph.py** — Step 5: explicit CT ontology as (src, rel, dst) triples. `seed_ct_graph`, `add_node/edge`, `query_node`, `query_by_rel`, `neighbors`. Saved to `knowledge_graph.json`.
