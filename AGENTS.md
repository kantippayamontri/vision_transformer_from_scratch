# AGENTS.md

## Repo Facts
- Python project managed by `uv`; lockfile is `uv.lock` and `.python-version` pins Python `3.13`.
- Python `3.14` would not have worked because current PyTorch CUDA wheels (`cp313`/`cp313t`) cap at `3.13`; keep pinned at `3.13` until PyTorch ships `cp314` wheels.
- Current runnable entrypoint is `main.py` -> `main()`.
- Declared deps are `matplotlib`, `numpy`, `torch`, and `torchvision`; check GPU availability at runtime with `torch.cuda.is_available()`.
- `README.md` is concept notes for a ViT encoder/classification pipeline, not setup docs.
- `model.py` currently contains an incomplete `PatchEmbedding` module and is not imported by `main.py` yet.
- No test, lint, typecheck, formatter, or CI config exists yet; do not invent commands.

## Commands
- Run app: `uv run python main.py`
- Sync environment from lockfile: `uv sync --locked`
- Add packages: `uv add <pkg>`
- If dependencies change in `pyproject.toml`, update `uv.lock` with `uv lock`.

## Working Notes
- `main.py` downloads CIFAR10 into `data/` when run; `data/` is gitignored.
- Keep instructions and docs concise; repo is intentionally small right now.
- Ignore `.venv/`; it is gitignored local environment state.

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

When the user types `/graphify`, use the installed graphify skill or instructions before doing anything else.

Rules:
- For codebase questions, first run `graphify query "<question>"` when graphify-out/graph.json exists. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- Dirty graphify-out/ files are expected after hooks or incremental updates; dirty graph files are not a reason to skip graphify. Only skip graphify if the task is about stale or incorrect graph output, or the user explicitly says not to use it.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
