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
