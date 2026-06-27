# AGENTS.md

## Repo Facts
- Python project managed by `uv`; lockfile is `uv.lock` and `.python-version` pins Python `3.13`.
- Python `3.14` would not have worked because current PyTorch CUDA wheels (`cp313`/`cp313t`) cap at `3.13`; keep pinned at `3.13` until PyTorch ships `cp314` wheels.
- Current source surface is `main.py`; entrypoint is `main()`.
- Dependency: `torch` (with CUDA 12.4 support). Check GPU availability at runtime with `torch.cuda.is_available()`.
- `README.md` is concept notes for a ViT encoder/classification pipeline, not setup docs.
- No test, lint, typecheck, formatter, or CI config exists yet; do not invent commands.

## Commands
- Run app: `uv run python main.py`
- Sync environment from lockfile: `uv sync --locked`
- Add packages (uv persists index only with `--default-index`): `uv add <pkg> --index-url https://download.pytorch.org/whl/cu124`
- If dependencies change in `pyproject.toml`, update `uv.lock` with `uv lock`.

## Working Notes
- Keep instructions and docs concise; repo is intentionally small right now.
- Ignore `.venv/`; it is gitignored local environment state.
