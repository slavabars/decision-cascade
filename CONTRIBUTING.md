# Contributing to decision-cascade

Thanks for taking the time to contribute. This project is a local, typed decision engine; the most useful contributions are reproducible bug reports, domain packs, benchmarks and documentation fixes.

## Before you start

- Read [`SECURITY.md`](SECURITY.md) if the change touches the HTTP API, media handling, packs, authentication or the MCP server.
- For a large feature or a new domain, open an issue first so the contract and the test plan can be agreed on.
- Do not include secrets, tokens, private data or `state` values in issues, logs or test fixtures.

## Development setup

Python 3.11+ is required.

```bash
python3 -m venv .venv
. .venv/bin/activate
uv pip install --python .venv/bin/python -r requirements.txt
```

`requirements.txt` is the full development environment. The package itself installs only `requirements-runtime.txt`; training and test dependencies are available through the `train` and `dev` extras.

## Checks

Run the same gate as CI before opening a pull request:

```bash
.venv/bin/python -m ruff check src api eval training tests examples scripts
.venv/bin/python -m pytest -q
.venv/bin/python -m pytest --cov=src --cov=api -q
shellcheck -x $(git ls-files '*.sh')
.venv/bin/python -m pytest tests/test_repo_hygiene.py -q
git diff --check
```

GPU tests are expected when a change touches `DECISION_DEVICE`, CUDA/MPS, tensor placement, latency, memory or the GPU path:

```bash
.venv/bin/python -m pytest -m gpu
```

Model tests require a real encoder and weights:

```bash
DECISION_RUN_MODEL_TESTS=1 .venv/bin/python -m pytest -m model
```

## Style

- Keep the diff minimal and follow the existing structure and naming.
- Do not run a repository-wide formatter; format only the lines you change.
- Comments and documentation are in Russian by default. The English README and `docs/en/` are the English surface; keep both sides in sync when behaviour changes.
- `README.md` and `README.ru.md` are **full, equal descriptions**, not a short English summary and a long Russian original. Update both in the same PR; `tests/test_docs.py` enforces section coverage and README TOC anchors.
- Public documentation must not contain release instructions, publishing steps, roadmap notes or agent instructions; those live outside the public repository.
- README links and images must be absolute URLs; PyPI renders the README outside the repository.

## Commits

Use Conventional Commits with a Russian description, for example:

```text
fix(api): не логировать state при ошибке валидации
feat(cascade): добавить порог для conformal-политики
docs: описать сравнение с Jev и открытыми движками
```

## Security

Do not open a public issue for a vulnerability. Use the private channel described in [`SECURITY.md`](SECURITY.md).

## Code of conduct

By participating you agree to follow [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).
