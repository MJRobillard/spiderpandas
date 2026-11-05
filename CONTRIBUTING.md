# Contributing to spiderpandas

Thank you for considering a contribution. Bug reports, documentation fixes,
benchmarks and new query strategies are all welcome.

## Ground rules

- Be respectful; this project follows the [Code of Conduct](CODE_OF_CONDUCT.md).
- For anything larger than a small fix, open an issue first so the approach
  can be agreed on before you invest time in it.
- Report security problems privately, as described in [SECURITY.md](SECURITY.md).

## Development setup

spiderpandas uses [uv](https://docs.astral.sh/uv/) for environments.

```bash
git clone https://github.com/MJRobillard/spiderpandas
cd spiderpandas
uv sync --extra fast         # .venv with runtime, dev and numba dependencies
uv run pre-commit install    # lint and format on every commit
```

## Checks

Every pull request must pass the same checks CI runs:

```bash
uv run ruff check .          # lint
uv run ruff format --check . # formatting
uv run mypy                  # strict type checking of src/
uv run pytest --cov --ignore=tests/test_random_graph_speed.py  # tests, doctests, coverage
```

`tests/test_random_graph_speed.py` is a benchmark that takes minutes at full
size. It skips itself unless the `bench` group is installed.

## The testing contract

`tests/oracle.py` is the executable specification of every query
spiderpandas answers. It is deliberately naive: one traversal per node, no
planner. **Every query strategy must return exactly what the oracle returns**
on the randomly generated graphs in `tests/strategies.py`. A faster strategy
that disagrees with the oracle is a bug, never a tolerance question.

When you add a query or a strategy:

1. Add or extend the oracle function first, with hand-checked examples in
   `tests/test_oracle.py`.
2. Add a property test comparing your implementation against it.
3. If it changes performance, include before/after numbers from
   `benchmarks/` in the pull request.

## Engines

Searches run on interchangeable engines in `src/spiderpandas/_engines/`:
`numpy` (the always-available reference), `numba` (compiled, from the `fast`
extra) and `rust` (experimental and opt-in, available where the separate
`spider_rust` package is installed). Every engine implements the same kernels and must pass the same
oracle tests, which run once per installed engine. When changing a numba
kernel:

- Debug it as plain Python with `NUMBA_DISABLE_JIT=1 uv run pytest tests/test_engines.py`.
- Keep the default single-threaded. Parallel paths are opt-in through
  `compute.threads` (default 1), so benchmarks keep comparing algorithms rather
  than core counts.
- Benchmarks need `uv sync --extra fast --group bench`.

## Style

- Public API follows pandas conventions: results are `Series` or `DataFrame`
  objects indexed by the user's node ids, options are keyword arguments, and
  docstrings use the [numpydoc](https://numpydoc.readthedocs.io/) format with
  an `Examples` section that runs as a doctest.
- Internals work on positional numpy arrays and `scipy.sparse` matrices.
- Formatting and import order are enforced by ruff.

## Commits and pull requests

- Use [Conventional Commits](https://www.conventionalcommits.org/)
  (`feat:`, `fix:`, `docs:`, `perf:`, `test:`, `refactor:`, `chore:`).
- Keep pull requests focused on one change.
- Add a line to the `Unreleased` section of [CHANGELOG.md](CHANGELOG.md) for
  user-visible changes.
