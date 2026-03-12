# Monopoly AI Reborn

Headless Monopoly rules engine, PettingZoo multi-agent environment, scripted baselines, and self-play training utilities.

## Quick start

Use `uv` for local setup. Do not train on native Windows; use WSL2, Linux, Colab, or a VPS for the RL stack.

1. Create or enter a Linux/WSL shell with Python 3.10+ available.
2. Sync dependencies:

```bash
uv sync --extra dev
```

3. Run the test suite:

```bash
uv run pytest
```

4. Run a scripted tournament:

```bash
uv run eval-tournament --games 10
```

## CLI entrypoints

- `uv run train-selfplay --steps 25000 --output-dir artifacts`
- `uv run eval-tournament --games 20`
- `uv run replay-game --seed 7 --left value --right greedy`

## Colab

- Colab notebook: [notebooks/monopoly_ai_colab.ipynb](C:/Users/keeth/PycharmProjects/MonopolyAIreborn/notebooks/monopoly_ai_colab.ipynb)
- Repository: `https://github.com/keethesh/MonopolyAI.git`
- In Colab, switch to a GPU runtime first, clone the repo, run `uv sync --extra dev`, verify CUDA, then use the included cells for tests, replay, tournament runs, a short smoke run, and a longer GPU training run.

## Notes

- The pure rules engine and tests work without the full RL runtime.
- `pettingzoo` and `tianshou` are expected in the Linux/WSL training environment, not on this native Windows box.
