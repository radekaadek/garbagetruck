# Wyniki eksperymentów

Katalog zawiera artefakty generowane przez `train.py`, `evaluate.py`, `plot_results.py`
i `run_experiments.py`. Modele, logi i tabele są śledzone w repozytorium, a checkpointy
pośrednie (`results/checkpoints/`) są wykluczone przez `.gitignore`.

Główne porównanie DQN i PPO:

```bash
cd experiment_1
uv run python run_experiments.py --stage safe
uv run python evaluate.py --size 20 --budget 80 --train-safe --safe-return --algos dqn ppo
```

Protokół: 5 ziaren treningu (0-4) na model, 100 epizodów ewaluacji na model na wspólnych
ziarnach od 10000. Pełna siatka: `uv run python run_experiments.py --stage base`.
