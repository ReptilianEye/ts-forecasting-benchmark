"""Compare TPE with pruning against exhaustive grid search on the same discrete domain."""

import argparse
import logging
from math import prod
from pathlib import Path
from time import perf_counter

import numpy as np
import optuna
import pandas as pd
from tune_optuna import fit_candidate

from ts_forecasting_benchmark.data import generate_rolling_windows, load_long_benchmark
from ts_forecasting_benchmark.utils import set_seed

GRID = {"input_size": [96, 192, 336, 512], "learning_rate": [0.0001, 0.001, 0.005]}


def search(method, model, data, frame, seed, args):
    if method == "GridSearch":
        sampler = optuna.samplers.GridSampler(GRID, seed=seed)
        pruner = optuna.pruners.NopPruner()
    else:
        sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=5)
        pruner = optuna.pruners.MedianPruner(
            n_startup_trials=5, n_warmup_steps=2 * args.val_check_steps
        )
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
    history = []
    best_model = None
    best_loss = np.inf
    started = perf_counter()

    def evaluate(trial):
        nonlocal best_loss, best_model
        params = {name: trial.suggest_categorical(name, choices) for name, choices in GRID.items()}
        params.update(
            h=args.horizon,
            max_steps=args.max_steps,
            random_seed=seed,
            batch_size=32,
            windows_batch_size=32,
        )
        if model == "DLinear":
            params["moving_avg_window"] = 25
        else:
            params.update(n_blocks=[1, 1, 1], dropout_prob_theta=0.0)
        nf = fit_candidate(model, params, frame, len(data.val_df), data.freq, args, trial)
        loss = float(nf.models[0].valid_trajectories[-1][1])
        if loss < best_loss:
            best_loss, best_model = loss, nf
        return loss

    def record(study, trial):
        history.append(
            {
                "Model": model,
                "Seed": seed,
                "Method": method,
                "Trial": trial.number + 1,
                "State": trial.state.name,
                **trial.params,
                "Validation_MSE": trial.value
                if trial.state == optuna.trial.TrialState.COMPLETE
                else None,
                "Best_MSE": best_loss if best_model is not None else None,
                "Elapsed_s": perf_counter() - started,
            }
        )

    study.optimize(evaluate, n_trials=prod(map(len, GRID.values())), callbacks=[record])
    if best_model is None:
        raise RuntimeError(f"No completed trial for {model} with {method}")
    return history, best_model, study.best_trial


def test_mse(nf, windows, lookback):
    contexts = []
    actual = []
    for window in windows:
        uid = f"window_{window.window_idx:05d}"
        contexts.append(window.context_df.tail(lookback).assign(unique_id=uid))
        actual.append(window.target_df.assign(unique_id=uid))
    keys = ["unique_id", "ds"]
    prediction = nf.predict(df=pd.concat(contexts, ignore_index=True)).set_index(keys)
    truth = pd.concat(actual, ignore_index=True).set_index(keys)["y"]
    errors = prediction[str(nf.models[0])].reindex(truth.index) - truth
    if not np.isfinite(errors).all():
        raise ValueError("Missing or non-finite test predictions")
    return float((errors**2).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="ETTh1")
    parser.add_argument("--target", default="OT")
    parser.add_argument(
        "--models", nargs="+", choices=["DLinear", "NHITS"], default=["DLinear", "NHITS"]
    )
    parser.add_argument("--horizon", type=int, default=96)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--val-check-steps", type=int, default=25)
    parser.add_argument("--seed", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--accelerator", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("results/metrics/tuning"))
    args = parser.parse_args()
    if min(args.max_steps, args.val_check_steps, args.horizon) <= 0:
        parser.error("Training steps, validation interval and horizon must be positive")
    logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
    data = load_long_benchmark(args.dataset, target_col=args.target, scale=True)
    if (
        len(data.train_df) < max(GRID["input_size"]) + args.horizon
        or len(data.val_df) < args.horizon
    ):
        parser.error("Insufficient training or validation history for the grid")
    frame = pd.concat([data.train_df, data.val_df], ignore_index=True)
    windows = generate_rolling_windows(data, args.horizon, max_context_size=max(GRID["input_size"]))
    trials, summaries = [], []
    for model in dict.fromkeys(args.models):
        for index, seed in enumerate(dict.fromkeys(args.seed)):
            methods = ("GridSearch", "Optuna") if index % 2 == 0 else ("Optuna", "GridSearch")
            for method in methods:
                set_seed(seed)
                history, nf, best = search(method, model, data, frame, seed, args)
                trials.extend(history)
                summaries.append(
                    {
                        "Dataset": args.dataset,
                        "Target": args.target,
                        "Horizon": args.horizon,
                        "Seed": seed,
                        "Steps": args.max_steps,
                        "Model": model,
                        "Method": method,
                        "Best_Trial": best.number + 1,
                        **best.params,
                        "Validation_MSE": best.value,
                        "Test_MSE": test_mse(nf, windows, best.params["input_size"]),
                        "Time_to_best_s": history[best.number]["Elapsed_s"],
                        "Tuning_s": history[-1]["Elapsed_s"],
                        "Pruned": sum(row["State"] == "PRUNED" for row in history),
                    }
                )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(trials).to_csv(args.output_dir / "trials.csv", index=False)
    pd.DataFrame(summaries).to_csv(args.output_dir / "comparison.csv", index=False)


if __name__ == "__main__":
    main()
