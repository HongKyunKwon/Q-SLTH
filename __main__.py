"""Run the Q-SLTH experiment presets without editing training scripts."""

import argparse
import math
from pathlib import Path
import shlex
import subprocess
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("pipeline", "search", "dense"), nargs="?", default="pipeline",
                        help="pipeline runs search, fixed-mask fine-tuning and circuit export")
    parser.add_argument("--profile", choices=("smoke", "paper", "checkpoint"), default="smoke",
                        help="small CPU run (default), paper hyperparameters or archived settings")
    parser.add_argument("--dataset", choices=("MNIST", "FashionMNIST"), default="MNIST")
    parser.add_argument("--seed", type=int, default=40, help="model seed (data seed is 42)")
    parser.add_argument("--keep", type=float, default=0.5,
                        help="fraction of rotation gates to retain, e.g. 0.25")
    parser.add_argument("--init", choices=("uniform", "normal", "he_normal", "xavier_normal"),
                        default="uniform", help="distribution for frozen rotation angles")
    parser.add_argument("--search-update", choices=("qng_diag", "euclidean"), default="qng_diag")
    parser.add_argument("--ft-update", choices=("euclidean", "qng_diag"), default="euclidean")
    parser.add_argument("--device", help="PyTorch device, e.g. cpu or cuda:0")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, help="directory for this run's outputs")
    parser.add_argument("--dry-run", action="store_true", help="print commands without running them")
    return parser


def command(module, **options):
    result = [sys.executable, "-m", "qslth." + module]
    for key, value in options.items():
        if value is False:
            continue
        result.append("--" + key)
        if value is not True:
            result.append(str(value))
    return result


def finetuning_options(args):
    """Keep the uniform paper protocol separate from archived run variations."""
    epochs = 1 if args.profile == "smoke" else 5
    options = dict(epochs=epochs, patience=5, lr=0.0015, weight_decay=0.0)
    if args.profile != "checkpoint":
        return options
    if args.seed in (40, 41) and args.init != "xavier_normal":
        options.update(lr=0.0005, weight_decay=0.0001)
    if args.seed == 42:
        if args.dataset == "FashionMNIST" or args.init != "uniform":
            options.update(weight_decay=0.0001)
        elif args.keep == 0.5:
            # The exported 50% MNIST ticket matches the 15-epoch source weights.
            options.update(epochs=15, patience=10, lr=0.0005, weight_decay=0.0001)
    return options


def plan(args):
    """Return the run directory and commands. No model imports or I/O are needed."""
    small = args.profile == "smoke"
    archived = args.profile == "checkpoint"
    layers = 2 if small else 128
    batch = 8 if small else 512
    device = args.device or ("cpu" if small else "auto")
    name = "dense" if args.task == "dense" else (
        f"keep{args.keep:g}-{args.init}-{args.search_update}-{args.ft_update}"
    )
    out = args.out or Path("runs", args.profile, args.dataset, f"seed{args.seed}", name)
    shared = dict(
        data_root=args.data_root, feature_cache_dir=Path("feature_cache"),
        train_per_class=2 if small else 0, test_per_class=1 if small else 0,
        val_ratio=0.1666666667, amplitude_transform="sqrt", batch_size=batch,
        data_seed=42, model_seed=args.seed, seed=args.seed, torch_device=device,
        torch_threads=2 if small else 0, reject_lambda=0.0,
    )
    circuit = dict(
        dataset=args.dataset, n_qubits=10, n_layers=layers, entangler="CNOT",
        simulator="default.qubit", diff_method="backprop", readout_mode="qubit_marginal",
    )
    if args.task == "dense":
        fashion_archive = archived and args.dataset == "FashionMNIST"
        mnist_42 = archived and args.dataset == "MNIST" and args.seed == 42
        return out, [command(
            "dense", **shared, **circuit, epochs=1 if small else (15 if mnist_42 else 20),
            init_range=0.1 if archived and not mnist_42 else 0.175,
            lr=0.002 if fashion_archive else 0.0015,
            optimizer="adam" if fashion_archive else "adamw",
            scheduler="none" if fashion_archive or mnist_42 else "cosine",
            weight_decay=0.0 if fashion_archive or mnist_42 else 0.0001,
            save_best_path=out / "dense.pt",
        )]

    total = layers * 10 * 3
    kept = round(total * args.keep)
    if not 0 < kept < total:
        raise ValueError(f"--keep must retain between 1 and {total - 1} rotations at this depth")
    # The archived search starts with one dense score step. Each subsequent
    # round consumes a full loader's worth of batches at the target budget.
    preserve_norm = not (
        archived and args.dataset == "MNIST" and args.seed == 42
        and args.init == "uniform" and args.keep in (0.125, 0.25, 0.875)
    )
    short_snapshot = (
        archived and args.dataset == "MNIST" and args.seed == 42
        and args.init == "uniform" and args.keep == 0.625
    )
    steps = [command(
        "search", **shared, **circuit, init_method=args.init, init_range=0.175, init_std=0.1,
        score_init_method="uniform", score_init_range=0.01,
        search_direction="backward", selection_mode="retopk",
        target_sparsity=1.0 - args.keep, max_iters=1, add_per_iter=total - kept,
        score_batches=1, post_target_iters=1 if small else 15,
        post_target_score_batches=math.ceil((17 if small else 50_000) / batch),
        post_target_selection_mode="retopk", optimizer="adamw", lr=0.0015,
        score_update_geometry=args.search_update, qng_score_geometry="score_pullback",
        qng_metric_samples=8, qng_damping=0.001, qng_preserve_grad_norm=preserve_norm,
        eval_test_batches=1 if short_snapshot else 0,
        auto_metric="val_acc", auto_best_min_keep=kept, save_best_path=out / "search.pt",
        save_latest_path=out / "latest.pt", eval_history_csv=out / "history.csv",
    )]
    if args.task == "pipeline":
        steps.append(command(
            "finetune", **shared, checkpoint_path=out / "search.pt", init_mode="warm_start",
            **finetuning_options(args), optimizer="adamw", scheduler="cosine",
            weight_update_geometry=args.ft_update, qng_metric_samples=8,
            save_best_path=out / "finetuned.pt",
        ))
        steps.append(command(
            "export", checkpoint_path=out / "finetuned.pt", save_path=out / "pruned.pt",
            torch_device=device, verify_samples=4,
        ))
    return out, steps


def main():
    parser = build_parser()
    args = parser.parse_args()
    if not 0 < args.keep < 1:
        parser.error("--keep must be strictly between 0 and 1")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be in [0, 2**32)")
    if args.profile == "checkpoint" and args.seed not in (40, 41, 42):
        parser.error("the checkpoint profile covers model seeds 40, 41 and 42")
    if args.task == "dense" and (args.init != "uniform" or args.keep != 0.5
                                 or args.search_update != "qng_diag" or args.ft_update != "euclidean"):
        parser.error("mask, search and fine-tuning options do not apply to dense training")
    try:
        out, steps = plan(args)
    except ValueError as exc:
        parser.error(str(exc))
    if not args.dry_run and out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error(f"{out} already contains results. Choose a fresh directory with --out.")
    for step in steps:
        display = subprocess.list2cmdline(step) if sys.platform == "win32" else shlex.join(step)
        print(display, flush=True)
        if not args.dry_run:
            result = subprocess.run(step)
            if result.returncode:
                raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
