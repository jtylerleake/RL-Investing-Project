#!/usr/bin/env python3
"""Command-line entry point.

    python main.py run Large-Cap        # train, then infer
    python main.py run Large-Cap --workers auto   # one cell per core
    python main.py train Large-Cap
    python main.py infer Large-Cap
    python main.py sweep exp1a_arch_lr --workers 27   # a sweep (screening)
    python main.py sweep --list         # status of every sweep
    python main.py sweep exp1b_lr_nsteps --restart   # wipe and start over
    python main.py final --workers auto # the winner, full protocol, test data
    python main.py final final3 --workers auto  # exp3's winner, same protocol
    python main.py status               # progress of every stage
    python main.py figures Large-Cap
    python main.py report training      # training curves of every stage
    python main.py validate             # check every experiment config

Run from the repository root: experiment configs, the dataset cache and
outputs are resolved relative to it.
"""

import argparse
import os
import sys
from typing import List, Optional

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
WORKERS_HELP = ("parallel processes, one cell each (an int, or 'auto' = physical "
                "cores); default 1 = in this process")


def _experiments(names: List[str]) -> List[str]:
    from src.utils.configurations import get_available_experiments
    available = get_available_experiments()
    unknown = [n for n in names if n not in available]
    if unknown:
        raise SystemExit(f"Unknown experiment(s) {unknown}; available: {available}")
    return names


def _workers(args) -> int:
    from src.experiments.parallel import resolve_workers
    return resolve_workers(args.workers)


def cmd_cross_validation(args, modes) -> None:
    """Run ``modes`` of each experiment; each run writes a summary JSON."""
    from src.experiments.runner import run_experiment
    for name in _experiments(args.experiments):
        run_experiment(name, modes, workers=_workers(args))


def cmd_sweep(args) -> None:
    from src.experiments.sweeps import (available_sweeps, blocked_reason, load_best, load_sweep,
                                        run_sweep)
    if args.list or not args.name:
        for name in available_sweeps():
            sweep = load_sweep(name)
            reason = blocked_reason(sweep)
            best = load_best(sweep['base'], name)
            status = (f"done, winner {best['winner']}" if best
                      else f"blocked: {reason}" if reason else "ready")
            print(f"{name}: {len(sweep['variants'])} variants - "
                  f"{sweep.get('description', '')}  [{status}]")
        return
    modes = {'run': ('training', 'inference'), 'train': ('training',),
             'infer': ('inference',)}[args.phase]
    print(run_sweep(args.name, modes, variants=args.variants, force_inference=args.force,
                    workers=_workers(args), restart=args.restart))


def cmd_status(args) -> None:
    """Print each stage's progress; with --check, exit 0 iff STAGE is done."""
    from src.experiments.sweeps import STAGES, stage_status
    stages = [args.stage] if args.stage else list(STAGES)
    for stage in stages:
        s = stage_status(stage)
        state = ('DONE' + (f" (winner {s['winner']})" if s['winner'] else '') if s['done']
                 else f"BLOCKED ({s['blocked']})" if s['blocked'] else 'TO DO / IN PROGRESS')
        print(f"{stage:6s} {state:45s} trained {s['trained']}/{s['cells']}, "
              f"inferred {s['inferred']}/{s['cells']}")
    if args.check:
        raise SystemExit(0 if stage_status(args.stage).get('done') else 1)


def cmd_final(args) -> None:
    from src.experiments.sweeps import run_final
    print(run_final(workers=_workers(args), restart=args.restart, stage=args.stage))


def cmd_figures(args) -> None:
    from src.utils.figures import convert_to_latex_table, plot_normalized_test_lines
    import glob
    for name in _experiments(args.experiments):
        # one results set per training seed, in experiments/<name>/seed_<s>/
        seed_dirs = sorted(d for d in glob.glob(os.path.join("experiments", name, "seed_*"))
                           if os.path.isfile(os.path.join(d, "portfolio_factors")))
        if not seed_dirs:
            raise SystemExit(f"No results for {name}; run inference first")
        for result_dir in seed_dirs:
            for strategy in args.strategy:
                plot_normalized_test_lines(
                    portfolio_factors_fpath=os.path.join(result_dir, "portfolio_factors"),
                    plt_save_directory=os.path.join(result_dir, "figures"),
                    strategy=strategy,
                )
            for metric in args.table_metric:
                for level in ('fold', 'window'):
                    convert_to_latex_table(
                        metric=metric,
                        aggregated_stats_fpath=os.path.join(result_dir, "aggregated_statistics"),
                        save_directory=os.path.join(result_dir, "tables"),
                        aggregation_level=level,
                        sig_figs=3,
                    )


def cmd_validate(args) -> None:
    from src.utils.configurations import config_problems, get_available_experiments, load_config
    failed = False
    for name in args.experiments or get_available_experiments():
        problems = config_problems(load_config(name))
        print(f"{name}: {'ok' if not problems else ''}")
        for p in problems:
            print(f"  - {p}")
        failed |= bool(problems)
    if failed:
        raise SystemExit(1)


def cmd_report(args) -> None:
    from src.reporting import calibration, final_test, horizon, training_curves
    if args.what == "horizon":
        for path in horizon.run(args.out):
            print(path)
    if args.what == "final":
        for path in final_test.run(args.out):
            print(path)
    if args.what == "calibration":
        for path in calibration.run(args.out):
            print(path)
    if args.what == "training":
        written = training_curves.plot_all(os.path.join(args.out, "training"), args.stages)
        for stage, paths in written.items():
            print(f"{stage}: {len(paths)} figures" if paths else f"{stage}: no training logs yet")
        print(f"written to {os.path.join(args.out, 'training')}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command")

    for command, modes, help_text in (
            ("run", ("training", "inference"), "train, then select checkpoints and evaluate"),
            ("train", ("training",), "train and checkpoint the agent"),
            ("infer", ("inference",), "select checkpoints, evaluate the agent and benchmarks")):
        p = sub.add_parser(command, help=help_text)
        p.add_argument("experiments", nargs="+")
        p.add_argument("--workers", default="1", help=WORKERS_HELP)
        p.set_defaults(func=lambda a, modes=modes: cmd_cross_validation(a, modes))

    p = sub.add_parser("sweep", help="run a hyperparameter sweep from experiments/sweeps/")
    p.add_argument("name", nargs="?")
    p.add_argument("--list", action="store_true", help="list sweeps")
    p.add_argument("--phase", choices=["run", "train", "infer"], default="run")
    p.add_argument("--variants", nargs="+", help="only these variants")
    p.add_argument("--force", action="store_true", help="redo inference that already has results")
    p.add_argument("--workers", default="1", help=WORKERS_HELP)
    p.add_argument("--restart", action="store_true",
                   help="delete this sweep's outputs (or only --variants') and start over")
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("status", help="progress of exp1a, exp1b, exp2, exp3, final and final3")
    p.add_argument("stage", nargs="?", choices=["exp1a", "exp1b", "exp2", "exp3", "final", "final3"])
    p.add_argument("--check", action="store_true", help="exit 0 if STAGE is done, else 1")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("final", help="full 27-cell run of the last sweep's winner, on test data")
    p.add_argument("stage", nargs="?", default="final", choices=["final", "final3"],
                   help="final: exp2's winner (default); final3: exp3's winner (costs + drawdown penalty)")
    p.add_argument("--workers", default="1", help=WORKERS_HELP)
    p.add_argument("--restart", action="store_true", help="delete the final run's outputs first")
    p.set_defaults(func=cmd_final)

    p = sub.add_parser("figures", help="plots and LaTeX tables from saved results")
    p.add_argument("experiments", nargs="+")
    p.add_argument("--strategy", nargs="+", default=["Numeric agent"])
    p.add_argument("--table-metric", nargs="*", default=[],
                   help="metrics to export as LaTeX rows, e.g. 'sharpe ratio'")
    p.set_defaults(func=cmd_figures)

    p = sub.add_parser("report", help="report figures and tables from saved results")
    p.add_argument("what", choices=["training", "calibration", "horizon", "final"],
                   help="training: loss and PPO diagnostic curves; calibration: Experiment 1 results; horizon: Experiment 2 results; final: test-set performance")
    p.add_argument("--stages", nargs="+", choices=["exp1a", "exp1b", "exp2", "exp3", "final"])
    p.add_argument("--out", default=os.path.join("experiments", "Large-Cap", "report"))
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("validate", help="check experiment configs")
    p.add_argument("experiments", nargs="*")
    p.set_defaults(func=cmd_validate)
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    os.chdir(REPO_ROOT)
    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return
    args.func(args)


if __name__ == "__main__":
    main()
