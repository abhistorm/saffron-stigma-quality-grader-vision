"""Command-line interface: full experiment, or a one-tray demo."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .features import extract_all
from .model import ColourRuleBaseline
from .pipeline import public_results, run_experiment, save_results
from .plots import make_all_plots
from .segmentation import segment_tray
from .synth import GRADE_NAMES, generate_trays

ROOT = Path(__file__).resolve().parent.parent


def cmd_experiment(args) -> int:
    sizes = {"train": args.train_trays, "validation": args.val_trays,
             "test": args.test_trays}
    results = run_experiment(sizes=sizes, epochs=args.epochs)
    out = save_results(results, ROOT / "results.json")
    plots = make_all_plots(results, ROOT / "docs" / "images")
    print(f"\nWrote {out}")
    for plot in plots:
        print(f"Wrote {plot}")
    print(json.dumps(public_results(results)["grading"], indent=2))
    return 0


def cmd_demo(args) -> int:
    """Grade one fresh synthetic tray with the colour-rule baseline.

    (The MLP needs training; run ``experiment`` for the full pipeline.
    The demo shows segmentation + per-thread features + rule grades.)
    """
    tray = generate_trays(1, seed=args.seed)[0]
    labels, components = segment_tray(tray.image)
    feats = extract_all(tray.image, components)
    baseline = ColourRuleBaseline()
    predicted = baseline.predict(feats) if len(components) else np.array([])
    print(f"Synthetic tray (seed {args.seed}): {len(tray.threads)} true "
          f"threads, {len(components)} segmented components")
    print(f"True grade mix:      {dict(Counter(tray.grades.tolist()))}")
    if len(predicted):
        print(f"Baseline grade mix:  "
              f"{dict(Counter(predicted.tolist()))}  "
              f"(0={GRADE_NAMES[0]} ... 3={GRADE_NAMES[3]})")
        yellow = feats[:, 7]
        print(f"Yellow-style fraction: mean {yellow.mean():.3f}, "
              f"max {yellow.max():.3f}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="saffron_grader",
        description="Saffron stigma quality grader (synthetic vision).")
    sub = parser.add_subparsers(dest="command", required=True)

    exp = sub.add_parser("experiment", help="run the full experiment")
    exp.add_argument("--train-trays", type=int, default=90)
    exp.add_argument("--val-trays", type=int, default=20)
    exp.add_argument("--test-trays", type=int, default=30)
    exp.add_argument("--epochs", type=int, default=140)
    exp.set_defaults(func=cmd_experiment)

    demo = sub.add_parser("demo", help="segment and grade one tray")
    demo.add_argument("--seed", type=int, default=42)
    demo.set_defaults(func=cmd_demo)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
