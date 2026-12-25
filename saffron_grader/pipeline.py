"""End-to-end experiment: synth -> segment -> features -> grade -> report.

Split discipline: trays are generated from disjoint RNG streams for
train / validation / test, so no tray (and no thread) appears in two
splits.  The lighting-shift slice is the *test* trays re-rendered under
warm, dimmer light — same threads, shifted pixels — which isolates the
effect of the lighting change.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .evaluation import classification_report, detection_metrics, match_components
from .features import FEATURE_NAMES, extract_all
from .model import ColourRuleBaseline, MLPGrader, StandardScaler
from .segmentation import segment_tray
from .synth import (GRADE_NAMES, Tray, apply_lighting_shift, generate_trays,
                    shifted_tray)

# Disjoint seeds per split => tray-disjoint by construction.
SEEDS = {"train": 1101, "validation": 2202, "test": 3303}
DEFAULT_SIZES = {"train": 90, "validation": 20, "test": 30}


def featurise_trays(trays: list[Tray]):
    """Segment every tray; return matched (X, y) plus detection records.

    Only components matched to a ground-truth thread enter X/y (grading
    is evaluated on detected threads); unmatched components and missed
    threads are counted in the detection records instead of being
    silently dropped.
    """
    xs, ys, records = [], [], []
    for tray in trays:
        _, components = segment_tray(tray.image)
        matches, fp, fn = match_components(tray, components)
        records.append({
            "tp": len(matches), "fp": fp, "fn": fn,
            "detected": len(components), "true": len(tray.threads),
        })
        if matches:
            feats = extract_all(tray.image, components)
            for ci, ti in matches:
                xs.append(feats[ci])
                ys.append(tray.threads[ti].grade)
    x = np.stack(xs) if xs else np.zeros((0, len(FEATURE_NAMES)))
    return x, np.array(ys, dtype=int), records


def run_experiment(sizes: dict | None = None, epochs: int = 140,
                   seed: int = 7, verbose: bool = True) -> dict:
    sizes = sizes or DEFAULT_SIZES
    started = time.time()

    trays = {
        name: generate_trays(sizes[name], seed=SEEDS[name],
                             start_id=1000 * (i + 1))
        for i, name in enumerate(("train", "validation", "test"))
    }
    shifted_test = [shifted_tray(t) for t in trays["test"]]

    data = {}
    for name, split_trays in list(trays.items()) + [("lighting_shift", shifted_test)]:
        x, y, records = featurise_trays(split_trays)
        data[name] = (x, y, records)
        if verbose:
            print(f"{name:>15}: {len(split_trays)} trays, "
                  f"{len(y)} matched threads, "
                  f"grade counts {np.bincount(y, minlength=4).tolist()}")

    x_train, y_train, _ = data["train"]
    # Lighting augmentation: one randomly re-lit copy of every training
    # tray (random gains/gamma/brightness; the exact test-shift settings
    # are not used) so the MLP learns colour features that survive a
    # lamp change.  The colour-rule baseline gets no such help — that
    # asymmetry is the point of the comparison and is disclosed in
    # results.json.
    aug_rng = np.random.default_rng(9900)
    augmented = []
    for tray in trays["train"]:
        gains = (aug_rng.uniform(0.92, 1.18), aug_rng.uniform(0.90, 1.05),
                 aug_rng.uniform(0.70, 1.05))
        augmented.append(Tray(
            image=apply_lighting_shift(
                tray.image, gains=gains,
                gamma=float(aug_rng.uniform(0.90, 1.25)),
                brightness=float(aug_rng.uniform(-18, 8))),
            instance_mask=tray.instance_mask, threads=tray.threads,
            tray_id=tray.tray_id))
    x_aug, y_aug, _ = featurise_trays(augmented)
    if verbose:
        print(f"{'augmented':>15}: {len(augmented)} re-lit train trays, "
              f"{len(y_aug)} matched threads")
    x_train = np.vstack([x_train, x_aug])
    y_train = np.concatenate([y_train, y_aug])

    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train)

    mlp = MLPGrader(n_features=x_train.shape[1], seed=seed)
    mlp.fit(x_train_s, y_train, epochs=epochs)
    baseline = ColourRuleBaseline()

    results: dict = {
        "synthetic_data": True,
        "honesty_note": (
            "All images are procedurally generated synthetic trays; no real "
            "saffron photograph was used. Metrics measure the pipeline on "
            "this synthetic distribution only and do not establish "
            "performance on real saffron."
        ),
        "grades": GRADE_NAMES,
        "split": {
            "tray_disjoint": True,
            "trays": sizes,
            "seeds": SEEDS,
            "matched_threads": {k: int(len(v[1])) for k, v in data.items()},
            "lighting_shift": (
                "test trays re-rendered with warm gains (1.14, 0.93, 0.74), "
                "gamma 1.18, brightness -14"
            ),
        },
        "features": FEATURE_NAMES,
        "model": {
            "type": "NumPy MLP from scratch (Adam, hand-derived gradients)",
            "hidden_layers": [64, 32],
            "epochs": epochs,
            "training_augmentation": (
                "one randomly re-lit copy of each training tray (gains "
                "R 0.92-1.18, G 0.90-1.05, B 0.70-1.05; gamma 0.90-1.25; "
                "brightness -18..8); exact test-shift settings not used; "
                "baseline receives no augmentation"
            ),
            "training_threads_after_augmentation": int(len(y_train)),
            "train_loss_first_epoch": round(float(mlp.history_[0]), 4),
            "train_loss_last_epoch": round(float(mlp.history_[-1]), 4),
        },
        "grading": {},
        "detection": {},
    }

    for split in ("validation", "test", "lighting_shift"):
        x, y, records = data[split]
        results["grading"][split] = {
            "mlp": classification_report(y, mlp.predict(scaler.transform(x))),
            "colour_rule_baseline": classification_report(y, baseline.predict(x)),
        }
        results["detection"][split] = detection_metrics(records)
        if verbose:
            g = results["grading"][split]
            d = results["detection"][split]
            print(f"{split:>15}: MLP acc {g['mlp']['accuracy']:.4f} "
                  f"macro-F1 {g['mlp']['macro_f1']:.4f} | baseline acc "
                  f"{g['colour_rule_baseline']['accuracy']:.4f} macro-F1 "
                  f"{g['colour_rule_baseline']['macro_f1']:.4f} | detection "
                  f"F1 {d['f1']:.4f} exact-count {d['exact_count_tray_fraction']:.4f}")

    results["runtime_seconds"] = round(time.time() - started, 2)
    # Keep artefacts for plotting without serialising them.
    results["_artefacts"] = {
        "example_tray": trays["test"][0],
        "mlp": mlp, "scaler": scaler, "baseline": baseline,
    }
    return results


def public_results(results: dict) -> dict:
    """Results dict without the non-serialisable plotting artefacts."""
    return {k: v for k, v in results.items() if not k.startswith("_")}


def save_results(results: dict, path: str | Path) -> Path:
    path = Path(path)
    path.write_text(json.dumps(public_results(results), indent=2) + "\n")
    return path
