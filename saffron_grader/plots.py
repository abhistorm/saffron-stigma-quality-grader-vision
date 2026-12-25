"""The three report figures, drawn only from actual run data."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .segmentation import segment_tray  # noqa: E402
from .synth import GRADE_NAMES, Tray  # noqa: E402

GRADE_COLOURS = ["#8e0e1a", "#c0392b", "#e67e22", "#b7950b"]


def plot_example_tray(tray: Tray, path: Path) -> Path:
    """Synthetic tray beside its segmentation, coloured by true grade."""
    labels, components = segment_tray(tray.image)
    # Colour each component by the grade of the nearest true thread.
    overlay = np.ones((*labels.shape, 3)) * 0.96
    for comp in components:
        cr, cc = comp.centroid
        nearest = min(
            tray.threads,
            key=lambda t: (t.centroid[0] - cr) ** 2 + (t.centroid[1] - cc) ** 2,
        )
        hex_colour = GRADE_COLOURS[nearest.grade].lstrip("#")
        rgb = [int(hex_colour[i:i + 2], 16) / 255 for i in (0, 2, 4)]
        overlay[comp.rows, comp.cols] = rgb

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(tray.image)
    axes[0].set_title(f"Synthetic tray #{tray.tray_id} "
                      f"({len(tray.threads)} threads)")
    axes[1].imshow(overlay)
    axes[1].set_title(f"Segmentation ({len(components)} components, "
                      "coloured by true grade)")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    handles = [plt.Rectangle((0, 0), 1, 1, color=GRADE_COLOURS[i])
               for i in range(len(GRADE_NAMES))]
    fig.legend(handles, GRADE_NAMES, loc="lower center", ncol=4,
               frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_confusion_matrix(results: dict, path: Path) -> Path:
    cm = np.array(results["grading"]["test"]["mlp"]["confusion_matrix"],
                  dtype=float)
    row_totals = cm.sum(axis=1, keepdims=True)
    normalised = np.divide(cm, row_totals, out=np.zeros_like(cm),
                           where=row_totals > 0)
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(normalised, cmap="Reds", vmin=0, vmax=1)
    ax.set_xticks(range(len(GRADE_NAMES)), GRADE_NAMES, rotation=20)
    ax.set_yticks(range(len(GRADE_NAMES)), GRADE_NAMES)
    ax.set_xlabel("Predicted grade")
    ax.set_ylabel("True grade")
    acc = results["grading"]["test"]["mlp"]["accuracy"]
    ax.set_title(f"MLP confusion matrix, test split (accuracy {acc:.3f})")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            colour = "white" if normalised[i, j] > 0.55 else "black"
            ax.text(j, i, f"{int(cm[i, j])}\n{normalised[i, j]:.2f}",
                    ha="center", va="center", color=colour, fontsize=10)
    fig.colorbar(image, ax=ax, label="Row fraction")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_metric_comparison(results: dict, path: Path) -> Path:
    splits = ["test", "lighting_shift"]
    labels = ["Test\n(neutral light)", "Lighting shift\n(warm, dimmer)"]
    mlp_acc = [results["grading"][s]["mlp"]["accuracy"] for s in splits]
    mlp_f1 = [results["grading"][s]["mlp"]["macro_f1"] for s in splits]
    base_acc = [results["grading"][s]["colour_rule_baseline"]["accuracy"]
                for s in splits]
    base_f1 = [results["grading"][s]["colour_rule_baseline"]["macro_f1"]
               for s in splits]
    det_f1 = [results["detection"][s]["f1"] for s in splits]

    x = np.arange(len(splits))
    width = 0.16
    fig, ax = plt.subplots(figsize=(8, 5))
    series = [
        ("MLP accuracy", mlp_acc, "#8e0e1a"),
        ("MLP macro-F1", mlp_f1, "#e67e22"),
        ("Baseline accuracy", base_acc, "#5d6d7e"),
        ("Baseline macro-F1", base_f1, "#aab7b8"),
        ("Detection F1", det_f1, "#1e8449"),
    ]
    for i, (label, values, colour) in enumerate(series):
        bars = ax.bar(x + (i - 2) * width, values, width,
                      label=label, color=colour)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.015,
                    f"{value:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("MLP vs colour-rule baseline, neutral vs shifted lighting")
    ax.legend(ncol=2, frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def make_all_plots(results: dict, images_dir: str | Path) -> list[Path]:
    images_dir = Path(images_dir)
    images_dir.mkdir(parents=True, exist_ok=True)
    tray = results["_artefacts"]["example_tray"]
    return [
        plot_example_tray(tray, images_dir / "example_tray_segmentation.png"),
        plot_confusion_matrix(results, images_dir / "confusion_matrix.png"),
        plot_metric_comparison(results, images_dir / "metric_comparison.png"),
    ]
