"""Saffron stigma quality grader: synthetic vision, from scratch."""

from .synth import GRADE_NAMES, generate_trays, render_tray
from .segmentation import segment_tray
from .model import ColourRuleBaseline, MLPGrader

__all__ = [
    "GRADE_NAMES", "generate_trays", "render_tray",
    "segment_tray", "ColourRuleBaseline", "MLPGrader",
]
__version__ = "1.0.0"
