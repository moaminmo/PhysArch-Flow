"""Scientific benchmark evaluation metrics and publication plotting."""

from physarch.eval.metrics import BenchmarkReport, evaluate_generated_batch
from physarch.eval.plotting import plot_floorplan_panel, plot_method_comparison

__all__ = [
    "BenchmarkReport",
    "evaluate_generated_batch",
    "plot_floorplan_panel",
    "plot_method_comparison",
]
