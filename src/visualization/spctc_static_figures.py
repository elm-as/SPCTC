"""Static figures for SPCTC."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.core.spctc_contracts import SpctcEvaluationReport

FIGURE_FILES: tuple[str, ...] = ("spctc_validation_schemes.png", "spctc_family_holdout.png", "spctc_predicted_vs_actual.png")
FAMILY_COLORS = {"cuprate": "#1D4ED8", "iron-based": "#BE123C", "MgB2-type": "#D97706", "other": "#94A3B8"}


def _finish(axis, title: str) -> None:
    """Shared styling."""
    axis.set_title(title, loc="left", fontweight="bold", color="#111827", fontsize=10)
    axis.grid(axis="y", color="#E2E8F0", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)


def plot_validation_schemes(report: SpctcEvaluationReport) -> plt.Figure:
    """RMSE under the three K-fold schemes."""
    table = report.scheme_df
    fig, axis = plt.subplots(figsize=(8, 4.2), facecolor="#F8FAFC")
    bars = axis.bar(table["scheme"], table["rmse_k"], color=["#94A3B8", "#64748B", "#0F766E"], width=0.55)
    axis.bar_label(bars, fmt="%.2f K", fontsize=9)
    axis.set_ylabel("RMSE of critical temperature (K)")
    _finish(axis, "Grouping by element set adds 39% to the error: shuffled folds test on near-copies")
    return fig


def plot_family_holdout(report: SpctcEvaluationReport) -> plt.Figure:
    """Mean actual vs mean predicted Tc for each family when it is held out."""
    table = report.family_holdout_df
    fig, axis = plt.subplots(figsize=(8, 4.2), facecolor="#F8FAFC")
    x = range(len(table))
    axis.bar([i - 0.2 for i in x], table["mean_tc_k"], width=0.38, color=[FAMILY_COLORS[f] for f in table["family"]],
             label="Measured mean Tc")
    axis.bar([i + 0.2 for i in x], table["mean_predicted_k"], width=0.38, color="#CBD5E1", label="Predicted, family unseen")
    axis.set_xticks(list(x), table["family"])
    axis.set_ylabel("Mean critical temperature (K)")
    axis.legend(frameon=False, fontsize=8)
    _finish(axis, "A family absent from training is predicted far too cold")
    return fig


def plot_predicted_vs_actual(report: SpctcEvaluationReport) -> plt.Figure:
    """Predicted vs actual Tc: shuffled folds next to element-set folds."""
    frame = report.predictions_df
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), facecolor="#F8FAFC", sharey=True)
    for axis, scheme, title in ((axes[0], "shuffled", "Shuffled records"), (axes[1], "element_set", "Grouped by element set")):
        for family, color in FAMILY_COLORS.items():
            part = frame[frame["family"] == family]
            axis.scatter(part["actual"], part[scheme], s=3, alpha=0.35, color=color, label=family)
        axis.plot([0, 185], [0, 185], color="#111827", linewidth=0.8)
        axis.set_xlabel("Measured Tc (K)")
        _finish(axis, title)
    axes[0].set_ylabel("Predicted Tc (K)")
    axes[0].legend(frameon=False, fontsize=8, markerscale=4)
    return fig


def render_spctc_figures(report: SpctcEvaluationReport, images_dir: Path) -> list[Path]:
    """Write the three figures."""
    images_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, builder in zip(FIGURE_FILES, (plot_validation_schemes, plot_family_holdout, plot_predicted_vs_actual)):
        fig = builder(report)
        fig.tight_layout()
        fig.savefig(images_dir / name, dpi=200, facecolor=fig.get_facecolor())
        plt.close(fig)
        paths.append(images_dir / name)
    return paths
