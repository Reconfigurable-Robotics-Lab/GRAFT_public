"""Plot the Figure 3 zero-shot comparison for the GRAFT paper.

The run directories retain their original ``pearl`` names so that the figure
remains traceable to the raw experiment outputs. Only paper-facing labels use
the current framework name, GRAFT.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from graft.paths import ROOT, RESULTS_DIR

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
    }
)


SCRIPT_DIRECTORY = ROOT
DEFAULT_RUNS_DIRECTORY = RESULTS_DIR
DEFAULT_OUTPUT_STEM = (
    ROOT / "figures" / "zero_shot_comparison_graft"
)
A4_WIDTH_INCHES = 210 / 25.4

# Internal run IDs intentionally keep the historical ``pearl`` directory names.
RUN_IDS = {
    "Prehensile": {
        "Baseline prompt": [
            "preh_old_prompt_rep1",
            "preh_old_prompt_rep2",
            "preh_old_prompt_rep3",
        ],
        "Instructions only": [
            "preh_new_prompt_no_retrieval_rep1",
            "preh_new_prompt_no_retrieval_rep2",
            "preh_new_prompt_no_retrieval_rep3",
        ],
        "GRAFT": [
            "preh_pearl_rep1",
            "preh_pearl_rep2",
            "preh_pearl_rep3",
        ],
    },
    "Nonprehensile": {
        "Baseline prompt": [
            "nonpreh_old_prompt_rep1",
            "nonpreh_old_prompt_rep2",
            "nonpreh_old_prompt_rep3",
        ],
        "Instructions only": [
            "nonpreh_new_prompt_no_retrieval_rep1",
            "nonpreh_new_prompt_no_retrieval_rep2",
            "nonpreh_new_prompt_no_retrieval_rep3",
        ],
        "GRAFT": [
            "nonpreh_pearl_rep1",
            "nonpreh_pearl_rep2",
            "nonpreh_pearl_rep3",
        ],
    },
}

CONDITION_ORDER = ["Baseline prompt", "Instructions only", "GRAFT"]

METRICS = [
    "start_pos_feasible",
    "end_pos_feasible",
    "collision_free",
    "stability",
    "interrobot_gap_analysis",
    "success",
]
COMPONENT_METRICS = METRICS[:-1]

METRIC_LABELS = {
    "start_pos_feasible": "Start position",
    "end_pos_feasible": "Target position",
    "collision_free": "Collision-free",
    "stability": "Stability",
    "interrobot_gap_analysis": "Connectivity",
    "success": "Confirmed success",
}

COLORS = {
    "Baseline prompt": "#9B2226",
    "Instructions only": "#C96928",
    "GRAFT": "#005F73",
}
MARKERS = {
    "Baseline prompt": "s",
    "Instructions only": "^",
    "GRAFT": "o",
}


def parse_bool(value: object) -> bool:
    """Convert common CSV boolean representations to a Python bool."""
    if pd.isna(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value)

    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n", "", "none", "nan"}:
        return False
    raise ValueError(f"Cannot interpret boolean value: {value!r}")


def parse_collision(value: object) -> bool:
    """Return True when the stored collision field contains no collisions."""
    if pd.isna(value):
        return True
    if isinstance(value, (list, tuple, set, dict)):
        return len(value) == 0

    text = str(value).strip()
    if not text or text.lower() in {"none", "nan"}:
        return True

    try:
        parsed = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        return False

    if parsed is None:
        return True
    if isinstance(parsed, (list, tuple, set, dict)):
        return len(parsed) == 0
    return False


def load_run_config(run_directory: Path) -> dict:
    config_path = run_directory / "run_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing run configuration: {config_path}")
    with config_path.open("r", encoding="utf-8") as config_file:
        return json.load(config_file)


def validate_task_indices(indices: pd.Series, expected_tasks: int, source: Path) -> None:
    numeric_indices = pd.to_numeric(indices, errors="raise").astype(int)
    invalid = numeric_indices[(numeric_indices < 0) | (numeric_indices >= expected_tasks)]
    if not invalid.empty:
        raise ValueError(
            f"Task indices outside [0, {expected_tasks - 1}] in {source}: "
            f"{sorted(invalid.unique().tolist())}"
        )
    if numeric_indices.duplicated().any():
        duplicates = sorted(numeric_indices[numeric_indices.duplicated()].unique().tolist())
        raise ValueError(f"Duplicate task indices in {source}: {duplicates}")


def get_task_index_column(dataframe: pd.DataFrame, source: Path) -> str:
    """Support both the current csv_index schema and older task_index files."""
    for column in ("csv_index", "task_index"):
        if column in dataframe.columns:
            return column
    raise ValueError(f"Missing csv_index/task_index column in {source}")


def load_success_rate(summary_path: Path, expected_tasks: int) -> float:
    """Load confirmed success, retaining missing tasks as failures."""
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing episode summary: {summary_path}")

    summary = pd.read_csv(summary_path)
    required = {"solved"}
    missing = required.difference(summary.columns)
    if missing:
        raise ValueError(f"Missing columns in {summary_path}: {sorted(missing)}")

    index_column = get_task_index_column(summary, summary_path)
    validate_task_indices(summary[index_column], expected_tasks, summary_path)
    confirmed = pd.Series(False, index=range(expected_tasks), dtype=bool)
    task_indices = pd.to_numeric(summary[index_column], errors="raise").astype(int)
    confirmed.loc[task_indices] = summary["solved"].map(parse_bool).to_numpy()
    return float(confirmed.mean())


def load_run_metrics(run_id: str, runs_directory: Path) -> dict[str, float]:
    run_directory = runs_directory / run_id
    config = load_run_config(run_directory)
    expected_tasks = int(config["num_tasks"])

    sorted_path = run_directory / "sorted.csv"
    if not sorted_path.exists():
        raise FileNotFoundError(f"Missing task results: {sorted_path}")

    results = pd.read_csv(sorted_path)
    required = {
        "start_pos_feasible",
        "end_pos_feasible",
        "collision",
        "collapse",
        "interrobot_gap_analysis",
    }
    missing = required.difference(results.columns)
    if missing:
        raise ValueError(f"Missing columns in {sorted_path}: {sorted(missing)}")

    index_column = get_task_index_column(results, sorted_path)
    validate_task_indices(results[index_column], expected_tasks, sorted_path)
    task_indices = pd.to_numeric(results[index_column], errors="raise").astype(int)

    # Missing task rows remain failures, matching the denominator in run_config.json.
    task_metrics = pd.DataFrame(0.0, index=range(expected_tasks), columns=METRICS[:-1])
    task_metrics.loc[task_indices, "start_pos_feasible"] = (
        results["start_pos_feasible"].map(parse_bool).astype(float).to_numpy()
    )
    task_metrics.loc[task_indices, "end_pos_feasible"] = (
        results["end_pos_feasible"].map(parse_bool).astype(float).to_numpy()
    )
    task_metrics.loc[task_indices, "collision_free"] = (
        results["collision"].map(parse_collision).astype(float).to_numpy()
    )
    task_metrics.loc[task_indices, "stability"] = 1.0 - (
        results["collapse"].map(parse_bool).astype(float).to_numpy()
    )
    task_metrics.loc[task_indices, "interrobot_gap_analysis"] = (
        results["interrobot_gap_analysis"].map(parse_bool).astype(float).to_numpy()
    )

    metrics = {metric: float(task_metrics[metric].mean()) for metric in METRICS[:-1]}
    metrics["success"] = load_success_rate(
        run_directory / "episode_summary.csv", expected_tasks
    )
    return metrics


def compute_statistics(runs_directory: Path) -> dict:
    statistics: dict = {}
    for mode, conditions in RUN_IDS.items():
        statistics[mode] = {}
        for condition in CONDITION_ORDER:
            run_metrics = [
                load_run_metrics(run_id, runs_directory)
                for run_id in conditions[condition]
            ]
            statistics[mode][condition] = {}
            for metric in METRICS:
                values = np.array([run[metric] for run in run_metrics], dtype=float)
                statistics[mode][condition][metric] = {
                    "values": values,
                    "mean": float(values.mean()),
                    "sd": float(values.std(ddof=1)) if values.size > 1 else 0.0,
                }
    return statistics


def plot_mode(
    axis: plt.Axes,
    mode: str,
    statistics: dict,
    panel_label: str,
) -> None:
    x_positions = np.arange(len(COMPONENT_METRICS), dtype=float)
    condition_spacing = 0.18

    for condition_index, condition in enumerate(CONDITION_ORDER):
        offset = (
            condition_index - (len(CONDITION_ORDER) - 1) / 2
        ) * condition_spacing
        means = [
            statistics[mode][condition][metric]["mean"]
            for metric in COMPONENT_METRICS
        ]
        errors = [
            statistics[mode][condition][metric]["sd"]
            for metric in COMPONENT_METRICS
        ]
        axis.errorbar(
            x_positions + offset,
            means,
            yerr=errors,
            fmt=MARKERS[condition],
            linestyle="none",
            color=COLORS[condition],
            markersize=5,
            capsize=3,
            linewidth=1,
            capthick=1,
            elinewidth=1,
        )

    display_mode = "Non-prehensile" if mode == "Nonprehensile" else mode
    axis.set_title(f"{display_mode} manipulation", fontsize=10, pad=8)
    axis.set_xticks(
        x_positions,
        [METRIC_LABELS[metric] for metric in COMPONENT_METRICS],
    )
    axis.set_ylim(-0.05, 1.05)
    axis.set_yticks(np.arange(0.0, 1.01, 0.2))
    axis.set_ylabel("Fraction of available tasks")
    axis.tick_params(axis="x", length=0, labelsize=10, pad=5, labelrotation=35)
    for tick_label in axis.get_xticklabels():
        tick_label.set_horizontalalignment("right")
    axis.tick_params(axis="y", length=3, labelsize=10)
    axis.margins(x=0.08)
    axis.set_box_aspect(1)
    axis.text(
        -0.18,
        1.08,
        panel_label,
        transform=axis.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
    )


def plot_confirmed_success(
    axis: plt.Axes,
    statistics: dict,
    panel_label: str,
) -> None:
    modes = ["Prehensile", "Nonprehensile"]
    mode_labels = ["Prehensile", "Non-prehensile"]
    x_positions = np.arange(len(modes), dtype=float)
    group_width = 0.78
    condition_spacing = group_width / len(CONDITION_ORDER)

    for condition_index, condition in enumerate(CONDITION_ORDER):
        offset = (
            condition_index - (len(CONDITION_ORDER) - 1) / 2
        ) * condition_spacing
        means = [statistics[mode][condition]["success"]["mean"] for mode in modes]
        errors = [statistics[mode][condition]["success"]["sd"] for mode in modes]
        point_positions = x_positions + offset
        axis.errorbar(
            point_positions,
            means,
            yerr=errors,
            fmt=MARKERS[condition],
            linestyle="none",
            color=COLORS[condition],
            markersize=6,
            capsize=3,
            linewidth=1,
            capthick=1,
            elinewidth=1,
        )
        for x_position, mean, error in zip(point_positions, means, errors):
            axis.text(
                x_position,
                mean + error + 0.035,
                (
                    f"{100 * mean:.0f}%"
                    if np.isclose(100 * mean, round(100 * mean))
                    else f"{100 * mean:.1f}%"
                ),
                ha="center",
                va="bottom",
                color=COLORS[condition],
                fontsize=8,
                fontweight="bold",
            )

    axis.set_title("Confirmed success", fontsize=10, pad=8)
    axis.set_xticks(x_positions, mode_labels)
    axis.set_ylabel("Fraction of available tasks")
    axis.set_ylim(-0.05, 1.05)
    axis.set_yticks(np.arange(0.0, 1.01, 0.2))
    axis.tick_params(axis="x", length=0, labelsize=10, pad=5)
    axis.tick_params(axis="y", length=3, labelsize=10)
    axis.margins(x=0.16)
    axis.set_box_aspect(1)
    axis.text(
        -0.18,
        1.08,
        panel_label,
        transform=axis.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
    )


def print_statistics(statistics: dict) -> None:
    print("Figure 3 statistics: mean +/- sample SD across three repetitions")
    for mode in RUN_IDS:
        print(f"\n{mode}")
        for condition in CONDITION_ORDER:
            print(f"  {condition}")
            for metric in METRICS:
                result = statistics[mode][condition][metric]
                print(
                    f"    {metric:27s} "
                    f"{100 * result['mean']:5.1f}% +/- {100 * result['sd']:4.1f}%"
                )


def save_figure(statistics: dict, output_stem: Path, show: bool = False) -> None:
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(A4_WIDTH_INCHES, 2.7),
        constrained_layout=True,
    )
    figure.set_constrained_layout_pads(w_pad=0, h_pad=0, wspace=0.2)

    plot_mode(axes[0], "Prehensile", statistics, "a")
    plot_mode(axes[1], "Nonprehensile", statistics, "b")
    plot_confirmed_success(axes[2], statistics, "c")

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=COLORS[condition],
            marker=MARKERS[condition],
            linestyle="none",
            markersize=6,
            label=condition,
        )
        for condition in CONDITION_ORDER
    ]
    figure.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.14),
        ncol=len(CONDITION_ORDER),
        frameon=False,
        fontsize=8,
        borderpad=0,
        borderaxespad=0,
        handlelength=1.4,
        columnspacing=1.8,
    )

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    svg_path = output_stem.with_suffix(".svg")
    png_path = output_stem.with_suffix(".png")
    figure.savefig(svg_path, transparent=True, bbox_inches="tight")
    figure.savefig(
        png_path,
        dpi=300,
        transparent=True,
        bbox_inches="tight",
    )
    print(f"\nSaved {svg_path}")
    print(f"Saved {png_path}")

    if show:
        plt.show()
    else:
        plt.close(figure)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-directory",
        type=Path,
        default=DEFAULT_RUNS_DIRECTORY,
        help="Directory containing the experiment run folders.",
    )
    parser.add_argument(
        "--output-stem",
        type=Path,
        default=DEFAULT_OUTPUT_STEM,
        help="Output path without an extension; both SVG and PNG are written.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the figure after saving it.",
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    statistics = compute_statistics(arguments.runs_directory.resolve())
    print_statistics(statistics)
    save_figure(statistics, arguments.output_stem.resolve(), arguments.show)


if __name__ == "__main__":
    main()
