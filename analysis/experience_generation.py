import ast
import json
from pathlib import Path
from graft.paths import ROOT, RESULTS_DIR

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# USER SETTINGS
# ---------------------------------------------------------------------------
# Add one sorted.csv for each repetition. The corresponding
# episode_summary.csv and run_config.json must be in the same folder.
SCRIPT_DIRECTORY = ROOT
EVALUATION_CSVS = [
    RESULTS_DIR / "preh_dic_gen_40_rep2" / "sorted.csv",
    RESULTS_DIR / "preh_dic_gen_40_rep3" / "sorted.csv",
    RESULTS_DIR / "preh_dic_gen_40_rep4" / "sorted.csv",
]

# The plot is always saved. Set SHOW_FIGURE=True to also open a Matplotlib
# window when the machine has a graphical display.
OUTPUT_FILE = ROOT / "figures" / "dictionary_generation_prehensile.svg"
UNCERTAINTY = "sd"  # Use "sd" or "none".
DPI = 300
SHOW_FIGURE = False


EVALUATION_FILE = "sorted.csv"
SUMMARY_FILE = "episode_summary.csv"
CONFIG_FILE = "run_config.json"

REQUIRED_EVALUATION_COLUMNS = {
    "csv_index",
    "iteration",
    "object_id",
    "start_pos_feasible",
    "end_pos_feasible",
    "collision",
    "collapse",
    "interrobot_gap_analysis",
}
REQUIRED_SUMMARY_COLUMNS = {
    "csv_index",
    "status",
    "solved",
    "first_success_iteration",
}

METRIC_LABELS = {
    "start_reachable": "Start position",
    "target_reachable": "Target position",
    "connected": "Connectivity",
    "collision_free": "Collision-free",
    "stable": "Stability",
}

COLORS = {
    "blue": "#005F73",
    "red": "#AE2012",
    "orange": "#C96928",
}


def parse_bool(value):
    """Parse booleans written by pandas without treating text as truthy."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if pd.isna(value):
        return False
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no", "", "nan", "none"}:
        return False
    raise ValueError(f"Cannot parse boolean value {value!r}.")


def collision_count(value):
    """Return the number of contacts stored in one collision CSV cell."""
    if isinstance(value, (list, tuple)):
        return len(value)
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if pd.isna(value):
        return 0

    text = str(value).strip()
    if text.lower() in {"", "[]", "false", "none", "nan"}:
        return 0
    if text.lower() == "true":
        return 1
    try:
        parsed = ast.literal_eval(text)
    except (SyntaxError, ValueError) as error:
        raise ValueError(f"Cannot parse collision value {value!r}.") from error
    if isinstance(parsed, (list, tuple)):
        return len(parsed)
    if isinstance(parsed, bool):
        return int(parsed)
    raise ValueError(f"Unsupported collision value {value!r}.")


def require_columns(frame, required, path):
    """Fail early if a run predates the output schema."""
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")


def aggregate_task_iterations(evaluations):
    """Collapse possible multi-object rows to one record per task/iteration."""
    boolean_columns = [
        "start_pos_feasible",
        "end_pos_feasible",
        "collapse",
        "interrobot_gap_analysis",
    ]
    for column in boolean_columns:
        evaluations[column] = evaluations[column].map(parse_bool)
    evaluations["collision_count"] = evaluations["collision"].map(
        collision_count
    )

    records = []
    for (csv_index, iteration), group in evaluations.groupby(
        ["csv_index", "iteration"], sort=True
    ):
        records.append(
            {
                "csv_index": int(csv_index),
                "iteration": int(iteration),
                "start_reachable": bool(group["start_pos_feasible"].all()),
                "target_reachable": bool(group["end_pos_feasible"].all()),
                "connected": bool(group["interrobot_gap_analysis"].all()),
                "collision_free": bool((group["collision_count"] == 0).all()),
                "stable": bool((~group["collapse"]).all()),
            }
        )
    return pd.DataFrame.from_records(
        records,
        columns=["csv_index", "iteration", *METRIC_LABELS],
    )


def build_fixed_cohort(task_iterations, summary, max_iterations):
    """Carry confirmed results forward and preserve absent rows as missing."""
    metrics = list(METRIC_LABELS)
    indexed = task_iterations.set_index(["csv_index", "iteration"])
    records = []
    for summary_row in summary.itertuples(index=False):
        csv_index = int(summary_row.csv_index)
        solved = bool(summary_row.solved)
        success_iteration = (
            int(summary_row.first_success_iteration) if solved else None
        )
        if solved and not 0 <= success_iteration < max_iterations:
            raise ValueError(
                f"Task {csv_index} has first_success_iteration="
                f"{success_iteration}, outside the configured plotting range."
            )
        for iteration in range(max_iterations):
            key = (csv_index, iteration)
            if solved and iteration >= success_iteration:
                metric_values = {metric: True for metric in metrics}
            elif key in indexed.index:
                observed = indexed.loc[key]
                metric_values = {
                    metric: bool(observed[metric]) for metric in metrics
                }
            else:
                metric_values = {metric: np.nan for metric in metrics}
            records.append(
                {
                    "csv_index": csv_index,
                    "iteration": iteration,
                    **metric_values,
                }
            )
    return pd.DataFrame.from_records(records)


def load_run(run_directory):
    """Load the available portion of one run and derive plotting data."""
    run_directory = Path(run_directory).expanduser().resolve()
    evaluation_path = run_directory / EVALUATION_FILE
    summary_path = run_directory / SUMMARY_FILE
    config_path = run_directory / CONFIG_FILE
    for path in (evaluation_path, summary_path, config_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required run file does not exist: {path}")

    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)
    evaluations = pd.read_csv(evaluation_path)
    summary = pd.read_csv(summary_path)
    require_columns(evaluations, REQUIRED_EVALUATION_COLUMNS, evaluation_path)
    require_columns(summary, REQUIRED_SUMMARY_COLUMNS, summary_path)

    evaluations["csv_index"] = pd.to_numeric(
        evaluations["csv_index"], errors="raise"
    ).astype(int)
    evaluations["iteration"] = pd.to_numeric(
        evaluations["iteration"], errors="raise"
    ).astype(int)
    summary["csv_index"] = pd.to_numeric(
        summary["csv_index"], errors="raise"
    ).astype(int)
    summary["solved"] = summary["solved"].map(parse_bool)
    summary["status"] = summary["status"].astype(str).str.lower()
    summary["first_success_iteration"] = pd.to_numeric(
        summary["first_success_iteration"], errors="coerce"
    )

    expected_tasks = int(config.get("num_tasks", len(summary)))
    if summary["csv_index"].duplicated().any():
        raise ValueError(f"Duplicate csv_index rows found in {summary_path}.")
    solved_without_iteration = summary["solved"] & summary[
        "first_success_iteration"
    ].isna()
    if solved_without_iteration.any():
        bad_indices = summary.loc[solved_without_iteration, "csv_index"].tolist()
        raise ValueError(
            "Solved tasks are missing first_success_iteration: "
            f"{bad_indices}"
        )

    configured_iterations = config.get("max_iterations")
    if configured_iterations is None:
        configured_iterations = int(evaluations["iteration"].max()) + 1
    max_iterations = int(configured_iterations)
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive.")

    task_iterations = aggregate_task_iterations(evaluations.copy())
    summary_indices = set(summary["csv_index"].tolist())
    evaluation_indices = set(task_iterations["csv_index"].tolist())
    available_indices = sorted(summary_indices | evaluation_indices)
    if not available_indices:
        raise ValueError(f"{run_directory} does not contain any task results.")

    missing_summary_indices = sorted(evaluation_indices - summary_indices)
    if missing_summary_indices:
        inferred_records = []
        has_confirmation_column = "confirmed_feasible" in evaluations.columns
        if has_confirmation_column:
            evaluations["confirmed_feasible"] = evaluations[
                "confirmed_feasible"
            ].map(parse_bool)
        for csv_index in missing_summary_indices:
            confirmed_iterations = pd.Series(dtype=float)
            if has_confirmation_column:
                task_rows = evaluations[evaluations["csv_index"].eq(csv_index)]
                confirmed_iterations = task_rows.loc[
                    task_rows["confirmed_feasible"], "iteration"
                ]
            solved = not confirmed_iterations.empty
            inferred_records.append(
                {
                    "csv_index": csv_index,
                    "status": "completed" if solved else "incomplete",
                    "solved": solved,
                    "first_success_iteration": (
                        int(confirmed_iterations.min()) if solved else np.nan
                    ),
                }
            )
        inferred_summary = pd.DataFrame.from_records(inferred_records)
        summary = pd.concat([summary, inferred_summary], ignore_index=True)
    summary = summary.sort_values("csv_index").reset_index(drop=True)

    fixed_task_iterations = build_fixed_cohort(
        task_iterations,
        summary,
        max_iterations,
    )
    iteration_index = pd.Index(range(max_iterations), name="iteration")
    metric_means = fixed_task_iterations.groupby("iteration")[
        list(METRIC_LABELS)
    ].mean().reindex(iteration_index)
    missing_iteration_rows = int(
        fixed_task_iterations[list(METRIC_LABELS)].isna().all(axis=1).sum()
    )

    success_curve = []
    valid_success = (
        summary["solved"]
        & summary["first_success_iteration"].notna()
    )
    available_tasks = len(available_indices)
    for iteration in iteration_index:
        success_curve.append(
            float(
                (
                    valid_success
                    & (summary["first_success_iteration"] <= iteration)
                ).sum()
                / available_tasks
            )
        )

    return {
        "directory": run_directory,
        "config": config,
        "summary": summary,
        "expected_tasks": expected_tasks,
        "available_tasks": available_tasks,
        "missing_summary_indices": missing_summary_indices,
        "missing_iteration_rows": missing_iteration_rows,
        "max_iterations": max_iterations,
        "metric_means": metric_means,
        "success_curve": pd.Series(success_curve, index=iteration_index),
    }


def validate_repetitions(runs):
    """Ensure supplied directories are repetitions of one condition."""
    reference = runs[0]
    fields = [
        "manipulation_mode",
        "condition",
        "retrieval_enabled",
        "prompt_sha256",
        "max_iterations",
    ]
    mismatches = []
    for run in runs[1:]:
        for field in fields:
            reference_value = (
                reference["max_iterations"]
                if field == "max_iterations"
                else reference["config"].get(field)
            )
            run_value = (
                run["max_iterations"]
                if field == "max_iterations"
                else run["config"].get(field)
            )
            if run_value != reference_value:
                mismatches.append(
                    f"{run['directory'].name}: {field}={run_value!r} "
                    f"(expected {reference_value!r})"
                )
    if mismatches:
        raise ValueError(
            "The supplied directories are not repetitions of the same "
            "condition:\n" + "\n".join(mismatches)
        )


def summarize_across_runs(runs, value_getter):
    """Return the pointwise mean and sample SD across independent runs."""
    values = pd.concat(
        [value_getter(run).rename(run["directory"].name) for run in runs],
        axis=1,
    )
    mean = values.mean(axis=1, skipna=True)
    if len(runs) > 1:
        spread = values.std(axis=1, ddof=1, skipna=True)
    else:
        spread = pd.Series(np.nan, index=values.index)
    return mean, spread


def plot_line(ax, x, mean, spread, label, color, marker, uncertainty):
    """Draw one metric and omit undefined single-run error bars."""
    valid = mean.notna()
    x_values = np.asarray(x)[valid.to_numpy()]
    y_values = mean.loc[valid].to_numpy(dtype=float)
    y_error = None
    if uncertainty == "sd" and spread.loc[valid].notna().any():
        y_error = spread.loc[valid].fillna(0.0).to_numpy(dtype=float)
    ax.errorbar(
        x_values,
        y_values,
        yerr=y_error,
        fmt=f"{marker}-",
        capsize=3 if y_error is not None else 0,
        linewidth=1,
        capthick=1,
        markersize=4,
        elinewidth=1,
        label=label,
        color=color,
    )


def create_figure(
    runs,
    output_path,
    uncertainty="sd",
    show=True,
    dpi=300,
):
    """Create the three-panel figure and save it without requiring a GUI."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 10,
            "svg.fonttype": "none",
            "axes.spines.right": False,
            "axes.spines.top": False,
        }
    )

    max_iterations = runs[0]["max_iterations"]
    plotted_iterations = np.arange(1, max_iterations + 1)
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(8.27, 2.5),
        constrained_layout=True,
    )

    reachability = [
        ("start_reachable", COLORS["blue"], "o"),
        ("target_reachable", COLORS["red"], "s"),
    ]
    for metric, color, marker in reachability:
        mean, spread = summarize_across_runs(
            runs,
            lambda run, name=metric: run["metric_means"][name],
        )
        plot_line(
            axes[0],
            plotted_iterations,
            mean,
            spread,
            METRIC_LABELS[metric],
            color,
            marker,
            uncertainty,
        )

    operational = [
        ("connected", COLORS["blue"], "o"),
        ("collision_free", COLORS["red"], "s"),
        ("stable", COLORS["orange"], "^"),
    ]
    for metric, color, marker in operational:
        mean, spread = summarize_across_runs(
            runs,
            lambda run, name=metric: run["metric_means"][name],
        )
        plot_line(
            axes[1],
            plotted_iterations,
            mean,
            spread,
            METRIC_LABELS[metric],
            color,
            marker,
            uncertainty,
        )

    success_mean, success_spread = summarize_across_runs(
        runs,
        lambda run: run["success_curve"],
    )
    plot_line(
        axes[2],
        plotted_iterations,
        success_mean,
        success_spread,
        "Confirmed success",
        COLORS["blue"],
        "o",
        uncertainty,
    )

    titles = [
        "Reachability metrics",
        "Operational stability metrics",
        "Cumulative confirmed success",
    ]
    y_labels = [
        "Mean across available tasks",
        "Mean across available tasks",
        "Fraction of available tasks",
    ]
    for panel, (ax, title, y_label) in enumerate(
        zip(axes, titles, y_labels),
        start=1,
    ):
        ax.set_box_aspect(1)
        ax.set_title(title, fontsize=10, pad=8)
        ax.set_xlabel("Iteration")
        ax.set_ylabel(y_label)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xticks(plotted_iterations)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        ax.text(
            -0.18,
            1.08,
            chr(ord("a") + panel - 1),
            transform=ax.transAxes,
            fontsize=11,
            fontweight="bold",
            va="top",
        )

    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    supported_suffixes = {".svg", ".png", ".pdf"}
    if output_path.suffix.lower() not in supported_suffixes:
        raise ValueError(
            f"Output must use one of {sorted(supported_suffixes)}: "
            f"{output_path}"
        )
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", transparent=True)
    if show:
        plt.show()
    plt.close(fig)
    return output_path


def configured_run_directories():
    """Validate the configured CSV list and return its run directories."""
    if not EVALUATION_CSVS:
        raise ValueError("Add at least one sorted.csv path to EVALUATION_CSVS.")
    if UNCERTAINTY not in {"sd", "none"}:
        raise ValueError("UNCERTAINTY must be either 'sd' or 'none'.")
    if DPI < 1:
        raise ValueError("DPI must be positive.")

    run_directories = []
    for configured_path in EVALUATION_CSVS:
        evaluation_path = Path(configured_path).expanduser()
        if not evaluation_path.is_absolute():
            evaluation_path = SCRIPT_DIRECTORY / evaluation_path
        evaluation_path = evaluation_path.resolve()
        if evaluation_path.name != EVALUATION_FILE:
            raise ValueError(
                "Each EVALUATION_CSVS entry must point to a sorted.csv file: "
                f"{evaluation_path}"
            )
        if not evaluation_path.is_file():
            raise FileNotFoundError(
                f"Configured evaluation CSV does not exist: {evaluation_path}"
            )
        run_directories.append(evaluation_path.parent)
    return run_directories


def main():
    run_directories = configured_run_directories()
    runs = [load_run(directory) for directory in run_directories]
    validate_repetitions(runs)

    output_path = Path(OUTPUT_FILE).expanduser()
    if not output_path.is_absolute():
        output_path = SCRIPT_DIRECTORY / output_path

    for run in runs:
        summary = run["summary"]
        solved = int(summary["solved"].sum())
        errors = int(summary["status"].eq("error").sum())
        print(
            f"{run['directory'].name}: {solved}/{run['available_tasks']} "
            f"confirmed available tasks, {errors} errors"
        )
        if run["available_tasks"] != run["expected_tasks"]:
            print(
                "  Warning: run_config.json specifies "
                f"{run['expected_tasks']} tasks; plotting the "
                f"{run['available_tasks']} tasks with existing results."
            )
        if run["missing_summary_indices"]:
            print(
                "  Warning: summary rows are missing for csv_index values "
                f"{run['missing_summary_indices']}; inferring their status "
                "from existing evaluation rows."
            )
        if run["missing_iteration_rows"]:
            print(
                f"  Warning: {run['missing_iteration_rows']} task/iteration "
                "rows are unavailable; each affected mean uses the available "
                "observations only."
            )
    saved_path = create_figure(
        runs,
        output_path,
        uncertainty=UNCERTAINTY,
        show=SHOW_FIGURE,
        dpi=DPI,
    )
    print(f"Figure saved to: {saved_path}")


if __name__ == "__main__":
    main()
