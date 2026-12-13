
import csv
import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiment_config import (
    APPLIANCE_CSV,
    FIGURES_DIR,
    GENERATIONS,
    GRID_CSV,
    N_RUNS,
    PROJECT_ROOT,
    PROCESSED_RESULTS_DIR,
    RAW_RESULTS_DIR,
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_loader import baseline_hours, load_data
from simulator import simulate

ALGORITHMS = ("GA", "MA")


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as input_file:
        return list(csv.DictReader(input_file))


def _save_figure(figure, path: Path) -> None:
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def _plot_fitness_comparison(summary_rows: list[dict[str, str]]) -> Path:
    means = [float(row["mean_fitness"]) for row in summary_rows]
    deviations = [float(row["fitness_std_dev"]) for row in summary_rows]

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.bar(
        ALGORITHMS,
        means,
        yerr=deviations,
        capsize=6,
        color=("#4472C4", "#ED7D31"),
        label="Mean fitness ± standard deviation",
    )
    axis.set_title("Final Fitness Comparison Across Independent Runs")
    axis.set_xlabel("Algorithm")
    axis.set_ylabel("Best final fitness (lower is better)")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    path = FIGURES_DIR / "fitness_comparison.png"
    _save_figure(figure, path)
    return path


def _plot_execution_time(summary_rows: list[dict[str, str]]) -> Path:
    means = [
        float(row["mean_execution_time_seconds"]) for row in summary_rows
    ]
    deviations = [
        float(row["execution_time_std_dev_seconds"])
        for row in summary_rows
    ]

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.bar(
        ALGORITHMS,
        means,
        yerr=deviations,
        capsize=6,
        color=("#4472C4", "#ED7D31"),
        label="Mean time ± standard deviation",
    )
    axis.set_title("Algorithm Execution Time")
    axis.set_xlabel("Algorithm")
    axis.set_ylabel("Execution time (seconds)")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    path = FIGURES_DIR / "execution_time_comparison.png"
    _save_figure(figure, path)
    return path


def _plot_convergence(convergence_rows: list[dict[str, str]]) -> Path:
    grouped: dict[str, dict[int, list[float]]] = {
        algorithm: {} for algorithm in ALGORITHMS
    }
    for row in convergence_rows:
        algorithm = row["algorithm"]
        generation = int(row["generation"])
        grouped[algorithm].setdefault(generation, []).append(
            float(row["best_so_far_fitness"])
        )

    figure, axis = plt.subplots(figsize=(9, 5))
    styles = {"GA": ("-", "o"), "MA": ("--", "s")}
    for algorithm in ALGORITHMS:
        generations = sorted(grouped[algorithm])
        if generations != list(range(GENERATIONS + 1)):
            raise ValueError(
                f"{algorithm} convergence history must cover generations "
                f"0 through {GENERATIONS}"
            )
        means = []
        for generation in generations:
            values = grouped[algorithm][generation]
            if len(values) != N_RUNS:
                raise ValueError(
                    f"Expected {N_RUNS} {algorithm} histories at generation "
                    f"{generation}, found {len(values)}"
                )
            means.append(statistics.mean(values))
        line_style, marker = styles[algorithm]
        axis.plot(
            generations,
            means,
            linestyle=line_style,
            marker=marker,
            markevery=max(1, GENERATIONS // 10),
            label=algorithm,
        )

    axis.set_title("Mean Best-So-Far Fitness by Generation")
    axis.set_xlabel("Generation number")
    axis.set_ylabel("Mean best-so-far fitness")
    axis.legend()
    axis.grid(alpha=0.25)
    path = FIGURES_DIR / "convergence_curves.png"
    _save_figure(figure, path)
    return path


def _best_schedule(
    run_rows: list[dict[str, str]], algorithm: str
) -> dict[str, list[int]]:
    candidates = [row for row in run_rows if row["algorithm"] == algorithm]
    if not candidates:
        raise ValueError(f"No {algorithm} run results to plot")
    best_run = min(candidates, key=lambda row: float(row["best_final_fitness"]))
    schedule = json.loads(best_run["best_schedule_json"])
    return {name: list(hours) for name, hours in schedule.items()}


def _plot_grid_demand(run_rows: list[dict[str, str]]) -> Path:
    appliances, _ = load_data(
        app_csv=str(APPLIANCE_CSV),
        grid_csv=str(GRID_CSV),
    )
    baseline_schedule = {
        str(appliance["Appliance_Name"]): baseline_hours(appliance)
        for _, appliance in appliances.iterrows()
    }

    profiles = {
        "Baseline": simulate(
            baseline_schedule,
            app_csv=str(APPLIANCE_CSV),
            grid_csv=str(GRID_CSV),
        )["Grid_Demand_kW"].to_numpy()
    }
    for algorithm in ALGORITHMS:
        schedule = _best_schedule(run_rows, algorithm)
        profiles[algorithm] = simulate(
            schedule,
            app_csv=str(APPLIANCE_CSV),
            grid_csv=str(GRID_CSV),
        )["Grid_Demand_kW"].to_numpy()

    if any(len(profile) != 24 for profile in profiles.values()):
        raise ValueError("Each grid-demand profile must contain 24 hourly values")

    figure, axis = plt.subplots(figsize=(10, 5))
    hours = list(range(24))
    styles = {
        "Baseline": ("-", "#666666"),
        "GA": ("--", "#4472C4"),
        "MA": ("-.", "#ED7D31"),
    }
    for label, profile in profiles.items():
        line_style, color = styles[label]
        axis.plot(
            hours,
            profile,
            linestyle=line_style,
            marker="o",
            markersize=3,
            color=color,
            label=label,
        )
    axis.set_title("Hourly Grid Demand Before and After Optimization")
    axis.set_xlabel("Hour of day")
    axis.set_ylabel("Grid demand (kW)")
    axis.set_xticks(hours)
    axis.legend()
    axis.grid(alpha=0.25)
    path = FIGURES_DIR / "grid_demand_comparison.png"
    _save_figure(figure, path)
    return path


def visualize_results() -> list[Path]:
    """Generate all requested plots from saved results and project simulation."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    summary_rows = _read_rows(PROCESSED_RESULTS_DIR / "summary.csv")
    if [row["algorithm"] for row in summary_rows] != list(ALGORITHMS):
        raise ValueError("Summary must contain exactly GA and MA rows")
    convergence_rows = _read_rows(
        RAW_RESULTS_DIR / "convergence_results.csv"
    )
    run_rows = _read_rows(RAW_RESULTS_DIR / "run_results.csv")
    return [
        _plot_fitness_comparison(summary_rows),
        _plot_execution_time(summary_rows),
        _plot_convergence(convergence_rows),
        _plot_grid_demand(run_rows),
    ]


if __name__ == "__main__":
    for figure_path in visualize_results():
        print(f"Saved figure to {figure_path}")
