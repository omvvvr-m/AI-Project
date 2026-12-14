import csv
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SENSITIVITY_DIR = PROJECT_ROOT / "results" / "sensitivity"
RAW_DIR = SENSITIVITY_DIR / "raw"
PROCESSED_DIR = SENSITIVITY_DIR / "processed"
FIGURES_DIR = SENSITIVITY_DIR / "figures"


def _read_csv(path):
    with path.open("r", newline="", encoding="utf-8") as input_file:
        return list(csv.DictReader(input_file))


def _save(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def _parameter_label(parameter):
    return {
        "population_size": "Population size",
        "mutation_rate": "Mutation rate",
        "generations": "Number of generations",
        "baseline": "Baseline",
    }[parameter]


def _plot_metric(summary_rows, metric, standard_deviation, title, ylabel, filename):
    fig, axis = plt.subplots(figsize=(8, 5))
    styles = {"GA": ("o", "#4472C4"), "MA": ("s", "#ED7D31")}

    for parameter in ("population_size", "mutation_rate", "generations"):
        parameter_rows = [row for row in summary_rows if row["parameter"] == parameter]
        if not parameter_rows:
            continue
        for algorithm in ("GA", "MA"):
            algorithm_rows = [
                row for row in parameter_rows if row["algorithm"] == algorithm
            ]
            if not algorithm_rows:
                continue
            values = sorted(
                algorithm_rows,
                key=lambda row: float(row["parameter_value"]),
            )
            x = [float(row["parameter_value"]) for row in values]
            y = [float(row[metric]) for row in values]
            marker, color = styles[algorithm]
            axis.plot(
                x,
                y,
                marker=marker,
                color=color,
                linewidth=2,
                label=algorithm,
            )

    axis.set_title(title)
    axis.set_xlabel("Parameter value")
    axis.set_ylabel(ylabel)
    axis.grid(alpha=0.25)
    axis.legend()
    return _save(fig, filename)


def _plot_parameter_metric(summary_rows, parameter, metric, title, ylabel, filename):
    fig, axis = plt.subplots(figsize=(8, 5))
    styles = {"GA": ("o-", "#4472C4"), "MA": ("s--", "#ED7D31")}
    rows = [row for row in summary_rows if row["parameter"] == parameter]

    for algorithm in ("GA", "MA"):
        algorithm_rows = [
            row for row in rows if row["algorithm"] == algorithm
        ]
        algorithm_rows.sort(
            key=lambda row: float(row["parameter_value"])
        )
        x = [float(row["parameter_value"]) for row in algorithm_rows]
        y = [float(row[metric]) for row in algorithm_rows]
        style, color = styles[algorithm]
        axis.plot(
            x,
            y,
            style,
            color=color,
            linewidth=2,
            markersize=7,
            label=algorithm,
        )

    axis.set_title(title)
    axis.set_xlabel(_parameter_label(parameter))
    axis.set_ylabel(ylabel)
    axis.grid(alpha=0.25)
    axis.legend()
    return _save(fig, filename)


def _plot_execution_time(summary_rows):
    paths = []
    for parameter, filename, label in (
        ("population_size", "population_size_vs_execution_time.png", "Population size"),
        ("mutation_rate", "mutation_rate_vs_execution_time.png", "Mutation rate"),
        ("generations", "generations_vs_execution_time.png", "Number of generations"),
    ):
        fig, axis = plt.subplots(figsize=(8, 5))
        styles = {"GA": ("o-", "#4472C4"), "MA": ("s--", "#ED7D31")}
        rows = [row for row in summary_rows if row["parameter"] == parameter]

        for algorithm in ("GA", "MA"):
            algorithm_rows = [
                row for row in rows if row["algorithm"] == algorithm
            ]
            algorithm_rows.sort(
                key=lambda row: float(row["parameter_value"])
            )
            x = [float(row["parameter_value"]) for row in algorithm_rows]
            y = [float(row["mean_execution_time_seconds"]) for row in algorithm_rows]
            errors = [
                float(row["execution_time_std_dev_seconds"])
                for row in algorithm_rows
            ]
            style, color = styles[algorithm]
            axis.errorbar(
                x,
                y,
                yerr=errors,
                fmt=style,
                color=color,
                capsize=5,
                linewidth=2,
                markersize=7,
                label=f"{algorithm} (mean ± SD)",
            )

        axis.set_title(f"{label} vs Execution Time")
        axis.set_xlabel(label)
        axis.set_ylabel("Mean execution time (seconds)")
        axis.grid(alpha=0.25)
        axis.legend()
        paths.append(_save(fig, filename))
    return paths


def _plot_convergence(parameter, convergence_rows, filename):
    fig, axis = plt.subplots(figsize=(9, 5))
    parameter_rows = [
        row for row in convergence_rows
        if row["parameter"] == parameter
    ]
    values = sorted({
        float(row["parameter_value"])
        for row in parameter_rows
        if row["parameter_value"] != "default"
    })
    ga_colors = ("#4472C4", "#2CA02C", "#17BECF")
    ma_colors = ("#ED7D31", "#9467BD", "#D62728")
    colors = {
        (algorithm, value): palette[index]
        for index, value in enumerate(values)
        for algorithm, palette in (
            ("GA", ga_colors),
            ("MA", ma_colors),
        )
    }
    markers = {"GA": "o", "MA": "s"}
    line_styles = {"GA": "-", "MA": "--"}

    for algorithm in ("GA", "MA"):
        for value in values:
            matching = [
                row for row in parameter_rows
                if row["algorithm"] == algorithm
                and float(row["parameter_value"]) == value
            ]
            if not matching:
                continue

            grouped = {}
            for row in matching:
                grouped.setdefault(int(row["generation"]), []).append(
                    float(row["best_so_far_fitness"])
                )
            generations = sorted(grouped)
            means = [
                statistics.mean(grouped[generation])
                for generation in generations
            ]
            axis.plot(
                generations,
                means,
                linestyle=line_styles[algorithm],
                marker=markers[algorithm],
                markevery=max(1, len(generations) // 8),
                markersize=4,
                color=colors[(algorithm, value)],
                linewidth=1.8,
                label=f"{algorithm}, {_parameter_label(parameter)}={value:g}",
            )

    axis.set_title(f"Convergence by {_parameter_label(parameter)}")
    axis.set_xlabel("Generation")
    axis.set_ylabel("Mean best-so-far fitness (lower is better)")
    axis.grid(alpha=0.25)
    axis.legend(ncol=2, fontsize=8)
    return _save(fig, filename)


def visualize_sensitivity():
    summary_rows = _read_csv(
        PROCESSED_DIR / "sensitivity_summary.csv"
    )
    convergence_rows = _read_csv(
        RAW_DIR / "sensitivity_convergence_results.csv"
    )
    outputs = []

    for parameter, filename, title in (
        ("population_size", "population_size_vs_mean_fitness.png",
         "Population Size vs Mean Fitness"),
        ("mutation_rate", "mutation_rate_vs_mean_fitness.png",
         "Mutation Rate vs Mean Fitness"),
        ("generations", "generations_vs_mean_fitness.png",
         "Number of Generations vs Mean Fitness"),
    ):
        outputs.append(_plot_parameter_metric(
            summary_rows,
            parameter,
            "mean_final_fitness",
            title,
            "Mean final fitness (lower is better)",
            filename,
        ))

    outputs.extend(_plot_execution_time(summary_rows))

    for parameter, filename in (
        ("population_size", "population_size_convergence.png"),
        ("mutation_rate", "mutation_rate_convergence.png"),
        ("generations", "generations_convergence.png"),
    ):
        outputs.append(
            _plot_convergence(parameter, convergence_rows, filename)
        )

    return outputs


if __name__ == "__main__":
    for path in visualize_sensitivity():
        print(path)
