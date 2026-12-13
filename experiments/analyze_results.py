
import csv
import statistics
from pathlib import Path
from typing import Iterable, Mapping

from experiment_config import (
    N_RUNS,
    PROCESSED_RESULTS_DIR,
    RAW_RESULTS_DIR,
)

ALGORITHMS = ("GA", "MA")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as input_file:
        return list(csv.DictReader(input_file))


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        raise ValueError("Cannot calculate a mean for an empty result set")
    return statistics.mean(values)


def _percentage_reduction(baseline: float, optimized: float) -> float:
    if baseline == 0:
        raise ValueError(
            "Percentage reduction is undefined when the baseline is zero"
        )
    return (baseline - optimized) / baseline * 100.0


def _write_rows(path: Path, fields: tuple[str, ...], rows: Iterable[Mapping]):
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def analyze_results(
    run_results_path: Path = RAW_RESULTS_DIR / "run_results.csv",
    output_dir: Path = PROCESSED_RESULTS_DIR,
) -> Path:
    """Write per-algorithm statistics to the processed results directory."""
    records = _read_csv(run_results_path)
    if not records:
        raise ValueError(f"No run records found in {run_results_path}")

    summary_rows = []
    for algorithm in ALGORITHMS:
        algorithm_rows = [
            row for row in records if row["algorithm"] == algorithm
        ]
        if len(algorithm_rows) != N_RUNS:
            raise ValueError(
                f"Expected {N_RUNS} {algorithm} runs, found "
                f"{len(algorithm_rows)}"
            )

        fitness = [float(row["best_final_fitness"]) for row in algorithm_rows]
        costs = [float(row["electricity_cost"]) for row in algorithm_rows]
        peaks = [
            float(row["peak_grid_demand_kw"]) for row in algorithm_rows
        ]
        times = [
            float(row["execution_time_seconds"]) for row in algorithm_rows
        ]
        baseline_costs = {
            float(row["baseline_electricity_cost"]) for row in algorithm_rows
        }
        baseline_peaks = {
            float(row["baseline_peak_grid_demand_kw"])
            for row in algorithm_rows
        }
        if len(baseline_costs) != 1 or len(baseline_peaks) != 1:
            raise ValueError(
                "All runs must use the same baseline cost and peak demand"
            )
        baseline_cost = baseline_costs.pop()
        baseline_peak = baseline_peaks.pop()

        summary = {
            "algorithm": algorithm,
            "run_count": len(algorithm_rows),
            "mean_fitness": _mean(fitness),
            "best_fitness": min(fitness),
            "worst_fitness": max(fitness),
            "fitness_std_dev": statistics.stdev(fitness),
            "mean_electricity_cost": _mean(costs),
            "best_electricity_cost": min(costs),
            "mean_peak_grid_demand_kw": _mean(peaks),
            "mean_execution_time_seconds": _mean(times),
            "execution_time_std_dev_seconds": statistics.stdev(times),
            "baseline_electricity_cost": baseline_cost,
            "baseline_peak_grid_demand_kw": baseline_peak,
            "cost_reduction_pct": _percentage_reduction(
                baseline_cost, _mean(costs)
            ),
            "peak_demand_reduction_pct": _percentage_reduction(
                baseline_peak, _mean(peaks)
            ),
        }
        summary_rows.append(summary)

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.csv"
    summary_fields = tuple(summary_rows[0].keys())
    _write_rows(summary_path, summary_fields, summary_rows)
    return summary_path


if __name__ == "__main__":
    print(f"Saved statistics to {analyze_results()}")
