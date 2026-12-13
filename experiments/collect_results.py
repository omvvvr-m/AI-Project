
import csv
import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from experiment_config import RAW_RESULTS_DIR

RUN_RESULT_FIELDS = (
    "algorithm",
    "run_id",
    "seed",
    "best_final_fitness",
    "electricity_cost",
    "peak_grid_demand_kw",
    "execution_time_seconds",
    "best_schedule_json",
    "baseline_electricity_cost",
    "baseline_peak_grid_demand_kw",
)
CONVERGENCE_FIELDS = (
    "algorithm",
    "run_id",
    "seed",
    "generation",
    "best_so_far_fitness",
)


def save_results(
    run_results: Sequence[Mapping[str, object]],
    convergence_results: Iterable[Mapping[str, object]],
    output_dir: Path = RAW_RESULTS_DIR,
) -> tuple[Path, Path]:
    """Save one record per execution and one record per history point."""
    output_dir.mkdir(parents=True, exist_ok=True)
    run_path = output_dir / "run_results.csv"
    convergence_path = output_dir / "convergence_results.csv"

    with run_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=RUN_RESULT_FIELDS)
        writer.writeheader()
        for result in run_results:
            row = dict(result)
            row["best_schedule_json"] = json.dumps(
                row["best_schedule_json"], sort_keys=True
            )
            writer.writerow(row)

    with convergence_path.open(
        "w", newline="", encoding="utf-8"
    ) as output_file:
        writer = csv.DictWriter(
            output_file, fieldnames=CONVERGENCE_FIELDS
        )
        writer.writeheader()
        writer.writerows(convergence_results)

    return run_path, convergence_path
