import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import sys

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_loader import load_data
from simulator import validate_schedule

DEFAULT_RUN_RESULTS = PROJECT_ROOT / "results" / "raw" / "run_results.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "figures"


def _read_run_rows(path):
    with path.open("r", newline="", encoding="utf-8") as input_file:
        return list(csv.DictReader(input_file))


def _find_best_run(run_rows, algorithm):
    candidates = [
        row for row in run_rows
        if row["algorithm"].upper() == algorithm.upper()
    ]
    if not candidates:
        raise ValueError(f"No runs found for algorithm {algorithm}")
    return min(
        candidates,
        key=lambda row: (
            float(row["best_final_fitness"]),
            int(row["run_id"]),
        ),
    )


def _consecutive_segments(hours, uninterruptible):
    unique_hours = sorted(set(int(hour) for hour in hours))
    if not unique_hours:
        return []

    if uninterruptible:
        # Represent each uninterruptible schedule as one circular segment.
        # Search for the largest gap, because a schedule that wraps midnight
        # must be split only for the left- and right-edge bars.
        if len(unique_hours) == 1:
            start = unique_hours[0]
            return [(start, start + 1)]

        if len(unique_hours) > 1:
            circular = sorted(unique_hours)
            gaps = [
                ((circular[(index + 1) % len(circular)] - circular[index]) % 24, index)
                for index in range(len(circular))
            ]
            largest_gap, gap_index = max(gaps)
            if largest_gap > 1:
                start_index = (gap_index + 1) % len(circular)
                ordered = []
                for offset in range(len(circular)):
                    ordered.append(circular[(start_index + offset) % len(circular)])
                if ordered[0] > ordered[-1]:
                    first_end = ordered[-1] + 1
                    return [(ordered[0], 24), (0, first_end)]
                return [(ordered[0], ordered[-1] + 1)]

        return [(unique_hours[0], unique_hours[-1] + 1)]

    segments = []
    segment_start = unique_hours[0]
    previous = unique_hours[0]
    for hour in unique_hours[1:]:
        if hour == previous + 1:
            previous = hour
            continue
        segments.append((segment_start, previous + 1))
        segment_start = hour
        previous = hour
    segments.append((segment_start, previous + 1))
    return segments


def create_gantt_chart(
    algorithm,
    run_row,
    schedule,
    appliances,
    output_path,
):
    appliance_names = [
        str(appliance.Appliance_Name)
        for _, appliance in appliances.iterrows()
    ]
    appliance_by_name = {
        str(appliance.Appliance_Name): appliance
        for _, appliance in appliances.iterrows()
    }

    palette = plt.colormaps["tab20"]
    appliance_colors = {
        name: palette(index % 20)
        for index, name in enumerate(appliance_names)
    }

    fig, axis = plt.subplots(figsize=(12, max(6, len(appliance_names) * 0.72)))
    y_positions = {
        name: len(appliance_names) - index - 1
        for index, name in enumerate(appliance_names)
    }

    for name in appliance_names:
        appliance = appliance_by_name[name]
        uninterruptible = str(appliance.Cycle_Type) == "Uninterruptible"
        segments = _consecutive_segments(schedule[name], uninterruptible)

        for start, end in segments:
            axis.broken_barh(
                [(start, end - start)],
                (y_positions[name] - 0.32, 0.64),
                facecolors=appliance_colors[name],
                edgecolors="black",
                linewidth=0.7,
            )

    axis.set_xlim(0, 24)
    axis.set_ylim(-0.5, len(appliance_names) - 0.5)
    axis.set_yticks(list(y_positions.values()))
    axis.set_yticklabels(appliance_names)
    axis.set_xticks(list(range(0, 25, 2)))
    axis.set_xticklabels([f"{hour:02d}:00" for hour in range(0, 25, 2)])
    axis.set_xlabel("Time of day")
    axis.set_ylabel("Appliance")
    axis.set_title(
        f"{algorithm.upper()} Optimized Appliance Schedule\n"
        f"Best run: {run_row['run_id']} | Seed: {run_row['seed']} | "
        f"Fitness: {float(run_row['best_final_fitness']):.3f}"
    )
    axis.grid(axis="x", linestyle="--", linewidth=0.8, alpha=0.35)
    axis.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.25)
    axis.set_axisbelow(True)

    legend_handles = [
        mpatches.Patch(
            facecolor=appliance_colors[name],
            edgecolor="black",
            label=name,
        )
        for name in appliance_names
    ]
    axis.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=min(4, len(appliance_names)),
        frameon=False,
        fontsize=9,
    )

    fig.tight_layout(rect=(0, 0.08, 1, 1))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def visualize_schedules(run_results_path=None, output_dir=None):
    run_results_path = (
        Path(run_results_path).resolve()
        if run_results_path
        else DEFAULT_RUN_RESULTS
    )
    output_dir = (
        Path(output_dir).resolve()
        if output_dir
        else DEFAULT_OUTPUT_DIR
    )

    appliances, _ = load_data(
        app_csv=str(PROJECT_ROOT / "appliances_profile.csv"),
        grid_csv=str(PROJECT_ROOT / "grid_and_solar_profile.csv"),
    )
    run_rows = _read_run_rows(run_results_path)

    output_paths = []
    for algorithm in ("GA", "MA"):
        run_row = _find_best_run(run_rows, algorithm)
        schedule = json.loads(run_row["best_schedule_json"])
        schedule = {
            str(name): [int(hour) for hour in hours]
            for name, hours in schedule.items()
        }

        validate_schedule(appliances, schedule)

        algorithm_path = output_dir / f"{algorithm.lower()}_optimized_gantt.png"
        create_gantt_chart(
            algorithm,
            run_row,
            schedule,
            appliances,
            algorithm_path,
        )
        output_paths.append(algorithm_path)

    return output_paths


def main():
    parser = argparse.ArgumentParser(
        description="Generate GA and MA appliance scheduling Gantt charts"
    )
    parser.add_argument(
        "--run-results",
        type=Path,
        default=DEFAULT_RUN_RESULTS,
        help="CSV containing saved algorithm run results",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for generated Gantt chart PNG files",
    )
    args = parser.parse_args()

    for path in visualize_schedules(args.run_results, args.output_dir):
        print(f"Saved Gantt chart: {path}")


if __name__ == "__main__":
    main()
