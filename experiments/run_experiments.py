
import random
import sys
import time
import argparse
from pathlib import Path
from typing import Callable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import GA
import MA
import simulator
from data_loader import load_data
from experiment_config import (
    APPLIANCE_CSV,
    FIGURES_DIR,
    GENERATIONS,
    GRID_CSV,
    MA_LOCAL_SEARCH_ITERATIONS,
    MA_LOCAL_SEARCH_RATE,
    MA_MAX_SHIFT,
    MUTATION_RATE,
    N_RUNS,
    PEAK_PENALTY_WEIGHT,
    POPULATION_SIZE,
    RANDOM_SEEDS,
    RAW_RESULTS_DIR,
    RESULTS_DIR,
)


def _resolve_input(path: str | Path) -> Path:
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    return resolved.resolve()


def _cached_loader(
    appliances_data,
    grid_data,
) -> Callable:
    expected_app_path = APPLIANCE_CSV.resolve()
    expected_grid_path = GRID_CSV.resolve()

    def load_cached_data(
        app_csv=APPLIANCE_CSV,
        grid_csv=GRID_CSV,
    ):
        if (
            _resolve_input(app_csv) != expected_app_path
            or _resolve_input(grid_csv) != expected_grid_path
        ):
            raise ValueError(
                "The experiment requested data outside its configured "
                "scenario"
            )
        return appliances_data.copy(deep=True), grid_data.copy(deep=True)

    return load_cached_data


def _run_algorithm_experiments() -> tuple[list[dict], list[dict], float, float]:
    # Read and validate the selected scenario exactly once before timing.
    appliance_data, grid_data = load_data(
        app_csv=str(APPLIANCE_CSV),
        grid_csv=str(GRID_CSV),
    )
    cached_loader = _cached_loader(appliance_data, grid_data)

    # Existing functions imported load_data directly into these modules.
    # Replace only those module-level bindings for this process so their
    # timed evaluations use the already-loaded, identical scenario frames.
    original_loaders = (
        GA.load_data,
        MA.load_data,
        simulator.load_data,
    )
    GA.load_data = cached_loader
    MA.load_data = cached_loader
    simulator.load_data = cached_loader
    try:
        appliances, _ = GA.load_appliances_data(
            app_csv=str(APPLIANCE_CSV),
            grid_csv=str(GRID_CSV),
        )
        baseline_schedule = {
            appliance["name"]: appliance["baseline_hours"].copy()
            for appliance in appliances
        }
        baseline_results = simulator.simulate(
            baseline_schedule,
            app_csv=str(APPLIANCE_CSV),
            grid_csv=str(GRID_CSV),
        )
        baseline_cost = float(baseline_results["Hourly_Cost"].sum())
        baseline_peak = float(
            baseline_results["Grid_Demand_kW"].max()
        )

        run_results = []
        convergence_results = []
        for run_id, seed in enumerate(RANDOM_SEEDS, start=1):
            for algorithm in ("GA", "MA"):
                simulator.SIMULATION_CACHE.clear()
                random.seed(seed)
                np.random.seed(seed)
                start_time = time.perf_counter()
                if algorithm == "GA":
                    (
                        _chromosome,
                        best_schedule,
                        best_fitness,
                        history,
                    ) = GA.run_genetic_algorithm(
                        appliances=appliances,
                        population_size=POPULATION_SIZE,
                        generations=GENERATIONS,
                        peak_weight=PEAK_PENALTY_WEIGHT,
                        mutation_rate=MUTATION_RATE,
                        app_csv=str(APPLIANCE_CSV),
                        grid_csv=str(GRID_CSV),
                        seed=seed,
                    )
                else:
                    (
                        _chromosome,
                        best_schedule,
                        best_fitness,
                        history,
                    ) = MA.run_memetic_algorithm(
                        appliances=appliances,
                        population_size=POPULATION_SIZE,
                        generations=GENERATIONS,
                        peak_weight=PEAK_PENALTY_WEIGHT,
                        mutation_rate=MUTATION_RATE,
                        ls_rate=MA_LOCAL_SEARCH_RATE,
                        ls_iterations=MA_LOCAL_SEARCH_ITERATIONS,
                        max_shift=MA_MAX_SHIFT,
                        app_csv=str(APPLIANCE_CSV),
                        grid_csv=str(GRID_CSV),
                        seed=seed,
                        patience=0,
                    )
                elapsed_seconds = time.perf_counter() - start_time

                if len(history) != GENERATIONS + 1:
                    raise ValueError(
                        f"{algorithm} run {run_id} returned "
                        f"{len(history)} history points; expected "
                        f"{GENERATIONS + 1}"
                    )
                if any(
                    later > earlier + 1e-12
                    for earlier, later in zip(history, history[1:])
                ):
                    raise ValueError(
                        f"{algorithm} run {run_id} history is not "
                        "best-so-far fitness"
                    )

                # Final metrics use the project simulator, outside the timer.
                simulated = simulator.simulate(
                    best_schedule,
                    app_csv=str(APPLIANCE_CSV),
                    grid_csv=str(GRID_CSV),
                )
                total_cost = float(simulated["Hourly_Cost"].sum())
                peak_demand = float(simulated["Grid_Demand_kW"].max())
                validated_fitness = simulator.fitness(
                    best_schedule,
                    peak_weight=PEAK_PENALTY_WEIGHT,
                    app_csv=str(APPLIANCE_CSV),
                    grid_csv=str(GRID_CSV),
                )
                if not np.isclose(
                    float(best_fitness),
                    validated_fitness,
                    rtol=1e-9,
                    atol=1e-9,
                ):
                    raise ValueError(
                        f"{algorithm} run {run_id} fitness "
                        f"{best_fitness} does not match simulator fitness "
                        f"{validated_fitness}"
                    )

                run_results.append(
                    {
                        "algorithm": algorithm,
                        "run_id": run_id,
                        "seed": seed,
                        "best_final_fitness": float(best_fitness),
                        "electricity_cost": total_cost,
                        "peak_grid_demand_kw": peak_demand,
                        "execution_time_seconds": elapsed_seconds,
                        "best_schedule_json": best_schedule,
                        "baseline_electricity_cost": baseline_cost,
                        "baseline_peak_grid_demand_kw": baseline_peak,
                    }
                )
                convergence_results.extend(
                    {
                        "algorithm": algorithm,
                        "run_id": run_id,
                        "seed": seed,
                        "generation": generation,
                        "best_so_far_fitness": float(fitness),
                    }
                    for generation, fitness in enumerate(history)
                )
                print(
                    f"Run {run_id:02d}/{N_RUNS} {algorithm} "
                    f"(seed {seed}): fitness={best_fitness:.6f}, "
                    f"time={elapsed_seconds:.3f}s"
                )

        return run_results, convergence_results, baseline_cost, baseline_peak
    finally:
        GA.load_data, MA.load_data, simulator.load_data = original_loaders


def main() -> None:
    parser = argparse.ArgumentParser(description="Run grid scheduling experiments")
    parser.add_argument(
        "--sensitivity",
        action="store_true",
        help="Run the common-parameter OFAT sensitivity experiments",
    )
    parser.add_argument(
        "--gantt",
        action="store_true",
        help="Generate GA and MA appliance scheduling Gantt charts",
    )
    args = parser.parse_args()

    if args.gantt:
        from visualize_schedules import visualize_schedules

        figure_paths = visualize_schedules()
        for figure_path in figure_paths:
            print(f"Saved Gantt chart: {figure_path}")
        return

    if args.sensitivity:
        from parameter_sensitivity import run_sensitivity_experiments
        from visualize_parameter_sensitivity import visualize_sensitivity

        run_path, convergence_path, summary_path = run_sensitivity_experiments()
        figure_paths = visualize_sensitivity()
        print(f"Saved sensitivity run results: {run_path}")
        print(f"Saved sensitivity convergence results: {convergence_path}")
        print(f"Saved sensitivity summary: {summary_path}")
        for figure_path in figure_paths:
            print(f"Saved sensitivity figure: {figure_path}")
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RAW_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    from analyze_results import analyze_results
    from collect_results import save_results
    from visualize_results import visualize_results

    run_results, convergence_results, baseline_cost, baseline_peak = (
        _run_algorithm_experiments()
    )
    run_path, convergence_path = save_results(
        run_results, convergence_results
    )
    summary_path = analyze_results()
    figure_paths = visualize_results()

    print(
        f"\nScenario: {GRID_CSV.name}; baseline cost: {baseline_cost:.6f}; "
        f"baseline peak grid demand: {baseline_peak:.6f} kW"
    )
    print(f"Saved run results: {run_path}")
    print(f"Saved convergence results: {convergence_path}")
    print(f"Saved statistical summary: {summary_path}")
    for figure_path in figure_paths:
        print(f"Saved figure: {figure_path}")


if __name__ == "__main__":
    main()
