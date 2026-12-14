import csv
import json
import random
import sys
import time
from pathlib import Path
from statistics import mean, stdev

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
)

SENSITIVITY_DIR = PROJECT_ROOT / "results" / "sensitivity"
RAW_DIR = SENSITIVITY_DIR / "raw"
PROCESSED_DIR = SENSITIVITY_DIR / "processed"
FIGURES_DIR = SENSITIVITY_DIR / "figures"

PARAMETER_VALUES = {
    "population_size": (20, 30, 50),
    "mutation_rate": (0.10, 0.20, 0.30),
    "generations": (25, 50, 75),
}

RUN_FIELDS = (
    "parameter",
    "parameter_value",
    "configuration",
    "algorithm",
    "run_id",
    "seed",
    "best_final_fitness",
    "electricity_cost",
    "peak_grid_demand_kw",
    "execution_time_seconds",
    "baseline_electricity_cost",
    "baseline_peak_grid_demand_kw",
    "ma_adaptive_mutation_active",
    "ma_adaptive_mutation_generations",
    "ma_base_mutation_rate",
    "ma_effective_mutation_rate_mean",
)

CONVERGENCE_FIELDS = (
    "parameter",
    "parameter_value",
    "configuration",
    "algorithm",
    "run_id",
    "seed",
    "generation",
    "best_so_far_fitness",
)

SUMMARY_FIELDS = (
    "parameter",
    "parameter_value",
    "configuration",
    "algorithm",
    "run_count",
    "mean_final_fitness",
    "best_fitness",
    "worst_fitness",
    "fitness_std_dev",
    "mean_electricity_cost",
    "mean_peak_grid_demand_kw",
    "mean_execution_time_seconds",
    "execution_time_std_dev_seconds",
    "ma_adaptive_mutation_run_count",
    "ma_adaptive_mutation_activation_pct",
    "ma_adaptive_mutation_generations_mean",
    "ma_effective_mutation_rate_mean",
)


def _write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _cached_loader(appliances_data, grid_data):
    expected_app_path = APPLIANCE_CSV.resolve()
    expected_grid_path = GRID_CSV.resolve()

    def load_cached_data(app_csv=APPLIANCE_CSV, grid_csv=GRID_CSV):
        from experiment_config import APPLIANCE_CSV as app_default
        from experiment_config import GRID_CSV as grid_default

        if Path(app_csv).resolve() != expected_app_path or Path(grid_csv).resolve() != expected_grid_path:
            raise ValueError("Sensitivity experiments requested a different scenario")
        return appliances_data.copy(deep=True), grid_data.copy(deep=True)

    return load_cached_data


def _build_configurations():
    configurations = []

    for parameter, values in PARAMETER_VALUES.items():
        for value in values:
            if parameter == "population_size":
                population_size = int(value)
                mutation_rate = MUTATION_RATE
                generations = GENERATIONS
            elif parameter == "mutation_rate":
                population_size = POPULATION_SIZE
                mutation_rate = float(value)
                generations = GENERATIONS
            else:
                population_size = POPULATION_SIZE
                mutation_rate = MUTATION_RATE
                generations = int(value)

            if (
                population_size == POPULATION_SIZE
                and mutation_rate == MUTATION_RATE
                and generations == GENERATIONS
            ):
                family_default = True
            else:
                family_default = False

            configurations.append({
                "parameter": parameter,
                "parameter_value": value,
                "configuration": f"{parameter}={value}",
                "population_size": population_size,
                "mutation_rate": mutation_rate,
                "generations": generations,
                "is_default": family_default,
            })

    unique = {}
    for configuration in configurations:
        key = (
            configuration["population_size"],
            configuration["mutation_rate"],
            configuration["generations"],
        )
        unique.setdefault(key, configuration)
    return list(unique.values())


def _ma_adaptive_mutation(history, base_mutation_rate):
    stagnation = 0
    effective_rates = []
    active_generations = 0
    previous = None

    for generation_fitness in history:
        if previous is not None:
            if generation_fitness < previous - 1e-12:
                stagnation = 0
            else:
                stagnation += 1
        effective_rate = min(1.0, base_mutation_rate * 2) if stagnation >= 5 else base_mutation_rate
        effective_rates.append(effective_rate)
        if stagnation >= 5:
            active_generations += 1
        previous = generation_fitness

    return (
        active_generations > 0,
        active_generations,
        mean(effective_rates) if effective_rates else base_mutation_rate,
    )


def _baseline_is_compatible():
    baseline_run_path = PROJECT_ROOT / "results" / "raw" / "run_results.csv"
    baseline_convergence_path = PROJECT_ROOT / "results" / "raw" / "convergence_results.csv"
    if not baseline_run_path.exists() or not baseline_convergence_path.exists():
        return False

    with baseline_run_path.open("r", newline="", encoding="utf-8") as input_file:
        rows = list(csv.DictReader(input_file))

    for algorithm in ("GA", "MA"):
        algorithm_rows = [row for row in rows if row["algorithm"] == algorithm]
        if len(algorithm_rows) != N_RUNS:
            return False
        if {int(row["seed"]) for row in algorithm_rows} != set(RANDOM_SEEDS):
            return False

    with baseline_convergence_path.open("r", newline="", encoding="utf-8") as input_file:
        convergence = list(csv.DictReader(input_file))

    for algorithm in ("GA", "MA"):
        for seed in RANDOM_SEEDS:
            points = [
                row for row in convergence
                if row["algorithm"] == algorithm and int(row["seed"]) == seed
            ]
            generations = [int(row["generation"]) for row in points]
            if sorted(generations) != list(range(GENERATIONS + 1)):
                return False

    return True


def _copy_baseline_to_sensitivity():
    source_run = PROJECT_ROOT / "results" / "raw" / "run_results.csv"
    source_convergence = PROJECT_ROOT / "results" / "raw" / "convergence_results.csv"
    baseline_runs = []
    baseline_convergence = []

    convergence_by_algorithm_seed = {}
    with source_convergence.open("r", newline="", encoding="utf-8") as input_file:
        for row in csv.DictReader(input_file):
            key = (row["algorithm"], int(row["seed"]))
            convergence_by_algorithm_seed.setdefault(key, []).append(
                (int(row["generation"]), float(row["best_so_far_fitness"]))
            )

    with source_run.open("r", newline="", encoding="utf-8") as input_file:
        for row in csv.DictReader(input_file):
            algorithm = row["algorithm"]
            seed = int(row["seed"])
            adaptive_active = ""
            adaptive_generations = ""
            effective_mutation_mean = ""
            if algorithm == "MA":
                history_points = convergence_by_algorithm_seed.get((algorithm, seed), [])
                history = [
                    fitness
                    for _generation, fitness in sorted(history_points)
                ]
                adaptive_active, adaptive_generations, effective_mutation_mean = (
                    _ma_adaptive_mutation(history[:-1], MUTATION_RATE)
                )
            baseline_runs.append({
                "parameter": "baseline",
                "parameter_value": "default",
                "configuration": "default",
                "algorithm": algorithm,
                "run_id": int(row["run_id"]),
                "seed": seed,
                "best_final_fitness": float(row["best_final_fitness"]),
                "electricity_cost": float(row["electricity_cost"]),
                "peak_grid_demand_kw": float(row["peak_grid_demand_kw"]),
                "execution_time_seconds": float(row["execution_time_seconds"]),
                "baseline_electricity_cost": float(row["baseline_electricity_cost"]),
                "baseline_peak_grid_demand_kw": float(row["baseline_peak_grid_demand_kw"]),
                "ma_adaptive_mutation_active": adaptive_active,
                "ma_adaptive_mutation_generations": adaptive_generations,
                "ma_base_mutation_rate": MUTATION_RATE,
                "ma_effective_mutation_rate_mean": effective_mutation_mean,
            })

    with source_convergence.open("r", newline="", encoding="utf-8") as input_file:
        for row in csv.DictReader(input_file):
            baseline_convergence.append({
                "parameter": "baseline",
                "parameter_value": "default",
                "configuration": "default",
                "algorithm": row["algorithm"],
                "run_id": int(row["run_id"]),
                "seed": int(row["seed"]),
                "generation": int(row["generation"]),
                "best_so_far_fitness": float(row["best_so_far_fitness"]),
            })

    return baseline_runs, baseline_convergence


def run_sensitivity_experiments():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    appliance_data, grid_data = load_data(
        app_csv=str(APPLIANCE_CSV),
        grid_csv=str(GRID_CSV),
    )
    cached_loader = _cached_loader(appliance_data, grid_data)

    original_loaders = (
        GA.load_data,
        MA.load_data,
        simulator.load_data,
    )
    GA.load_data = cached_loader
    MA.load_data = cached_loader
    simulator.load_data = cached_loader

    run_rows = []
    convergence_rows = []
    configurations = _build_configurations()

    baseline_compatible = _baseline_is_compatible()
    if baseline_compatible:
        baseline_runs, baseline_convergence = _copy_baseline_to_sensitivity()
        run_rows.extend(baseline_runs)
        convergence_rows.extend(baseline_convergence)
        print("Reusing compatible existing baseline: 60 algorithm executions.")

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
        baseline_peak = float(baseline_results["Grid_Demand_kW"].max())

        for configuration in configurations:
            if baseline_compatible and configuration["is_default"]:
                continue

            population_size = configuration["population_size"]
            mutation_rate = configuration["mutation_rate"]
            generations = configuration["generations"]
            if configuration["is_default"]:
                parameter = "baseline"
                parameter_value = "default"
                configuration_name = "default"
            else:
                parameter = configuration["parameter"]
                parameter_value = configuration["parameter_value"]
                configuration_name = configuration["configuration"]

            for run_id, seed in enumerate(RANDOM_SEEDS, start=1):
                for algorithm in ("GA", "MA"):
                    simulator.SIMULATION_CACHE.clear()
                    random.seed(seed)
                    np.random.seed(seed)

                    start_time = time.perf_counter()
                    if algorithm == "GA":
                        _, best_schedule, best_fitness, history = GA.run_genetic_algorithm(
                            appliances=appliances,
                            population_size=population_size,
                            generations=generations,
                            peak_weight=PEAK_PENALTY_WEIGHT,
                            mutation_rate=mutation_rate,
                            app_csv=str(APPLIANCE_CSV),
                            grid_csv=str(GRID_CSV),
                            seed=seed,
                        )
                        adaptive_active = ""
                        adaptive_generations = ""
                        effective_mutation_mean = ""
                    else:
                        _, best_schedule, best_fitness, history = MA.run_memetic_algorithm(
                            appliances=appliances,
                            population_size=population_size,
                            generations=generations,
                            peak_weight=PEAK_PENALTY_WEIGHT,
                            mutation_rate=mutation_rate,
                            ls_rate=MA_LOCAL_SEARCH_RATE,
                            ls_iterations=MA_LOCAL_SEARCH_ITERATIONS,
                            max_shift=MA_MAX_SHIFT,
                            app_csv=str(APPLIANCE_CSV),
                            grid_csv=str(GRID_CSV),
                            seed=seed,
                            patience=0,
                        )
                        adaptive_active, adaptive_generations, effective_mutation_mean = (
                            _ma_adaptive_mutation(history[:-1], mutation_rate)
                        )
                    elapsed_seconds = time.perf_counter() - start_time

                    simulated = simulator.simulate(
                        best_schedule,
                        app_csv=str(APPLIANCE_CSV),
                        grid_csv=str(GRID_CSV),
                    )
                    electricity_cost = float(simulated["Hourly_Cost"].sum())
                    peak_demand = float(simulated["Grid_Demand_kW"].max())

                    run_rows.append({
                        "parameter": parameter,
                        "parameter_value": parameter_value,
                        "configuration": configuration_name,
                        "algorithm": algorithm,
                        "run_id": run_id,
                        "seed": seed,
                        "best_final_fitness": float(best_fitness),
                        "electricity_cost": electricity_cost,
                        "peak_grid_demand_kw": peak_demand,
                        "execution_time_seconds": elapsed_seconds,
                        "baseline_electricity_cost": baseline_cost,
                        "baseline_peak_grid_demand_kw": baseline_peak,
                        "ma_adaptive_mutation_active": adaptive_active,
                        "ma_adaptive_mutation_generations": adaptive_generations,
                        "ma_base_mutation_rate": mutation_rate,
                        "ma_effective_mutation_rate_mean": effective_mutation_mean,
                    })

                    convergence_rows.extend({
                        "parameter": parameter,
                        "parameter_value": parameter_value,
                        "configuration": configuration_name,
                        "algorithm": algorithm,
                        "run_id": run_id,
                        "seed": seed,
                        "generation": generation,
                        "best_so_far_fitness": float(fitness),
                    } for generation, fitness in enumerate(history))

                    print(
                        f"{configuration_name} {algorithm} "
                        f"run {run_id:02d}/{N_RUNS}: "
                        f"fitness={best_fitness:.6f}, time={elapsed_seconds:.3f}s"
                    )

    finally:
        GA.load_data, MA.load_data, simulator.load_data = original_loaders

    summary_rows = []
    for configuration in configurations:
        if configuration["is_default"]:
            parameter_name = "baseline"
            parameter_value = "default"
            configuration_name = "default"
        else:
            parameter_name = configuration["parameter"]
            parameter_value = configuration["parameter_value"]
            configuration_name = configuration["configuration"]

        for algorithm in ("GA", "MA"):
            records = [
                row for row in run_rows
                if row["configuration"] == configuration_name
                and row["algorithm"] == algorithm
            ]
            if len(records) != N_RUNS:
                raise ValueError(
                    f"Expected {N_RUNS} runs for {configuration_name}/{algorithm}, "
                    f"found {len(records)}"
                )

            fitness = [float(row["best_final_fitness"]) for row in records]
            costs = [float(row["electricity_cost"]) for row in records]
            peaks = [float(row["peak_grid_demand_kw"]) for row in records]
            times = [float(row["execution_time_seconds"]) for row in records]

            ma_records = [
                row for row in records
                if algorithm == "MA" and row["ma_adaptive_mutation_active"] != ""
            ]
            active_rates = [
                bool(row["ma_adaptive_mutation_active"])
                for row in ma_records
            ]
            adaptive_counts = [
                int(row["ma_adaptive_mutation_generations"])
                for row in ma_records
            ]
            effective_rates = [
                float(row["ma_effective_mutation_rate_mean"])
                for row in ma_records
                if row["ma_effective_mutation_rate_mean"] != ""
            ]

            summary_rows.append({
                "parameter": parameter_name,
                "parameter_value": parameter_value,
                "configuration": configuration_name,
                "algorithm": algorithm,
                "run_count": len(records),
                "mean_final_fitness": mean(fitness),
                "best_fitness": min(fitness),
                "worst_fitness": max(fitness),
                "fitness_std_dev": stdev(fitness),
                "mean_electricity_cost": mean(costs),
                "mean_peak_grid_demand_kw": mean(peaks),
                "mean_execution_time_seconds": mean(times),
                "execution_time_std_dev_seconds": stdev(times),
                "ma_adaptive_mutation_run_count": sum(active_rates),
                "ma_adaptive_mutation_activation_pct": (
                    100.0 * sum(active_rates) / len(active_rates)
                    if active_rates else ""
                ),
                "ma_adaptive_mutation_generations_mean": (
                    mean(adaptive_counts) if adaptive_counts else ""
                ),
                "ma_effective_mutation_rate_mean": (
                    mean(effective_rates) if effective_rates else ""
                ),
            })

    run_path = RAW_DIR / "sensitivity_run_results.csv"
    convergence_path = RAW_DIR / "sensitivity_convergence_results.csv"
    summary_path = PROCESSED_DIR / "sensitivity_summary.csv"
    _write_csv(run_path, RUN_FIELDS, run_rows)
    _write_csv(convergence_path, CONVERGENCE_FIELDS, convergence_rows)
    _write_csv(summary_path, SUMMARY_FIELDS, summary_rows)

    return run_path, convergence_path, summary_path


if __name__ == "__main__":
    outputs = run_sensitivity_experiments()
    print("\nSensitivity results:")
    for output in outputs:
        print(output)
