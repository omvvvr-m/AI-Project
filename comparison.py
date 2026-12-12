
import time
import statistics
import csv

from GA import load_appliances_data, run_genetic_algorithm, evaluate_schedule
from MA import run_memetic_algorithm


# --------------------------------------------------
# Experiment Settings
# --------------------------------------------------

SEEDS = [42, 10, 20, 30, 40]

POPULATION_SIZE = 30
GENERATIONS = 50
PEAK_WEIGHT = 2.0
MUTATION_RATE = 0.20

RESULTS_FILE = "comparison_results.csv"


# --------------------------------------------------
# Load Data
# --------------------------------------------------

print("Loading appliances and grid data...")

appliances, _ = load_appliances_data()

baseline_schedule = {
    item["name"]: item["baseline_hours"].copy()
    for item in appliances
}

_, baseline_cost, baseline_peak = evaluate_schedule(baseline_schedule)


# --------------------------------------------------
# Store Results
# --------------------------------------------------

results = []


# --------------------------------------------------
# Run Experiments
# --------------------------------------------------

for seed in SEEDS:

    print("\n" + "=" * 55)
    print(f"RUNNING EXPERIMENT WITH SEED: {seed}")
    print("=" * 55)

    # ---------------- GA ----------------

    print("\nRunning Genetic Algorithm...")

    start_time = time.time()

    ga_result = run_genetic_algorithm(
        appliances=appliances,
        population_size=POPULATION_SIZE,
        generations=GENERATIONS,
        peak_weight=PEAK_WEIGHT,
        mutation_rate=MUTATION_RATE,
        seed=seed
    )

    ga_time = time.time() - start_time

    ga_chromosome = ga_result[0]
    ga_schedule = ga_result[1]
    ga_fitness = ga_result[2]

    _, ga_cost, ga_peak = evaluate_schedule(ga_schedule)

    results.append({
        "Seed": seed,
        "Algorithm": "GA",
        "Fitness": ga_fitness,
        "Execution_Time": ga_time,
        "Cost": ga_cost,
        "Peak_Load": ga_peak,
        "Cost_Saving": baseline_cost - ga_cost
    })

    # ---------------- MA ----------------

    print("\nRunning Memetic Algorithm...")

    start_time = time.time()

    ma_chromosome, ma_schedule, ma_fitness, ma_history = (
        run_memetic_algorithm(
            appliances=appliances,
            population_size=POPULATION_SIZE,
            generations=GENERATIONS,
            peak_weight=PEAK_WEIGHT,
            mutation_rate=MUTATION_RATE,
            ls_rate=0.2,
            ls_iterations=10,
            max_shift=6,
            seed=seed
        )
    )

    ma_time = time.time() - start_time

    _, ma_cost, ma_peak = evaluate_schedule(ma_schedule)

    results.append({
        "Seed": seed,
        "Algorithm": "MA",
        "Fitness": ma_fitness,
        "Execution_Time": ma_time,
        "Cost": ma_cost,
        "Peak_Load": ma_peak,
        "Cost_Saving": baseline_cost - ma_cost
    })

    print(f"\nGA Fitness: {ga_fitness:.4f} | Time: {ga_time:.2f}s")
    print(f"MA Fitness: {ma_fitness:.4f} | Time: {ma_time:.2f}s")


# --------------------------------------------------
# Save Detailed Results
# --------------------------------------------------

fieldnames = [
    "Seed",
    "Algorithm",
    "Fitness",
    "Execution_Time",
    "Cost",
    "Peak_Load",
    "Cost_Saving"
]

with open(RESULTS_FILE, "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)


# --------------------------------------------------
# Calculate Summary Statistics
# --------------------------------------------------

print("\n\n" + "=" * 75)
print("FINAL COMPARISON (GA vs MA)")
print("=" * 75)

for algorithm in ["GA", "MA"]:

    algorithm_results = [
        row for row in results
        if row["Algorithm"] == algorithm
    ]

    print(f"\n{algorithm} RESULTS")

    for metric in [
        "Fitness",
        "Execution_Time",
        "Cost",
        "Peak_Load",
        "Cost_Saving"
    ]:

        values = [row[metric] for row in algorithm_results]

        avg = statistics.mean(values)
        std = statistics.stdev(values) if len(values) > 1 else 0.0

        print(
            f"{metric:18s}: "
            f"Average = {avg:.4f} | "
            f"Std = {std:.4f}"
        )

print("\n" + "=" * 75)
print(f"Detailed results saved to: {RESULTS_FILE}")
print("=" * 75)
