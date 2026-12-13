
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
HISTORIES_FILE = "comparison_histories.csv"
SCHEDULES_FILE = "comparison_schedules.csv"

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

print("\nBaseline Results")
print("----------------")
print(f"Baseline Cost      : {baseline_cost:.4f}")
print(f"Baseline Peak Load : {baseline_peak:.4f}")


# --------------------------------------------------
# Store Results
# --------------------------------------------------

results = []
all_histories = []
all_schedules = []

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
    ga_history = ga_result[3]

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

    # ---------------- Store Histories ----------------

    all_histories.append({
        "Seed": seed,
        "GA": ga_history,
        "MA": ma_history
    })


    # ---------------- Store Final Schedules ----------------

    all_schedules.append({
        "Seed": seed,
        "GA": ga_schedule,
        "MA": ma_schedule
    })


    # ---------------- Print Run Results ----------------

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

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(results)


# --------------------------------------------------
# Save Fitness Histories
# --------------------------------------------------

history_rows = []

for run in all_histories:

    max_length = max(
        len(run["GA"]),
        len(run["MA"])
    )

    for generation in range(max_length):

        ga_fitness = (
            run["GA"][generation]
            if generation < len(run["GA"])
            else ""
        )

        ma_fitness = (
            run["MA"][generation]
            if generation < len(run["MA"])
            else ""
        )

        history_rows.append({
            "Seed": run["Seed"],
            "Generation": generation,
            "GA_Fitness": ga_fitness,
            "MA_Fitness": ma_fitness
        })


with open(HISTORIES_FILE, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "Seed",
            "Generation",
            "GA_Fitness",
            "MA_Fitness"
        ]
    )

    writer.writeheader()
    writer.writerows(history_rows)


# --------------------------------------------------
# Save Final Schedules
# --------------------------------------------------

schedule_rows = []

for run in all_schedules:

    for algorithm in ["GA", "MA"]:

        schedule = run[algorithm]

        for appliance_name, hours in schedule.items():

            schedule_rows.append({
                "Seed": run["Seed"],
                "Algorithm": algorithm,
                "Appliance": appliance_name,
                "Schedule": str(hours)
            })


with open(SCHEDULES_FILE, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "Seed",
            "Algorithm",
            "Appliance",
            "Schedule"
        ]
    )

    writer.writeheader()
    writer.writerows(schedule_rows)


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

        values = [
            row[metric]
            for row in algorithm_results
        ]

        avg = statistics.mean(values)

        std = (
            statistics.stdev(values)
            if len(values) > 1
            else 0.0
        )

        print(
            f"{metric:18s}: "
            f"Average = {avg:.4f} | "
            f"Std = {std:.4f}"
        )


# --------------------------------------------------
# Final Message
# --------------------------------------------------

print("\n" + "=" * 75)
print("FILES SAVED SUCCESSFULLY:")
print(f"- {RESULTS_FILE}")
print(f"- {HISTORIES_FILE}")
print(f"- {SCHEDULES_FILE}")
print("=" * 75)
