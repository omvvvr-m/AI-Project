import json
import numpy as np 
import random
from data_loader import load_data, allowed_hours, valid_starts, baseline_hours
# NEW: Keep simulate for detailed schedule evaluation.
from simulator import simulate
# NEW: Use the fitness function implemented in Simulator.py.
from simulator import fitness as simulator_fitness
# from MA import local_search

# NEW: Fast evaluator (shared with MA.py)
class FastEvaluator:
    def __init__(self, appliances, peak_weight=2.0,
                 app_csv="appliances_profile.csv",
                 grid_csv="grid_and_solar_profile.csv"):
        _, grid = load_data(app_csv=app_csv, grid_csv=grid_csv)
        self.power = [a["power"] for a in appliances]
        self.solar = grid["Solar_Generation_kW"].to_numpy(dtype=float)
        self.price = grid["Electricity_Price_Per_kWh"].to_numpy(dtype=float)
        self.w = peak_weight
        self.evals = 0

    def vec(self, i, hours):
        """Hourly load vector of appliance i running during `hours`."""
        v = np.zeros(24)
        v[hours] = self.power[i]
        return v

    def load(self, chrom):
        load = np.zeros(24)
        for i, hours in enumerate(chrom):
            load[hours] += self.power[i]
        return load

    def from_load(self, load):
        """Fitness from a total-load vector (counts as one evaluation)."""
        self.evals += 1
        g = np.maximum(load - self.solar, 0.0)
        return float(g @ self.price + self.w * g.max())

    def __call__(self, chrom):
        return self.from_load(self.load(chrom))

def load_appliances_data(app_csv="appliances_profile.csv", grid_csv="grid_and_solar_profile.csv"):
    appliances_df, grid_data = load_data(app_csv=app_csv, grid_csv=grid_csv)
    appliances = []
    for _, row in appliances_df.iterrows():
        item = {
            "name": str(row["Appliance_Name"]),
            "power": float(row["Power_kW"]),
            "duration": int(row["Duration_Hours"]),
            "cycle": str(row["Cycle_Type"]),
            "earliest": int(row["Window_Start"]),
            "latest": int(row["Window_End"]),
            "shiftable": bool(row["Shiftable"]),
            "allowed_hours": allowed_hours(int(row["Window_Start"]), int(row["Window_End"])),
            "baseline_hours": baseline_hours(row),
            "valid_starts": valid_starts(row)
        }
        appliances.append(item)
    return appliances, grid_data

def generate_chromosome(appliances):
    chromosome = []
    for item in appliances:
        if not item["shiftable"]:
            hours = item["baseline_hours"].copy()
        elif item["cycle"] == "Uninterruptible":
            start = random.choice(item["valid_starts"])
            hours = [(start + i) % 24 for i in range(item["duration"])]
        else:
            hours = sorted(random.sample(item["allowed_hours"], item["duration"]))
        chromosome.append(hours)
    return chromosome

def chromosome_to_schedule(chromosome, appliances):
    return {
        appliance["name"]: chromosome[i].copy()
        for i, appliance in enumerate(appliances)
    }

def create_initial_population(population_size, appliances):
    return [generate_chromosome(appliances) for _ in range(population_size)]

# OLD:
# def calculate_fitness(chromosome, appliances, peak_weight):
#     schedule = chromosome_to_schedule(chromosome, appliances)
#     results = simulate(schedule)
#     total_cost = float(results["Hourly_Cost"].sum())
#     peak_load = float(results["Grid_Demand_kW"].max())
#     return total_cost + (peak_weight * peak_load)

# NEW: Calculate fitness through Simulator.py instead of calculating it here.
def calculate_fitness(
    chromosome,
    appliances,
    peak_weight=2.0,
    app_csv="appliances_profile.csv",
    grid_csv="grid_and_solar_profile.csv"
):

    schedule = chromosome_to_schedule(chromosome, appliances)
    return simulator_fitness(
        schedule,
        peak_weight=peak_weight,
        app_csv=app_csv,
        grid_csv=grid_csv
    )

# OLD:
# def selection(population, appliances, peak_weight, tournament_size=3):
#     competitors = random.sample(population, min(tournament_size, len(population)))
#     best = min(
#         competitors,
#         key=lambda chrom: calculate_fitness(chrom, appliances, peak_weight)
#     )
#     return [hours.copy() for hours in best]

# NEW: Use previously calculated fitness values to avoid repeated calculations.
def selection(population, fits, tournament_size=3):

    indices = random.sample(
        range(len(population)),
        min(tournament_size, len(population))
    )
    best_idx = min(indices, key=lambda i: fits[i])
    return [hours.copy() for hours in population[best_idx]]

def crossover(parent1, parent2):
    if len(parent1) < 2:
        return [h.copy() for h in parent1], [h.copy() for h in parent2]

    point = random.randint(1, len(parent1) - 1)
    child1 = [h.copy() for h in parent1[:point]] + [h.copy() for h in parent2[point:]]
    child2 = [h.copy() for h in parent2[:point]] + [h.copy() for h in parent1[point:]]
    return child1, child2

def mutation(child, appliances, mutation_rate=0.20):
    child = [hours.copy() for hours in child]
    for i, item in enumerate(appliances):
        if random.random() >= mutation_rate or not item["shiftable"]:
            continue
        if item["cycle"] == "Uninterruptible":
            start = random.choice(item["valid_starts"])
            child[i] = [(start + j) % 24 for j in range(item["duration"])]
        else:
            child[i] = sorted(random.sample(item["allowed_hours"], item["duration"]))
    return child

# OLD:
# def run_genetic_algorithm(appliances, population_size=50, generations=100,
#                           peak_weight=2.0, mutation_rate=0.20,
#                           use_local_search=True):


# NEW: Add MA configuration, scenario files, and reproducibility settings.
def run_genetic_algorithm(
    appliances,
    population_size=50,
    generations=100,
    peak_weight=2.0,
    mutation_rate=0.20,
    # use_local_search=True,
    # ls_rate=0.5,
    # ls_iterations=20,
    # max_shift=6,
    app_csv="appliances_profile.csv",
    grid_csv="grid_and_solar_profile.csv",
    seed=None
):
    # NEW: Set the random seed when provided.
    if seed is not None:
        random.seed(seed)

    # NEW: Use the same fast evaluator as the MA.
    fitness_func = FastEvaluator(appliances, peak_weight, app_csv, grid_csv)

    # OLD:
    # from MA import local_search
    # The function is already imported at the top of this file.

    population = create_initial_population(population_size, appliances)

    best_chromosome = None
    best_fitness = float("inf")
    history = []
    # 
    gen_stats = []
    for _ in range(generations):

        # OLD:
        # for chromosome in population:
        #     fitness = calculate_fitness(chromosome, appliances, peak_weight)
        #     if fitness < best_fitness:
        #         best_fitness = fitness
        #         best_chromosome = [hours.copy() for hours in chromosome]

        # NEW: Calculate fitness once for every chromosome in the generation.
        fits = [fitness_func(chromosome) for chromosome in population]
        # 
        gen_stats.append({
            "best": float(min(fits)),
            "mean": float(np.mean(fits)),
            "worst": float(max(fits))
        })
        for chromosome, fit in zip(population, fits):
            if fit < best_fitness:
                best_fitness = fit
                best_chromosome = [hours.copy() for hours in chromosome]
        history.append(best_fitness)

        # Keep the best chromosome using elitism.
        new_population = [[hours.copy() for hours in best_chromosome]]
        while len(new_population) < population_size:

            # OLD:
            # parent1 = selection(population, appliances, peak_weight)
            # parent2 = selection(population, appliances, peak_weight)

            # NEW: Reuse the fitness values calculated above.
            parent1 = selection(population, fits)
            parent2 = selection(population, fits)

            child1, child2 = crossover(parent1, parent2)
            child1 = mutation(child1, appliances, mutation_rate)
            child2 = mutation(child2, appliances, mutation_rate)

            # OLD:
            # if use_local_search:
            #     child1 = local_search(child1, appliances, peak_weight)
            #     child2 = local_search(child2, appliances, peak_weight)

            # NEW: Apply local search independently to each child.
            # MA must accept fitness_func instead of the old evaluator object.
            # if use_local_search and random.random() < ls_rate:
            #     child1 = local_search(
            #         child1,
            #         appliances,
            #         fitness_func,
            #         ls_iterations,
            #         max_shift
            #     )

            # if use_local_search and random.random() < ls_rate:
            #     child2 = local_search(
            #         child2,
            #         appliances,
            #         fitness_func,
            #         ls_iterations,
            #         max_shift
            #     )

            new_population.append(child1)
            if len(new_population) < population_size:
                new_population.append(child2)
        population = new_population

    # OLD:
    # for chromosome in population:
    #     fitness = calculate_fitness(chromosome, appliances, peak_weight)
    #     if fitness < best_fitness:
    #         best_fitness = fitness
    #         best_chromosome = [hours.copy() for hours in chromosome]

    # NEW: Evaluate the final population using the same fitness function.
    final_fits = [fitness_func(chromosome) for chromosome in population]
    for chromosome, fit in zip(population, final_fits):
        if fit < best_fitness:
            best_fitness = fit
            best_chromosome = [hours.copy() for hours in chromosome]

    history.append(best_fitness)
    best_schedule = chromosome_to_schedule(best_chromosome, appliances)

    # NEW: validate once with the real simulator (official value, same as MA).
    best_fitness = calculate_fitness(
        best_chromosome, appliances, peak_weight, app_csv, grid_csv
    )

    with open("ga_population_log.json", "w", encoding="utf-8") as f:
        json.dump(gen_stats, f, indent=2)
    return best_chromosome, best_schedule, best_fitness, history 

# Keep detailed evaluation for cost and peak-load comparison.
def evaluate_schedule(
    schedule,
    app_csv="appliances_profile.csv",
    grid_csv="grid_and_solar_profile.csv"
):
    results = simulate(
        schedule,
        app_csv=app_csv,
        grid_csv=grid_csv
    )

    total_cost = float(results["Hourly_Cost"].sum())
    peak_load = float(results["Grid_Demand_kW"].max())
    return results, total_cost, peak_load 

if __name__ == "__main__":
    POPULATION_SIZE = 30
    GENERATIONS = 50
    PEAK_WEIGHT = 2.0
    print("Loading appliances and grid data...")

    appliances, _ = load_appliances_data()
    baseline_schedule = {
        item["name"]: item["baseline_hours"].copy()
        for item in appliances
    }
    _, base_cost, base_peak = evaluate_schedule(baseline_schedule)

    print(f"Running Genetic Algorithm (Pop: {POPULATION_SIZE}, Gen: {GENERATIONS})...\n")

    best_chrom, best_schedule, best_fitness, history = run_genetic_algorithm(
        appliances=appliances,
        population_size=POPULATION_SIZE,
        generations=GENERATIONS,
        peak_weight=PEAK_WEIGHT
    )

    sim_results, ga_cost, ga_peak = evaluate_schedule(best_schedule)

    print("=" * 50)
    print("COMPARISON RESULTS (BASELINE vs GA)")
    print("=" * 50)
    print(f"Baseline Cost      : {base_cost:.2f} | Peak Load: {base_peak:.2f} kW")
    print(f"GA Optimized Cost  : {ga_cost:.2f} | Peak Load: {ga_peak:.2f} kW")
    print(f"Cost Saving        : {base_cost - ga_cost:.2f} ({((base_cost - ga_cost) / base_cost) * 100:.1f}%)")
    print(f"Best GA Fitness    : {best_fitness:.2f}")
    print("=" * 50)
    print("\nOPTIMIZED APPLIANCE SCHEDULE (Hours):")

    for app_name, hours in best_schedule.items():
        print(f"  - {app_name:22s}: {hours}")
