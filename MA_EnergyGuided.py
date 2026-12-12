
import random
import time

import numpy as np

from data_loader import load_data
from GA import (
    create_initial_population,
    generate_chromosome,
    chromosome_to_schedule,
    selection,
    mutation,
    calculate_fitness,
    load_appliances_data,
    evaluate_schedule,
)


# ---------------------------------------------------------------------------
# Fast evaluator (lives in MA.py so GA.py / simulator.py stay untouched)
# ---------------------------------------------------------------------------
class FastEvaluator:
    """Same objective as simulator.fitness (cost + peak_weight * peak grid load)
    but with plain numpy: no DataFrames, no validation, no copies.
    Chromosomes produced by GA/MA operators are feasible by construction;
    the final best schedule is re-checked with the real simulator."""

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


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------
def _circ(a, b):
    d = abs(a - b) % 24
    return min(d, 24 - d)


def uniform_crossover(parent1, parent2):
    """Each appliance's schedule is an independent block: swap it with p = 0.5."""
    c1, c2 = [], []
    for g1, g2 in zip(parent1, parent2):
        if random.random() < 0.5:
            c1.append(g1.copy())
            c2.append(g2.copy())
        else:
            c1.append(g2.copy())
            c2.append(g1.copy())
    return c1, c2


def neighbour_moves(chrom, appliances, max_shift=6):
    """Yield (appliance_index, new_hours) for every feasible small move."""
    for i, item in enumerate(appliances):
        if not item["shiftable"]:
            continue
        cur = chrom[i]

        if item["cycle"] == "Uninterruptible":
            cur_start = cur[0]
            for s in item["valid_starts"]:
                if s != cur_start and _circ(s, cur_start) <= max_shift:
                    yield i, [(s + k) % 24 for k in range(item["duration"])]
        else:
            free = [t for t in item["allowed_hours"] if t not in cur]
            for h in cur:
                for t in free:
                    if _circ(h, t) <= max_shift:
                        yield i, sorted([x for x in cur if x != h] + [t])


# ---------------------------------------------------------------------------
# Energy-Guided Local Search
# ---------------------------------------------------------------------------
def local_search(chrom, appliances, evaluator, max_iterations=10,
                 max_shift=6, start_fit=None):
    """Energy-guided first-improvement hill climbing.

    - Generates only feasible neighbour moves.
    - Prioritizes moves with lower estimated electricity cost.
    - Considers solar generation when estimating grid energy.
    - Uses the original fitness (cost + peak penalty) for acceptance.
    - Uses incremental load updates.
    """
    best = [h.copy() for h in chrom]
    load = evaluator.load(best)
    best_fit = start_fit if start_fit is not None else evaluator.from_load(load)

    for _ in range(max_iterations):
        moves = list(neighbour_moves(best, appliances, max_shift))

        # Randomize first to avoid a fixed bias when moves have similar costs.
        random.shuffle(moves)

        guided_moves = []

        # ---- Energy-guided move ordering
        for i, new_hours in moves:
            new_load = load - evaluator.vec(i, best[i]) + evaluator.vec(i, new_hours)

            # Estimate electricity cost after the move,
            # considering both solar generation and grid demand.
            grid_import = np.maximum(new_load - evaluator.solar, 0.0)
            estimated_cost = float(grid_import @ evaluator.price)

            guided_moves.append((estimated_cost, i, new_hours, new_load))

        # Try moves with the lowest estimated electricity cost first.
        guided_moves.sort(key=lambda x: x[0])

        improved = False

        for _, i, new_hours, new_load in guided_moves:
            # Use the original fitness, including the peak-load penalty.
            f = evaluator.from_load(new_load)

            if f < best_fit - 1e-12:
                best[i] = new_hours
                load = new_load
                best_fit = f
                improved = True
                break

        if not improved:
            break

    return best, best_fit


# ---------------------------------------------------------------------------
# Memetic Algorithm
# ---------------------------------------------------------------------------
def run_memetic_algorithm(
    appliances,
    population_size=50,
    generations=100,
    peak_weight=2.0,
    mutation_rate=0.20,
    ls_rate=0.2,
    ls_iterations=10,
    max_shift=6,
    app_csv="appliances_profile.csv",
    grid_csv="grid_and_solar_profile.csv",
    seed=None,
    patience=20,            # early stop after this many generations w/o improvement
    return_evals=False,     # True -> also return [(evals, best_fitness), ...]
):
    if not 0 <= mutation_rate <= 1:
        raise ValueError("mutation_rate must be between 0 and 1")
    if ls_iterations < 0:
        raise ValueError("ls_iterations must be non-negative")
    if max_shift < 0 or max_shift > 12:
        raise ValueError("max_shift must be between 0 and 12")
    if population_size < 2:
        raise ValueError("population_size must be at least 2")
    if generations < 1:
        raise ValueError("generations must be at least 1")
    if not 0 <= ls_rate <= 1:
        raise ValueError("ls_rate must be between 0 and 1")

    if seed is not None:
        random.seed(seed)

    evaluator = FastEvaluator(appliances, peak_weight, app_csv, grid_csv)

    population = create_initial_population(population_size, appliances)
    fits = [evaluator(c) for c in population]

    best_chromosome, best_fitness = None, float("inf")
    history, eval_log = [], []
    stagnation = 0

    for _ in range(generations):
        # ---- update global best (fits are carried forward, not recomputed)
        prev_best = best_fitness
        for chrom, fit in zip(population, fits):
            if fit < best_fitness:
                best_fitness = fit
                best_chromosome = [h.copy() for h in chrom]

        stagnation = 0 if best_fitness < prev_best - 1e-12 else stagnation + 1
        history.append(best_fitness)
        eval_log.append((evaluator.evals, best_fitness))

        # ---- early stopping
        if patience and stagnation >= patience:
            break

        # ---- adaptive control
        # LS: mild boost only while progress has just slowed down. Once the
        # search has converged (long stagnation) LS cannot help, so go back
        # to the base rate instead of raising it.
        if 3 <= stagnation < 10:
            cur_ls_rate = min(1.0, ls_rate * 1.5)
        else:
            cur_ls_rate = ls_rate
        # Stagnation is answered with diversity: higher mutation + immigrants.
        cur_mut = min(1.0, mutation_rate * 2) if stagnation >= 5 else mutation_rate
        n_immigrants = max(1, population_size // 10) if stagnation >= 10 else 0

        # ---- reproduction
        children = []
        while len(children) < population_size - 1:
            p1 = selection(population, fits)
            p2 = selection(population, fits)
            c1, c2 = uniform_crossover(p1, p2)
            children.append(mutation(c1, appliances, cur_mut))
            if len(children) < population_size - 1:
                children.append(mutation(c2, appliances, cur_mut))

        for k in range(min(n_immigrants, len(children))):
            children[-(k + 1)] = generate_chromosome(appliances)

        child_fits = [evaluator(c) for c in children]

        # ---- selective local search on the best children
        ls_count = round(len(children) * cur_ls_rate)
        order = sorted(range(len(children)), key=lambda i: child_fits[i])[:ls_count]
        for idx in order:
            children[idx], child_fits[idx] = local_search(
                children[idx], appliances, evaluator,
                max_iterations=ls_iterations, max_shift=max_shift,
                start_fit=child_fits[idx],
            )

        # ---- next generation (elitism + carried fitness values)
        population = [[h.copy() for h in best_chromosome]] + children
        fits = [best_fitness] + child_fits

    # ---- final check of last population
    for chrom, fit in zip(population, fits):
        if fit < best_fitness:
            best_fitness = fit
            best_chromosome = [h.copy() for h in chrom]
    history.append(best_fitness)
    eval_log.append((evaluator.evals, best_fitness))

    # Pad so history always has generations + 1 points (app.py plots GA and
    # MA histories side by side, which needs equal lengths).
    while len(history) < generations + 1:
        history.append(best_fitness)

    # Validate once with the real simulator (also returns the official value).
    best_fitness = calculate_fitness(
        best_chromosome, appliances, peak_weight, app_csv, grid_csv
    )
    best_schedule = chromosome_to_schedule(best_chromosome, appliances)

    if return_evals:
        return best_chromosome, best_schedule, best_fitness, history, eval_log
    return best_chromosome, best_schedule, best_fitness, history



if __name__ == "__main__":
    POPULATION_SIZE = 30
    GENERATIONS = 50
    PEAK_WEIGHT = 2.0
    SEED = 42

    print("Loading appliances and grid data...")

    appliances, _ = load_appliances_data()

    # Calculate baseline cost and peak load.
    baseline_schedule = {
        item["name"]: item["baseline_hours"].copy()
        for item in appliances
    }
    _, base_cost, base_peak = evaluate_schedule(baseline_schedule)

    print(
        f"Running Energy-Guided Memetic Algorithm "
        f"(Pop: {POPULATION_SIZE}, Gen: {GENERATIONS})...\n"
    )

    start_time = time.time()

    best_chrom, best_schedule, best_fitness, history = run_memetic_algorithm(
        appliances=appliances,
        population_size=POPULATION_SIZE,
        generations=GENERATIONS,
        peak_weight=PEAK_WEIGHT,
        mutation_rate=0.20,
        ls_rate=0.2,
        ls_iterations=10,
        max_shift=6,
        seed=SEED,
    )

    execution_time = time.time() - start_time

    # Evaluate the optimized schedule using the real simulator.
    sim_results, ma_cost, ma_peak = evaluate_schedule(best_schedule)

    print(f"Execution Time: {execution_time:.2f} seconds")
    print("\n" + "=" * 50)
    print("COMPARISON RESULTS (BASELINE vs ENERGY-GUIDED MA)")
    print("=" * 50)
    print(
        f"Baseline Cost      : {base_cost:.2f} | "
        f"Peak Load: {base_peak:.2f} kW"
    )
    print(
        f"MA Optimized Cost  : {ma_cost:.2f} | "
        f"Peak Load: {ma_peak:.2f} kW"
    )
    print(
        f"Cost Saving        : {base_cost - ma_cost:.2f} "
        f"({((base_cost - ma_cost) / base_cost) * 100:.1f}%)"
    )
    print(f"Best MA Fitness    : {best_fitness:.2f}")
    print("=" * 50)

    print("\nOPTIMIZED APPLIANCE SCHEDULE (Hours):")

    for app_name, hours in best_schedule.items():
        print(f"  - {app_name:22s}: {hours}")
