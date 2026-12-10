import random
# from itertools import combinations

from GA import (
    create_initial_population,
    chromosome_to_schedule,
    selection,
    crossover,
    mutation,
    calculate_fitness
)

# Removed to avoid circular imports between GA.py and MA.py.

def _circ(a, b):
    d = abs(a - b) % 24
    return min(d, 24 - d)


# NEW:
# Generate all feasible neighbors using small time shifts.
def neighbours(chrom, appliances, max_shift=6):
    result = []
    for i, item in enumerate(appliances):
        if not item["shiftable"]:
            continue
        cur = chrom[i]

        if item["cycle"] == "Uninterruptible":
            # Move the appliance's starting hour while preserving its duration.
            cur_start = cur[0]
            for s in item["valid_starts"]:
                if s != cur_start and _circ(s, cur_start) <= max_shift:
                    nb = [h.copy() for h in chrom]
                    nb[i] = [
                        (s + k) % 24
                        for k in range(item["duration"])
                    ]
                    result.append(nb)

        else:
            # Move one running hour to a free allowed hour.
            free = [
                t for t in item["allowed_hours"]
                if t not in cur
            ]
            for h in cur:
                for t in free:
                    if _circ(h, t) <= max_shift:
                        nb = [x.copy() for x in chrom]
                        nb[i] = sorted(
                            [x for x in cur if x != h] + [t]
                        )
                        result.append(nb)
    return result

# NEW:
# Receive fitness_func directly from GA.py instead of an Evaluator object.
def local_search(
    chrom,
    appliances,
    fitness_func,
    max_iterations=20,
    max_shift=6
):

    # Start with a copy of the current solution.
    best = [hours.copy() for hours in chrom]
    # Calculate the current solution's fitness.
    best_fit = fitness_func(best)
    # Steepest-descent hill climbing.
    for _ in range(max_iterations):
        cand = None
        cand_fit = best_fit
        # Evaluate all feasible neighbors and select the best improvement.
        for nb in neighbours(best, appliances, max_shift):
            f = fitness_func(nb)
            if f < cand_fit - 1e-12:
                cand = nb
                cand_fit = f
        # Stop when no improving neighbor exists.
        if cand is None:
            break
        # Move to the best improving neighbor.
        best = cand
        best_fit = cand_fit
    return best



def run_memetic_algorithm(
    appliances,
    population_size=50,
    generations=100,
    peak_weight=2.0,
    mutation_rate=0.20,
    ls_rate=0.5,
    ls_iterations=20,
    max_shift=6,
    app_csv="appliances_profile.csv",
    grid_csv="grid_and_solar_profile.csv",
    seed=None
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

    # Fitness function
    fitness_func = lambda chrom: calculate_fitness(
        chrom,
        appliances,
        peak_weight,
        app_csv,
        grid_csv
    )

    # Initial population
    population = create_initial_population(
        population_size,
        appliances
    )

    best_chromosome = None
    best_fitness = float("inf")
    history = []

    # Main Memetic Algorithm loop
    for generation in range(generations):

        # Evaluate population
        fits = [
            fitness_func(chrom)
            for chrom in population
        ]

        # Update global best
        for chrom, fit in zip(population, fits):
            if fit < best_fitness:
                best_fitness = fit
                best_chromosome = [
                    hours.copy() for hours in chrom
                ]

        history.append(best_fitness)

        # Elitism
        new_population = [
            [hours.copy() for hours in best_chromosome]
        ]

        while len(new_population) < population_size:

            # Selection
            parent1 = selection(population, fits)
            parent2 = selection(population, fits)

            # Crossover
            child1, child2 = crossover(
                parent1,
                parent2
            )

            # Mutation
            child1 = mutation(
                child1,
                appliances,
                mutation_rate
            )

            child2 = mutation(
                child2,
                appliances,
                mutation_rate
            )

            # Local Search on child1
            if random.random() < ls_rate:
                child1 = local_search(
                    child1,
                    appliances,
                    fitness_func,
                    max_iterations=ls_iterations,
                    max_shift=max_shift
                )

            # Local Search on child2
            if random.random() < ls_rate:
                child2 = local_search(
                    child2,
                    appliances,
                    fitness_func,
                    max_iterations=ls_iterations,
                    max_shift=max_shift
                )

            # Add children
            new_population.append(child1)

            if len(new_population) < population_size:
                new_population.append(child2)

        population = new_population

    # Evaluate final population
    final_fits = [
        fitness_func(chrom)
        for chrom in population
    ]

    for chrom, fit in zip(population, final_fits):
        if fit < best_fitness:
            best_fitness = fit
            best_chromosome = [
                hours.copy() for hours in chrom
            ]

    history.append(best_fitness)

    best_schedule = chromosome_to_schedule(
        best_chromosome,
        appliances
    )

    return (
        best_chromosome,
        best_schedule,
        best_fitness,
        history
    )



if __name__ == "__main__":
    
    from GA import load_appliances_data

    # Load appliances
    appliances, _ = load_appliances_data()

    # Run Memetic Algorithm
    best_chromosome, best_schedule, best_fitness, history = run_memetic_algorithm(
        appliances,
        population_size=20,
        generations=10,
        peak_weight=2.0,
        mutation_rate=0.30,
        ls_rate=0.3,
        ls_iterations=5,
        max_shift=3,
        seed=42
    )

    print("\n===== MA Results =====")

    print("Best Fitness:", best_fitness)

    print("\nBest Chromosome:")
    print(best_chromosome)

    print("\nBest Schedule:")
    print(best_schedule)

    print("\nFitness History:")
    print(history)
