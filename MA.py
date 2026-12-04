import random
from itertools import combinations

# OLD:
# from GA import (
#     load_appliances_data,
#     generate_chromosome,
#     chromosome_to_schedule,
#     calculate_fitness
# )
#
# Removed to avoid circular imports between GA.py and MA.py.

def _circ(a, b):
    d = abs(a - b) % 24
    return min(d, 24 - d)

# OLD:
# def generate_neighbor(chromosome, appliances):
#     neighbor = [hours.copy() for hours in chromosome]
#     ...
#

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

# OLD:
# def local_search(chromosome, appliances, peak_weight, max_iterations=20):
#     current_solution = [hours.copy() for hours in chromosome]
#     current_fitness = calculate_fitness(
#         current_solution, appliances, peak_weight
#     )
#     for _ in range(max_iterations):
#         neighbor = generate_neighbor(current_solution, appliances)
#         if neighbor == current_solution:
#             break
#         neighbor_fitness = calculate_fitness(
#             neighbor, appliances, peak_weight
#         )
#         if neighbor_fitness < current_fitness:
#             current_solution = neighbor
#             current_fitness = neighbor_fitness
#     return current_solution

# OLD NEW-VERSION SIGNATURE:
# def local_search(chrom, appliances, evaluator, max_iterations=20, max_shift=6):
#     best_fit = evaluator.fitness(best)
#     ...
#     f = evaluator.fitness(nb)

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
