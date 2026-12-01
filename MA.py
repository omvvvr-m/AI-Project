
import random
from itertools import combinations
from GA import (load_appliances_data,generate_chromosome,chromosome_to_schedule,calculate_fitness)

def generate_neighbor(chromosome, appliances):
    neighbor = [hours.copy() for hours in chromosome]
    # shiftable_indices = [
    #     i for i, item in enumerate(appliances)
    #     if item["shiftable"]
    # ]

    # if not shiftable_indices:
    #     return neighbor

    # selected_index = random.choice(shiftable_indices)
    # item = appliances[selected_index]

    # if item["cycle"] == "Uninterruptible":
    #     start = random.choice(item["valid_starts"])
    #     neighbor[selected_index] = [
    #         (start + i) % 24 for i in range(item["duration"])
    #     ]

    # else:
    #     neighbor[selected_index] = sorted(
    #         random.sample(item["allowed_hours"], item["duration"])
    #     )
    shiftable_indices = [
        i for i, item in enumerate(appliances)
        if item["shiftable"] and (
            len(item["valid_starts"]) > 1
            if item["cycle"] == "Uninterruptible"
            else len(item["allowed_hours"]) > item["duration"]
        )
    ]
    if not shiftable_indices:
        return neighbor
    selected_index = random.choice(shiftable_indices)
    item = appliances[selected_index]
    if item["cycle"] == "Uninterruptible":
        current_start = neighbor[selected_index][0]
        possible_starts = [
            start for start in item["valid_starts"]
            if start != current_start
        ]
        new_start = random.choice(possible_starts)
        neighbor[selected_index] = [
            (new_start + i) % 24
            for i in range(item["duration"])
        ]
    else:
        possible_schedules = [
            list(hours)
            for hours in combinations(
                item["allowed_hours"],
                item["duration"]
            )
            if list(hours) != neighbor[selected_index]
        ]
        if possible_schedules :
            neighbor[selected_index] = random.choice(possible_schedules)
    return neighbor

#local search
def local_search(chromosome, appliances, peak_weight, max_iterations=20):
        current_solution = [hours.copy() for hours in chromosome]
        current_fitness = calculate_fitness(
            current_solution, appliances, peak_weight
        )
        for _ in range(max_iterations):
            neighbor = generate_neighbor(current_solution, appliances)
            if neighbor == current_solution:
                break
            neighbor_fitness = calculate_fitness(
                neighbor, appliances, peak_weight
            )
            if neighbor_fitness < current_fitness:
                current_solution = neighbor
                current_fitness = neighbor_fitness
        return current_solution
