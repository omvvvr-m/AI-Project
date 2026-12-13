
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
RESULTS_DIR = PROJECT_ROOT / "results"
RAW_RESULTS_DIR = RESULTS_DIR / "raw"
PROCESSED_RESULTS_DIR = RESULTS_DIR / "processed"
FIGURES_DIR = RESULTS_DIR / "figures"

APPLIANCE_CSV = PROJECT_ROOT / "appliances_profile.csv"
SCENARIOS = {
    "default": PROJECT_ROOT / "grid_and_solar_profile.csv",
    "low_solar": PROJECT_ROOT / "grid_and_solar_low_solar.csv",
    "high_price_spread": PROJECT_ROOT / "grid_and_solar_high_price_spread.csv",
}
SCENARIO_NAME = "default"

N_RUNS = 30
RANDOM_SEEDS = tuple(range(N_RUNS))

# These match the settings already used by comparison.py and both algorithm
# entry points; the experiment does not tune either algorithm.
POPULATION_SIZE = 30
GENERATIONS = 50
MUTATION_RATE = 0.20
PEAK_PENALTY_WEIGHT = 2.0

# Preserve MA's local-search settings and its distinct crossover, adaptive
# mutation, and immigrant behavior. These MA operators are never applied to
# GA. Its optional patience stop is disabled so both receive the generation
# budget configured above.
MA_LOCAL_SEARCH_RATE = 0.2
MA_LOCAL_SEARCH_ITERATIONS = 10
MA_MAX_SHIFT = 6

if SCENARIO_NAME not in SCENARIOS:
    raise ValueError(
        f"Unknown scenario {SCENARIO_NAME!r}; choose from {tuple(SCENARIOS)}"
    )

GRID_CSV = SCENARIOS[SCENARIO_NAME]
