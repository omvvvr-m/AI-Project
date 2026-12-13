
import pandas as pd
import matplotlib.pyplot as plt


# ==================================================
# LOAD RESULTS
# ==================================================

results = pd.read_csv("comparison_results.csv")
histories = pd.read_csv("comparison_histories.csv")


# ==================================================
# CALCULATE SUMMARY STATISTICS
# ==================================================

summary = results.groupby("Algorithm").agg({
    "Fitness": ["mean", "std"],
    "Execution_Time": ["mean", "std"],
    "Cost": ["mean", "std"],
    "Peak_Load": ["mean", "std"]
})


# ==================================================
# 1. FITNESS CONVERGENCE
# ==================================================

avg_history = histories.groupby("Generation").agg({
    "GA_Fitness": "mean",
    "MA_Fitness": "mean"
}).reset_index()

plt.figure(figsize=(10, 6))

plt.plot(
    avg_history["Generation"],
    avg_history["GA_Fitness"],
    label="GA",
    linewidth=2,
    marker="o",
    markersize=3
)

plt.plot(
    avg_history["Generation"],
    avg_history["MA_Fitness"],
    label="MA",
    linewidth=2,
    marker="s",
    markersize=3
)

plt.title("Fitness Convergence: GA vs MA")
plt.xlabel("Generation")
plt.ylabel("Best Fitness")
plt.xticks(range(0, 51, 5))
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig("fitness_convergence.png", dpi=300)
plt.show()


# ==================================================
# 2. EXECUTION TIME COMPARISON
# ==================================================

algorithms = ["GA", "MA"]

execution_times = [
    summary.loc[algorithm, ("Execution_Time", "mean")]
    for algorithm in algorithms
]

plt.figure(figsize=(8, 5))

bars = plt.bar(algorithms, execution_times, width=0.5)

plt.title("Execution Time Comparison: GA vs MA")
plt.xlabel("Algorithm")
plt.ylabel("Execution Time (seconds)")
plt.grid(axis="y", alpha=0.3)

for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.3f}s",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.savefig("execution_time_comparison.png", dpi=300)
plt.show()


# ==================================================
# 3. COST COMPARISON
# ==================================================

costs = [
    summary.loc[algorithm, ("Cost", "mean")]
    for algorithm in algorithms
]

plt.figure(figsize=(8, 5))

bars = plt.bar(algorithms, costs, width=0.5)

plt.title("Electricity Cost Comparison: GA vs MA")
plt.xlabel("Algorithm")
plt.ylabel("Electricity Cost")
plt.grid(axis="y", alpha=0.3)

for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.3f}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.savefig("cost_comparison.png", dpi=300)
plt.show()


# ==================================================
# 4. PEAK LOAD COMPARISON
# ==================================================

peak_loads = [
    summary.loc[algorithm, ("Peak_Load", "mean")]
    for algorithm in algorithms
]

plt.figure(figsize=(8, 5))

bars = plt.bar(algorithms, peak_loads, width=0.5)

plt.title("Peak Load Comparison: GA vs MA")
plt.xlabel("Algorithm")
plt.ylabel("Peak Load (kW)")
plt.grid(axis="y", alpha=0.3)

for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.3f}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.savefig("peak_load_comparison.png", dpi=300)
plt.show()


# ==================================================
# 5. FITNESS STABILITY (MEAN ± STD)
# ==================================================

fitness_means = [
    summary.loc[algorithm, ("Fitness", "mean")]
    for algorithm in algorithms
]

fitness_stds = [
    summary.loc[algorithm, ("Fitness", "std")]
    for algorithm in algorithms
]

plt.figure(figsize=(8, 5))

bars = plt.bar(
    algorithms,
    fitness_means,
    yerr=fitness_stds,
    capsize=8,
    width=0.5
)

plt.title("Fitness Stability: GA vs MA")
plt.xlabel("Algorithm")
plt.ylabel("Fitness")
plt.grid(axis="y", alpha=0.3)

for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.3f}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.savefig("fitness_stability.png", dpi=300)
plt.show()


# ==================================================
# PRINT SUMMARY
# ==================================================

print("\n" + "=" * 55)
print("GA vs MA - VISUALIZATION SUMMARY")
print("=" * 55)

for algorithm in algorithms:

    print(f"\n{algorithm}")

    print(
        f"Fitness: {summary.loc[algorithm, ('Fitness', 'mean')]:.4f}"
        f" +/- {summary.loc[algorithm, ('Fitness', 'std')]:.4f}"
    )

    print(
        f"Execution Time: "
        f"{summary.loc[algorithm, ('Execution_Time', 'mean')]:.4f} seconds"
    )

    print(
        f"Cost: {summary.loc[algorithm, ('Cost', 'mean')]:.4f}"
    )

    print(
        f"Peak Load: {summary.loc[algorithm, ('Peak_Load', 'mean')]:.4f}"
    )


print("\nAll graphs saved successfully!")
