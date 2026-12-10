import pandas as pd
import streamlit as st
from GA import (load_appliances_data,run_genetic_algorithm,evaluate_schedule)
from MA import run_memetic_algorithm
from simulator import fitness as simulator_fitness

st.set_page_config(
    page_title="Smart Grid Energy Load Balancing",
    layout="wide"
)
st.title("Smart Grid Energy Load Balancing")
st.write(
    "Optimize appliance schedules using "
    "Genetic Algorithm and Memetic Algorithm."
)

st.sidebar.header("Algorithm Settings")
algo = st.sidebar.radio("Select Algorithm",["GA", "MA"])
pop = st.sidebar.slider("Population Size",10, 100, 20)
gens = st.sidebar.slider("Generations",5, 100, 20)

peak_w = st.sidebar.slider("Peak Weight",0.0, 10.0, 2.0)

mutation_rate = st.sidebar.slider("Mutation Rate",0.0, 1.0, 0.20)
st.sidebar.subheader("Local Search Settings")
ls_rate = st.sidebar.slider("Local Search Rate",0.0, 1.0, 0.5)
ls_iterations = st.sidebar.slider("Local Search Iterations",0, 50, 20)
max_shift = st.sidebar.slider("Maximum Time Shift",0, 12, 6)

run_button = st.sidebar.button(
    "Run Selected Algorithm",
    type="primary",
    use_container_width=True
)

run_both_button = st.sidebar.button(
    "Run Both Algorithms",
    use_container_width=True
)

if run_button or run_both_button:
    try:
        # Load appliances and grid data
        appliances, grid_data = load_appliances_data()
        # Create baseline schedule
        baseline = {
            item["name"]: item["baseline_hours"].copy()
            for item in appliances
        }
        # Evaluate baseline schedule
        before, cost_before, peak_before = evaluate_schedule(
            baseline
        )
        # Calculate Baseline Fitness
        baseline_fitness = simulator_fitness(
            baseline,
            peak_weight=peak_w
        )
        
        # RUN BOTH GA AND MA
        if run_both_button:
            st.header("GA vs MA Comparison")
            with st.spinner("Running GA and MA..."):
                # Run Genetic Algorithm
                (
                    ga_chromosome,
                    ga_schedule,
                    ga_fitness,
                    ga_history
                ) = run_genetic_algorithm(

                    appliances=appliances,
                    population_size=pop,
                    generations=gens,
                    peak_weight=peak_w,
                    mutation_rate=mutation_rate,
                    seed=42
                )
                
                # Run Memetic Algorithm
                (
                    ma_chromosome,
                    ma_schedule,
                    ma_fitness,
                    ma_history
                ) = run_memetic_algorithm(
                    appliances=appliances,
                    population_size=pop,
                    generations=gens,
                    peak_weight=peak_w,
                    mutation_rate=mutation_rate,
                    ls_rate=ls_rate,
                    ls_iterations=ls_iterations,
                    max_shift=max_shift,
                    seed=42
                )

            st.success(
                "Both algorithms completed successfully!"
            )

            # EVALUATE GA AND MA
            ga_sim, ga_cost, ga_peak = evaluate_schedule(
                ga_schedule
            )

            ma_sim, ma_cost, ma_peak = evaluate_schedule(
                ma_schedule
            )

            # PERFORMANCE COMPARISON
            st.subheader("Performance Comparison")
            comparison_df = pd.DataFrame({
                "Metric": [
                    "Total Cost",
                    "Peak Grid Load (kW)",
                    "Best Fitness"
                ],
                "Baseline": [
                    cost_before,
                    peak_before,
                    baseline_fitness
                ],
                "GA": [
                    ga_cost,
                    ga_peak,
                    ga_fitness
                ],
                "MA": [
                    ma_cost,
                    ma_peak,
                    ma_fitness
                ]
            })

            st.dataframe(
                comparison_df,
                use_container_width=True,
                hide_index=True
            )

            # COST SAVINGS
            st.subheader("Cost Savings")
            ga_savings = cost_before - ga_cost
            ma_savings = cost_before - ma_cost
            ga_savings_percent = (
                ga_savings / cost_before * 100
                if cost_before != 0 else 0
            )
            ma_savings_percent = (
                ma_savings / cost_before * 100
                if cost_before != 0 else 0
            )
            col1, col2 = st.columns(2)
            with col1:
                st.metric(
                    "GA Cost Savings",
                    f"{ga_savings:.3f}"
                )
                st.metric(
                    "GA Savings Percentage",
                    f"{ga_savings_percent:.2f}%"
                )
            with col2:
                st.metric(
                    "MA Cost Savings",
                    f"{ma_savings:.3f}"
                )
                st.metric(
                    "MA Savings Percentage",
                    f"{ma_savings_percent:.2f}%"
                )

            # BEST ALGORITHM
            st.subheader("Best Algorithm")
            if ga_fitness < ma_fitness:
                best_algorithm = "GA"
            elif ma_fitness < ga_fitness:
                best_algorithm = "MA"
            else:
                best_algorithm = "Both algorithms have equal fitness"

            st.success(
                f"Best Algorithm based on Fitness: {best_algorithm}"
            )

            # GRID LOAD COMPARISON
            st.subheader("Grid Load Comparison")
            load_df = pd.DataFrame({
                "Baseline": before["Grid_Demand_kW"].values,
                "GA": ga_sim["Grid_Demand_kW"].values,
                "MA": ma_sim["Grid_Demand_kW"].values
            })
            st.line_chart(load_df)
            
            # FITNESS HISTORY
            st.subheader("Fitness History Comparison")
            fitness_df = pd.DataFrame({
                "GA": ga_history,
                "MA": ma_history
            })

            st.line_chart(fitness_df)

            
            # GA OPTIMIZED SCHEDULE
            st.subheader("GA Optimized Schedule")
            ga_schedule_df = pd.DataFrame({
                "Appliance": list(ga_schedule.keys()),
                "Scheduled Hours": [
                    str(hours)
                    for hours in ga_schedule.values()
                ]
            })

            st.dataframe(
                ga_schedule_df,
                use_container_width=True,
                hide_index=True
            )

            # MA OPTIMIZED SCHEDULE
            st.subheader("MA Optimized Schedule")
            ma_schedule_df = pd.DataFrame({
                "Appliance": list(ma_schedule.keys()),
                "Scheduled Hours": [
                    str(hours)
                    for hours in ma_schedule.values()
                ]
            })
            st.dataframe(
                ma_schedule_df,
                use_container_width=True,
                hide_index=True
            )

        
        # RUN SELECTED ALGORITHM
        else:
            with st.spinner(f"Running {algo}..."):
                # Run GA
                if algo == "GA":
                    (
                        best_chromosome,
                        best_schedule,
                        best_fitness,
                        history
                    ) = run_genetic_algorithm(
                        appliances=appliances,
                        population_size=pop,
                        generations=gens,
                        peak_weight=peak_w,
                        mutation_rate=mutation_rate
                    )
                
                # Run MA
                else:
                    (
                        best_chromosome,
                        best_schedule,
                        best_fitness,
                        history
                    ) = run_memetic_algorithm(
                        appliances=appliances,
                        population_size=pop,
                        generations=gens,
                        peak_weight=peak_w,
                        mutation_rate=mutation_rate,
                        ls_rate=ls_rate,
                        ls_iterations=ls_iterations,
                        max_shift=max_shift
                    )

            st.success(
                f"{algo} Optimization Completed!"
            )

            # EVALUATE SCHEDULE
            after, cost_after, peak_after = evaluate_schedule(
                best_schedule
            )

            savings = cost_before - cost_after

            savings_percent = (
                savings / cost_before * 100
                if cost_before != 0 else 0
            )

            # OPTIMIZATION RESULTS
            st.subheader("Optimization Results")
            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Optimized Cost",
                f"{cost_after:.3f}"
            )

            c2.metric(
                "Peak Grid Load",
                f"{peak_after:.2f} kW"
            )

            c3.metric(
                "Cost Savings",
                f"{savings:.3f}"
            )

            c4.metric(
                "Savings Percentage",
                f"{savings_percent:.2f}%"
            )

            st.write(
                f"**Best Fitness:** {best_fitness:.4f}"
            )

            # GRID LOAD
            st.subheader("Grid Load: Before vs After")
            load_df = pd.DataFrame({
                "Before": before["Grid_Demand_kW"].values,
                "After": after["Grid_Demand_kW"].values,
                "Solar": after["Solar_Generation_kW"].values
            })

            st.line_chart(load_df)

            # FITNESS HISTORY
            st.subheader("Fitness History")
            fitness_df = pd.DataFrame({
                "Best Fitness": history
            })

            st.line_chart(fitness_df)

            # OPTIMIZED SCHEDULE
            st.subheader("Optimized Appliance Schedule")
            schedule_df = pd.DataFrame({
                "Appliance": list(best_schedule.keys()),
                "Scheduled Hours": [
                    str(hours)
                    for hours in best_schedule.values()
                ]
            })

            st.dataframe(
                schedule_df,
                use_container_width=True,
                hide_index=True
            )

            # BASELINE VS OPTIMIZED
            st.subheader("Baseline vs Optimized")
            final_comparison = pd.DataFrame({
                "Metric": [
                    "Total Cost",
                    "Peak Grid Load (kW)",
                    "Best Fitness"
                ],
                "Baseline": [
                    cost_before,
                    peak_before,
                    baseline_fitness
                ],
                "Optimized": [
                    cost_after,
                    peak_after,
                    best_fitness
                ]
            })
            st.dataframe(
                final_comparison,
                use_container_width=True,
                hide_index=True
            )
    except Exception as e:
        st.error(f"An error occurred: {e}")
