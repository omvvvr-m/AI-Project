import pandas as pd
import streamlit as st
from GA import load_appliances_data, run_genetic_algorithm, evaluate_schedule
from MA import run_memetic_algorithm

st.title("Smart Grid Energy Load Balancing")

# parameters
algo = st.sidebar.radio("Algorithm", ["GA", "MA"])
pop = st.sidebar.slider("Population size", 10, 100, 20)
gens = st.sidebar.slider("Generations", 5, 100, 20)
peak_w = st.sidebar.slider("Peak weight", 0.0, 10.0, 2.0)
mutation_rate = st.sidebar.slider("Mutation Rate",0.0, 1.0, 0.20)


st.sidebar.subheader("Local Search Settings")
ls_rate = st.sidebar.slider("Local Search Rate",0.0, 1.0, 0.5)
ls_iterations = st.sidebar.slider("Local Search Iterations",0, 50, 20)
max_shift = st.sidebar.slider("Maximum Time Shift",0, 12, 6)



if st.sidebar.button("Run"):
    appliances, _ = load_appliances_data()
    baseline = {a["name"]: a["baseline_hours"] for a in appliances}

    # Run 
    with st.spinner("Optimizing..."):

        if algo == "GA":
            _, best, _, history = run_genetic_algorithm(
                appliances,
                population_size=pop,
                generations=gens,
                peak_weight=peak_w,
                mutation_rate=mutation_rate,
                seed=42
            )
        elif algo == "MA":
            _, best, _, history = run_memetic_algorithm(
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

    # B vs A
    before, cost_b, peak_b = evaluate_schedule(baseline)
    after, cost_a, peak_a = evaluate_schedule(best)

    # Numbers
    c1, c2, c3 = st.columns(3)
    c1.metric("Cost", f"{cost_a:.2f}", f"{cost_a - cost_b:.2f}", delta_color="inverse")
    c2.metric("Peak grid load (kW)", f"{peak_a:.2f}", f"{peak_a - peak_b:.2f}", delta_color="inverse")
    c3.metric("Savings", f"{(cost_b - cost_a) / cost_b * 100:.1f}%")

   
    st.subheader("Grid load: before vs after")
    st.line_chart(pd.DataFrame({
        "Before": before["Grid_Demand_kW"],
        "After": after["Grid_Demand_kW"],
        "Solar": after["Solar_Generation_kW"],
    }))

    # convergence 
    st.subheader("Best fitness per generation")
    st.line_chart(history)

    # schedule
    st.subheader("Optimized schedule (hours)")
    st.table(pd.DataFrame(
        {"Hours": [str(h) for h in best.values()]},
        index=list(best.keys()),
    ))
