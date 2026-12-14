
import numpy as np
import pandas as pd

from data_loader import load_data, allowed_hours, baseline_hours

#zwdt di 
SIMULATION_CACHE = {}

# NEW: cache for the loaded CSV data, so the files are read once per scenario
# instead of on every simulate() call.
DATA_CACHE = {}

# NEW: load the CSV data once and reuse it.
def _get_data(app_csv, grid_csv):
    key = (app_csv, grid_csv)
    if key not in DATA_CACHE:
        DATA_CACHE[key] = load_data(app_csv=app_csv, grid_csv=grid_csv)
    return DATA_CACHE[key]


def calculate_appliance_load(appliance, working_hours):
    
    hourly_load = np.zeros(24)
    hourly_load[working_hours] = appliance.Power_kW
    return hourly_load

def validate_schedule(appliances, schedule):

    appliance_names = set(appliances["Appliance_Name"])
    schedule_names = set(schedule.keys())

    if appliance_names != schedule_names:
        missing = appliance_names - schedule_names
        extra = schedule_names - appliance_names

        raise ValueError(
            f"Schedule mismatch. Missing: {missing}, Extra: {extra}"
        )

    for _, appliance in appliances.iterrows():

        name = appliance.Appliance_Name
        hours = schedule[name]

        if any(
            isinstance(h, (bool, np.bool_))
            or not isinstance(h, (int, np.integer))
            or h < 0 or h > 23
            for h in hours
        ):
            raise ValueError(f"{name}: invalid working hours.")
        
        if len(hours) != len(set(hours)):
            raise ValueError(f"{name}: duplicate working hours.")

        if len(hours) != appliance.Duration_Hours:
            raise ValueError(
                f"{name}: expected {appliance.Duration_Hours} hours, "
                f"received {len(hours)}."
            )
        allowed = allowed_hours(
            appliance.Window_Start,
            appliance.Window_End
        )

        if not set(hours).issubset(set(allowed)):
            raise ValueError(f"{name}: schedule violates its time window.")
        
        if not appliance.Shiftable:
            expected = set(baseline_hours(appliance))

            if set(hours) != expected:
                raise ValueError(
                    f"{name}: fixed appliance cannot be rescheduled."
                )
        if appliance.Cycle_Type == "Uninterruptible":

            consecutive = any(
                set((start + i) % 24
                    for i in range(appliance.Duration_Hours))
                == set(hours)
                for start in range(24)
            )

            if not consecutive:
                raise ValueError(
                    f"{name}: uninterruptible appliance must operate "
                    "in consecutive hours."
                )


# Grid and Solar Calculations
def calculate_grid_demand(total_load, solar):

    solar_used = np.minimum(total_load, solar)
    grid_demand = total_load - solar_used

    return grid_demand


def calculate_solar_metrics(total_load, solar):

    solar_used = np.minimum(total_load, solar)
    excess_solar = solar - solar_used

    return solar_used, excess_solar


def calculate_total_cost(grid_demand, prices):

    total_cost = np.sum(grid_demand * prices)

    return float(total_cost)


def calculate_peak_load(grid_demand):

    peak_load = np.max(grid_demand)

    return float(peak_load)
#--------------------------------


#def simulate(schedule):

   # appliances, grid = load_data()
#da el edited ya Mariam

def simulate(
    schedule,
    app_csv="appliances_profile.csv",
    grid_csv="grid_and_solar_profile.csv"
):


    appliances, grid = load_data(
        app_csv=app_csv,
        grid_csv=grid_csv
    )

    validate_schedule(appliances, schedule)

    cache_key = (
        app_csv,
        grid_csv,
        tuple(
            (name, tuple(sorted(hours)))
            for name, hours in sorted(schedule.items())
        )
    )
    
    if cache_key in SIMULATION_CACHE:
        return SIMULATION_CACHE[cache_key].copy()

    # NEW: read the CSV files once per scenario (cached).
    appliances, grid = _get_data(app_csv, grid_csv)

    # NEW: validate only schedules that were not seen before.
    validate_schedule(appliances, schedule)
    
    appliance_loads = {}
    for _, appliance in appliances.iterrows():

        name = appliance.Appliance_Name

        hourly_load = calculate_appliance_load(
            appliance,
            schedule[name]
        )

        appliance_loads[name] = hourly_load

    load_df = pd.DataFrame(appliance_loads)
    load_df["Total_Load_kW"] = load_df.sum(axis=1)

    # Grid and Solar Calculations

    total_load = load_df["Total_Load_kW"].to_numpy()

    solar = grid["Solar_Generation_kW"].to_numpy()
    prices = grid["Electricity_Price_Per_kWh"].to_numpy()

    solar_used, excess_solar = calculate_solar_metrics(
        total_load, solar
    )

    grid_demand = calculate_grid_demand(
        total_load, solar
    )

    hourly_cost = grid_demand * prices

    # Add results to DataFrame

    load_df["Solar_Generation_kW"] = solar
    load_df["Solar_Used_kW"] = solar_used
    load_df["Excess_Solar_kW"] = excess_solar
    load_df["Grid_Demand_kW"] = grid_demand
    load_df["Electricity_Price_Per_kWh"] = prices
    load_df["Hourly_Cost"] = hourly_cost
#--------------------------------
#hna kman
    SIMULATION_CACHE[cache_key] = load_df.copy()


    return load_df

 # w hna 3l4an ykon asr3
def fitness(
    schedule,
    peak_weight=2.0,
    app_csv="appliances_profile.csv",
    grid_csv="grid_and_solar_profile.csv"
):
    results = simulate(
        schedule,
        app_csv=app_csv,
        grid_csv=grid_csv
    )

    total_cost = results["Hourly_Cost"].sum()

    peak_grid_load = results["Grid_Demand_kW"].max()

    return float(total_cost + peak_weight * peak_grid_load)


#def get_baseline_schedule():
 #   appliances, grid = load_data()

 #hna kman
def get_baseline_schedule(
    app_csv="appliances_profile.csv",
    grid_csv="grid_and_solar_profile.csv"
):
    appliances, grid = load_data(
        app_csv=app_csv,
        grid_csv=grid_csv
    )

    schedule = {}

    for _, appliance in appliances.iterrows():
        schedule[appliance.Appliance_Name] = baseline_hours(appliance)

    return schedule


if __name__ == "__main__":

    # Generate the original schedule
    schedule = get_baseline_schedule()

    # Simulate the household
    results = simulate(schedule)

    print("Hourly household load:")
    print(results)

    daily_energy = results["Total_Load_kW"].sum()

    peak_load = results["Total_Load_kW"].max()
    peak_hour = results["Total_Load_kW"].idxmax()

    print("\nDaily energy consumption:", daily_energy, "kWh")
    print("Peak load:", peak_load, "kW")
    print("Peak hour:", peak_hour)

    # Grid and Solar Results

    grid_demand = results["Grid_Demand_kW"].to_numpy()
    prices = results["Electricity_Price_Per_kWh"].to_numpy()

    total_cost = calculate_total_cost(grid_demand, prices)

    peak_grid_load = calculate_peak_load(grid_demand)
    peak_grid_hour = results["Grid_Demand_kW"].idxmax()

    solar_used_total = results["Solar_Used_kW"].sum()
    excess_solar_total = results["Excess_Solar_kW"].sum()

    print(f"\nTotal electricity cost: {total_cost:.2f}")

    print(f"Peak grid demand: {peak_grid_load:.2f} kW")
    print(f"Peak grid demand hour: {peak_grid_hour}")

    print(f"Solar used: {solar_used_total:.2f} kWh")
    print(f"Excess solar: {excess_solar_total:.2f} kWh")