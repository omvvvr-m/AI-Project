
import pandas as pd
from data_loader import price_tier   

appliances = pd.DataFrame({
    'Appliance_Name': ['Air_Conditioner_HVAC', 'Washing_Machine', 'EV_Charger',
                       'Water_Heater', 'Refrigerator', 'Dishwasher', 'Lighting'],
    'Power_kW':       [2.0, 0.5, 3.5, 2.0, 0.2, 1.2, 0.3],
    'Duration_Hours': [4, 2, 3, 2, 24, 2, 5],
    'Cycle_Type':     ['Interruptible', 'Interruptible', 'Uninterruptible',
                       'Uninterruptible', 'Uninterruptible', 'Interruptible',
                       'Interruptible'],
    'Window_Start':   [12, 20, 22, 5, 0, 19, 18],
    'Window_End':     [23, 6, 6, 9, 23, 23, 23],
    'Shiftable':      [True, True, True, True, False, True, False],
    'Baseline_Start': [17, 20, 22, 7, 0, 20, 18],
})
appliances.to_csv('appliances_profile.csv', index=False)

hours = list(range(24))
prices = [0.10, 0.10, 0.10, 0.10, 0.10, 0.12,
          0.15, 0.20, 0.25, 0.25, 0.20, 0.15,
          0.15, 0.15, 0.18, 0.20, 0.25, 0.30,
          0.35, 0.40, 0.35, 0.25, 0.20, 0.15]
solar = [0.0]*6 + [0.2, 0.8, 1.5, 2.2, 2.8, 3.0,
                   3.0, 2.8, 2.2, 1.5, 0.8, 0.2] + [0.0]*6

grid = pd.DataFrame({'Hour': hours,
                     'Electricity_Price_Per_kWh': prices,
                     'Price_Tier': [price_tier(p) for p in prices],
                     'Solar_Generation_kW': solar})
grid.to_csv('grid_and_solar_profile.csv', index=False)

low = grid.copy()
low['Solar_Generation_kW'] = (low['Solar_Generation_kW'] * 0.4).round(2)
low.to_csv('grid_and_solar_low_solar.csv', index=False)
mean_p = sum(prices) / len(prices)
spread = grid.copy()
spread['Electricity_Price_Per_kWh'] = [round(max(0.05, mean_p + 1.8 * (p - mean_p)), 2) for p in prices]
spread['Price_Tier'] = [price_tier(p) for p in spread['Electricity_Price_Per_kWh']]
spread.to_csv('grid_and_solar_high_price_spread.csv', index=False)
print("CSV files created (reference + 2 scenario variants).")
