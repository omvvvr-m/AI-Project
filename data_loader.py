
import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OFF_PEAK_MAX = 0.15   
PEAK_MIN = 0.30       

APP_COLS = ['Appliance_Name', 'Power_kW', 'Duration_Hours', 'Cycle_Type',
            'Window_Start', 'Window_End', 'Shiftable', 'Baseline_Start']
GRID_COLS = ['Hour', 'Electricity_Price_Per_kWh', 'Price_Tier', 'Solar_Generation_kW']


def price_tier(price):
    """Single source of truth for the pricing-tier rule."""
    if price <= OFF_PEAK_MAX + 1e-9:
        return 'Off-Peak'
    return 'Peak' if price >= PEAK_MIN - 1e-9 else 'Mid-Peak'


def allowed_hours(start, end):
    """Hours inside a window (both ends inclusive, wraps past midnight)."""
    start, end = int(start), int(end)
    return list(range(start, end + 1)) if start <= end else list(range(start, 24)) + list(range(0, end + 1))


def valid_starts(row):
    """UNINTERRUPTIBLE: start hours s so that hours s..s+Duration-1 (mod 24) all lie inside the window."""
    ok = set(allowed_hours(row.Window_Start, row.Window_End))
    return [s for s in range(24) if all((s + i) % 24 in ok for i in range(int(row.Duration_Hours)))]


def baseline_hours(row):
    """Baseline (and fixed-load) schedule: Duration_Hours consecutive hours from Baseline_Start (mod 24)."""
    return [(int(row.Baseline_Start) + i) % 24 for i in range(int(row.Duration_Hours))]


def _require(cond, msg):
    if not cond:
        raise ValueError(msg)


def _resolve(path):
    return path if os.path.isabs(path) else os.path.join(BASE_DIR, path)


def _validate_appliances(a):
    _require(list(a.columns) == APP_COLS, f"appliances file must have columns {APP_COLS}, got {list(a.columns)}")
    _require(not a.isna().any().any(), "appliances file contains missing values")
    _require(pd.api.types.is_numeric_dtype(a['Power_kW']), "Power_kW must be a numeric column")
    _require(np.isfinite(a['Power_kW']).all(), "Power_kW contains NaN or Infinity values")
    _require(a.Appliance_Name.is_unique, "Appliance_Name values must be unique")
    _require(a.Shiftable.map(lambda v: isinstance(v, (bool, np.bool_))).all(),
             "Shiftable must contain only True/False")
    for col in ['Duration_Hours', 'Window_Start', 'Window_End', 'Baseline_Start']:
        _require(pd.api.types.is_integer_dtype(a[col]), f"{col} must be whole numbers")
    _require((a.Power_kW > 0).all(), "Power_kW must be positive for every appliance")
    _require(a.Duration_Hours.between(1, 24).all(), "Duration_Hours must be between 1 and 24")
    for col in ['Window_Start', 'Window_End', 'Baseline_Start']:
        _require(a[col].between(0, 23).all(), f"{col} must be an hour between 0 and 23")
    bad = set(a.Cycle_Type) - {'Interruptible', 'Uninterruptible'}
    _require(not bad, f"Cycle_Type must be Interruptible or Uninterruptible, found {bad}")
    for _, r in a.iterrows():
        win = allowed_hours(r.Window_Start, r.Window_End)
        name = r.Appliance_Name
        if r.Cycle_Type == 'Uninterruptible':
            _require(valid_starts(r), f"{name}: no feasible continuous schedule of {r.Duration_Hours} h inside window")
        else:
            _require(len(win) >= r.Duration_Hours,
                     f"{name}: window has {len(win)} h but {r.Duration_Hours} h are required")
        _require(set(baseline_hours(r)) <= set(win),
                 f"{name}: baseline schedule {baseline_hours(r)} falls outside its window")


def _validate_grid(g):
    _require(list(g.columns) == GRID_COLS, f"grid file must have columns {GRID_COLS}, got {list(g.columns)}")
    _require(not g.isna().any().any(), "grid file contains missing values")
    for col in ['Electricity_Price_Per_kWh', 'Solar_Generation_kW']:
        _require(pd.api.types.is_numeric_dtype(g[col]), f"{col} must be a numeric column")
        _require(np.isfinite(g[col]).all(), f"{col} contains NaN or Infinity values")
    _require(len(g) == 24 and list(g.Hour) == list(range(24)),
             f"grid file must contain exactly 24 hourly records (hours 0..23 once each), found {len(g)} rows")
    _require((g.Electricity_Price_Per_kWh >= 0).all(), "electricity prices must be non-negative")
    _require((g.Solar_Generation_kW >= 0).all(), "solar generation must be non-negative")
    expected = g.Electricity_Price_Per_kWh.map(price_tier)
    mism = g.Hour[expected != g.Price_Tier].tolist()
    _require(not mism, f"Price_Tier does not match the tier rule (Off-Peak <= {OFF_PEAK_MAX}, "
                       f"Peak >= {PEAK_MIN}) at hours {mism}")


def load_data(app_csv='appliances_profile.csv', grid_csv='grid_and_solar_profile.csv'):
    """Load and validate; raises ValueError with a descriptive message on bad data."""
    a, g = pd.read_csv(_resolve(app_csv)), pd.read_csv(_resolve(grid_csv))
    _validate_appliances(a)
    _validate_grid(g)
    return a, g


if __name__ == '__main__':
    for grid_file in ['grid_and_solar_profile.csv', 'grid_and_solar_low_solar.csv',
                      'grid_and_solar_high_price_spread.csv']:
        if not os.path.exists(_resolve(grid_file)):
            continue
        a, g = load_data(grid_csv=grid_file)
        print(f"[OK] {grid_file}: demand {(a.Power_kW * a.Duration_Hours).sum():.1f} kWh/day, "
              f"solar {g.Solar_Generation_kW.sum():.1f} kWh/day, "
              f"price range {g.Electricity_Price_Per_kWh.min():.2f}-{g.Electricity_Price_Per_kWh.max():.2f}")
    a, _ = load_data()
    print("Max simultaneous draw (kW):", a.Power_kW.sum())
    for _, r in a.iterrows():
        if not r.Shiftable:
            print(f"{r.Appliance_Name:22s} FIXED load, hours {baseline_hours(r)}")
        elif r.Cycle_Type == 'Uninterruptible':
            print(f"{r.Appliance_Name:22s} continuous, {len(valid_starts(r))} valid start hours")
        else:
            print(f"{r.Appliance_Name:22s} interruptible, {len(allowed_hours(r.Window_Start, r.Window_End))} allowed hours")
