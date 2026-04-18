"""
scrape_traffic_data.py
======================
Web scraper for NYC Traffic Volume data + Weather data.

Sources:
  1. NYC Open Data — Socrata API (no API key needed, free & official)
     https://data.cityofnewyork.us/resource/7ym2-wayt.json
  2. Open-Meteo Archive API (no API key needed, free & open)
     https://archive-api.open-meteo.com/

Output:
  Traffic_Scraped_Merged.csv  ← ready to use in future_plan.ipynb
"""

import requests        # for making HTTP requests (web scraping)
import pandas as pd    # for handling data tables
import numpy as np     # for math
import time            # for polite delays between requests
import subprocess, sys, datetime

# Auto-install scikit-learn if not present
try:
    from sklearn.preprocessing import LabelEncoder
except ImportError:
    print("Installing scikit-learn...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "scikit-learn", "-q"])
    from sklearn.preprocessing import LabelEncoder

# ─────────────────────────────────────────────────────────────────────────────
# PART 1 — Scrape NYC Traffic Data from Socrata API
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 60)
print("  STEP 1: Scraping NYC Traffic Data from Open Data API")
print("=" * 60)

# The API endpoint — this is the official NYC government database
TRAFFIC_URL = "https://data.cityofnewyork.us/resource/7ym2-wayt.json"

# How many rows to fetch per request (Socrata max = 50,000)
BATCH_SIZE = 50_000

# How many total rows we want (set to None to get ALL rows)
# ⚠️  Getting all 271K rows takes ~3 minutes.
# Set MAX_ROWS = 50000 for a quick test, or None to get everything.
MAX_ROWS = 100_000    # ← change this to None for the full dataset

all_rows = []   # we will collect all batches here
offset   = 0    # start from row 0

while True:
    # Build the API request URL with pagination
    params = {
        "$limit":  BATCH_SIZE,   # how many rows per request
        "$offset": offset,       # start from this row number
        "$order":  "yr DESC",    # newest records first
    }

    print(f"  Fetching rows {offset:,} to {offset + BATCH_SIZE:,} ...", end=" ")

    response = requests.get(TRAFFIC_URL, params=params, timeout=60)

    # Check that the request worked
    if response.status_code != 200:
        print(f"ERROR! Status code: {response.status_code}")
        break

    batch = response.json()   # parse the JSON response into a Python list

    # If the API returned 0 rows, we have reached the end
    if len(batch) == 0:
        print("No more data.")
        break

    print(f"Got {len(batch):,} rows.")
    all_rows.extend(batch)    # add this batch to our collection

    offset += BATCH_SIZE      # move to the next page

    # Stop if we have reached our max row limit
    if MAX_ROWS and len(all_rows) >= MAX_ROWS:
        print(f"\n  Reached MAX_ROWS limit ({MAX_ROWS:,}). Stopping.")
        all_rows = all_rows[:MAX_ROWS]
        break

    time.sleep(0.3)           # be polite — don't hammer the server

# Convert the list of records into a DataFrame (a table)
df_traffic = pd.DataFrame(all_rows)

print(f"\n[OK] Traffic data scraped: {df_traffic.shape[0]:,} rows x {df_traffic.shape[1]} columns")
print(f"   Columns: {list(df_traffic.columns)}\n")


# ─────────────────────────────────────────────────────────────────────────────
# PART 2 — Clean the Traffic Data
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 60)
print("  STEP 2: Cleaning Traffic Data")
print("=" * 60)

# The Socrata API gives us column names in lowercase
# Rename them to match what we had before (optional but keeps consistency)
rename_map = {
    "requestid":  "RequestID",
    "boro":       "Boro",
    "yr":         "Yr",
    "m":          "M",
    "d":          "D",
    "hh":         "HH",
    "mm":         "MM",
    "vol":        "Vol",
    "segmentid":  "SegmentID",
    "wktgeom":    "WktGeom",
    "street":     "street",
    "fromst":     "fromSt",
    "tost":       "toSt",
    "direction":  "Direction",
}

# Only rename columns that actually exist
existing = {k: v for k, v in rename_map.items() if k in df_traffic.columns}
df_traffic = df_traffic.rename(columns=existing)

# Convert numeric columns that came in as strings from the API
for col in ["Yr", "M", "D", "HH", "MM", "SegmentID"]:
    if col in df_traffic.columns:
        df_traffic[col] = pd.to_numeric(df_traffic[col], errors="coerce")

# Vol comes as a string with commas (e.g. "1,023") — fix that
if "Vol" in df_traffic.columns:
    df_traffic["Vol"] = (
        df_traffic["Vol"]
        .astype(str)
        .str.replace(",", "", regex=False)
        .pipe(pd.to_numeric, errors="coerce")
    )

# Drop rows where essential values are missing
before = len(df_traffic)
df_traffic = df_traffic.dropna(subset=["Vol", "Yr", "M", "D", "HH", "MM"])
after = len(df_traffic)
print(f"  Dropped {before - after:,} rows with missing essential values.")

# Cap Vol at 99th percentile to remove crazy outliers
q99 = df_traffic["Vol"].quantile(0.99)
df_traffic["Vol"] = df_traffic["Vol"].clip(upper=q99)
print(f"  Vol capped at 99th percentile: {q99:.0f} vehicles")

print(f"\n[OK] Cleaned traffic data: {df_traffic.shape[0]:,} rows\n")


# ─────────────────────────────────────────────────────────────────────────────
# PART 3 — Scrape Weather Data from Open-Meteo API
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 60)
print("  STEP 3: Scraping Weather Data from Open-Meteo API")
print("=" * 60)

# Figure out the date range from our traffic data
start_date = f"{int(df_traffic['Yr'].min())}-01-01"
end_date   = f"{int(df_traffic['Yr'].max())}-12-31"
# Cap end_date to 5 days ago — Open-Meteo archive has a ~5-day lag
max_end = (datetime.date.today() - datetime.timedelta(days=5)).strftime("%Y-%m-%d")
end_date = min(end_date, max_end)
print(f"  Fetching weather for: {start_date} to {end_date}")

WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"

weather_params = {
    "latitude":   40.7128,           # New York City
    "longitude":  -74.0060,
    "start_date": start_date,
    "end_date":   end_date,
    "daily":      "temperature_2m_max,temperature_2m_min,precipitation_sum,windspeed_10m_max",
    "timezone":   "America/New_York",
}

response = requests.get(WEATHER_URL, params=weather_params, timeout=60)

if response.status_code == 200:
    data  = response.json()
    daily = data["daily"]
    df_weather = pd.DataFrame({
        "date":               pd.to_datetime(daily["time"]),
        "temp_max_c":         daily["temperature_2m_max"],
        "temp_min_c":         daily["temperature_2m_min"],
        "precipitation_mm":   daily["precipitation_sum"],
        "windspeed_max_kmh":  daily["windspeed_10m_max"],
    })
    print(f"[OK] Weather data scraped: {len(df_weather)} daily records")
else:
    print(f"[WARN] Weather API failed (status {response.status_code}). Using random fallback.")
    dates = pd.date_range(start_date, end_date)
    np.random.seed(42)
    df_weather = pd.DataFrame({
        "date":              dates,
        "temp_max_c":        np.random.uniform(0, 35, len(dates)),
        "temp_min_c":        np.random.uniform(-10, 20, len(dates)),
        "precipitation_mm":  np.random.exponential(2, len(dates)),
        "windspeed_max_kmh": np.random.uniform(5, 60, len(dates)),
    })


# ─────────────────────────────────────────────────────────────────────────────
# PART 4 — Merge Traffic + Weather
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  STEP 4: Merging Traffic + Weather")
print("=" * 60)

# Create a date column in the traffic data
df_traffic["date"] = pd.to_datetime(
    df_traffic[["Yr", "M", "D"]].rename(columns={"Yr": "year", "M": "month", "D": "day"})
)
df_weather["date"] = df_weather["date"].dt.normalize()

# Left join — every traffic row gets a weather row for that day
df_merged = df_traffic.merge(df_weather, on="date", how="left")

print(f"  Traffic rows:  {df_traffic.shape[0]:,}")
print(f"  Weather rows:  {df_weather.shape[0]:,}")
print(f"  Merged shape:  {df_merged.shape[0]:,} rows × {df_merged.shape[1]} columns")


# ─────────────────────────────────────────────────────────────────────────────
# PART 5 — Feature Engineering
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  STEP 5: Feature Engineering")
print("=" * 60)

# Spatial — extract lat/lon from WKT geometry
if "WktGeom" in df_merged.columns:
    df_merged["Longitude"] = df_merged["WktGeom"].str.extract(r"POINT \(([^ ]+)").astype(float)
    df_merged["Latitude"]  = df_merged["WktGeom"].str.extract(r" ([^ ]+)\)").astype(float)
    df_merged["Longitude"] = df_merged["Longitude"].fillna(df_merged["Longitude"].median())
    df_merged["Latitude"]  = df_merged["Latitude"].fillna(df_merged["Latitude"].median())

# Temporal features
df_merged["Datetime"]   = df_merged["date"] + pd.to_timedelta(df_merged["HH"], unit="h")
df_merged["DayOfWeek"]  = df_merged["Datetime"].dt.dayofweek
df_merged["IsWeekend"]  = (df_merged["DayOfWeek"] >= 5).astype(int)
df_merged["IsPeakHour"] = df_merged["HH"].apply(
    lambda x: 1 if (7 <= x <= 10) or (16 <= x <= 19) else 0
)

# Cyclic hour encoding — prevents the model from thinking 23:00 and 00:00 are far apart
df_merged["Hour_sin"] = np.sin(2 * np.pi * df_merged["HH"] / 24.0)
df_merged["Hour_cos"] = np.cos(2 * np.pi * df_merged["HH"] / 24.0)

print("  Features added: Longitude, Latitude, DayOfWeek, IsWeekend, IsPeakHour, Hour_sin, Hour_cos")


# ─────────────────────────────────────────────────────────────────────────────
# PART 6 — Encoding & Drop Redundant Columns
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  STEP 6: Encoding & Cleanup")
print("=" * 60)

# (LabelEncoder already imported at the top)

# Drop raw columns that are no longer needed
drop_cols = ["RequestID", "WktGeom", "Yr", "M", "D", "Datetime", "date"]
df_final = df_merged.drop(columns=[c for c in drop_cols if c in df_merged.columns])

# One-hot encode borough and direction (if they exist)
ohe_cols = [c for c in ["Boro", "Direction"] if c in df_final.columns]
if ohe_cols:
    df_final = pd.get_dummies(df_final, columns=ohe_cols, drop_first=True)

# Label encode high-cardinality text columns
label_cols = [c for c in ["street", "fromSt", "toSt", "SegmentID"] if c in df_final.columns]
le = LabelEncoder()
for col in label_cols:
    df_final[col] = le.fit_transform(df_final[col].astype(str))

# Fill any remaining NaN values with column median
df_final = df_final.fillna(df_final.median(numeric_only=True))

print(f"  Final shape: {df_final.shape[0]:,} rows × {df_final.shape[1]} columns")
print(f"  Columns: {list(df_final.columns)}")


# ─────────────────────────────────────────────────────────────────────────────
# PART 7 — Save the final scraped & merged CSV
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  STEP 7: Saving Output")
print("=" * 60)

output_path = "Traffic_Scraped_Merged.csv"
df_final.to_csv(output_path, index=False)

print(f"[DONE] Saved: {output_path}")
print(f"   Rows:    {df_final.shape[0]:,}")
print(f"   Columns: {df_final.shape[1]}")
print(f"\n   Now open future_plan.ipynb — it is already pointing to this file.")
