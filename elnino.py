import io
import requests
import pandas as pd
import numpy as np
def read_nasa_power_csv(filepath):
    with open(filepath, 'r') as f:
        lines = f.readlines()
    skip = next(i for i, line in enumerate(lines) if "-END HEADER-" in line) + 1
    df_raw = pd.read_csv(filepath, skiprows=skip)
    return df_raw.replace(-999.0, np.nan)
locations = {
    "TVM": (8.5241, 76.9366),
    "Kochi": (9.9312, 76.2673),
    "Kozhikode": (11.2588, 75.7804),
}
frames = []
for name, (lat, lon) in locations.items():
    url = (
        "https://power.larc.nasa.gov/api/temporal/daily/point"
        f"?parameters=PRECTOTCORR,T2M,RH2M,WS10M,PS&community=AG"
        f"&longitude={lon}&latitude={lat}&start=19810101&end=20251231&format=JSON"
    )
    res = requests.get(url, timeout=60).json()
    data = res["properties"]["parameter"]
    df_loc = pd.DataFrame(data)
    df_loc.index = pd.to_datetime(df_loc.index, format="%Y%m%d")
    df_loc = df_loc.replace(-999.0, np.nan)
    df_loc["location"] = name
    frames.append(df_loc)

daily = pd.concat(frames).groupby(level=0)[["PRECTOTCORR", "T2M", "RH2M", "WS10M", "PS"]].mean()
daily["year"] = daily.index.year
daily["month"] = daily.index.month

jjas = daily[daily["month"].isin([6, 7, 8, 9])].groupby("year").agg(
    jjas_rain_mm=("PRECTOTCORR", "sum"),
    jjas_temp_c=("T2M", "mean"),
    jjas_rh=("RH2M", "mean"),
    jjas_wind=("WS10M", "mean"),
    jjas_pressure=("PS", "mean"),
)
mam = daily[daily["month"].isin([3, 4, 5])].groupby("year").agg(
    mam_rain_mm=("PRECTOTCORR", "sum"),
    mam_temp_c=("T2M", "mean"),
    mam_rh=("RH2M", "mean"),
    mam_wind=("WS10M", "mean"),
    mam_pressure=("PS", "mean"),
)
oni_raw = pd.read_csv("https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt", sep=r"\s+")
oni_pivot = oni_raw.pivot(index="YR", columns="SEAS", values="ANOM").add_prefix("oni_")

roni_raw = pd.read_csv("https://www.cpc.ncep.noaa.gov/data/indices/RONI.ascii.txt", sep=r"\s+")
roni_pivot = roni_raw.pivot(index="YR", columns="SEAS", values="ANOM").add_prefix("roni_")
dmi_url = "https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/dmi.had.long.data"
dmi_text = requests.get(dmi_url, timeout=30).text
valid_rows = []
for line in dmi_text.splitlines():
    parts = line.strip().split()
    if len(parts) == 13 and parts[0].isdigit() and len(parts[0]) == 4:
        valid_rows.append([int(parts[0])] + [float(x) for x in parts[1:]])

dmi_df = pd.DataFrame(valid_rows, columns=["year"] + [f"m_{i}" for i in range(1, 13)])
dmi_df = dmi_df.replace([-9999.0, -999.0], np.nan).set_index("year")
dmi_df["dmi_mam"] = dmi_df[["m_3", "m_4", "m_5"]].mean(axis=1)
dmi_df["dmi_jjas"] = dmi_df[["m_6", "m_7", "m_8", "m_9"]].mean(axis=1)
df = jjas.join(mam).join(oni_pivot).join(roni_pivot).join(dmi_df[["dmi_mam", "dmi_jjas"]])
df["oni_monsoon"] = df[["oni_JJA", "oni_JAS"]].mean(axis=1)
df["roni_monsoon"] = df[["roni_JJA", "roni_JAS"]].mean(axis=1)
def classify_enso(val):
    if val >= 0.5: return "El Nino"
    if val <= -0.5: return "La Nina"
    return "Neutral"

df["enso_phase"] = df["roni_monsoon"].apply(classify_enso)
df["rain_pct_anomaly"] = (df["jjas_rain_mm"] / df["jjas_rain_mm"].mean() - 1) * 100

print("Missing values:\n", df.isna().sum())
df.to_csv("kerala_enso_iod_seasonal.csv")
print(df[["jjas_rain_mm", "jjas_temp_c", "roni_monsoon", "dmi_jjas", "enso_phase"]].tail(10))
