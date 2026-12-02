
import io  # Provides tools for handling input and output streams.
import requests  # Used to send HTTP requests and retrieve data from online APIs.
import pandas as pd  # Used for reading, processing, and organizing tabular data.
import numpy as np  # Provides numerical operations and tools for handling missing values.

# Defines a function to read NASA POWER CSV files.
def read_nasa_power_csv(filepath):

    # Opens the specified file in read mode.
    with open(filepath, 'r') as f:

        # Reads every line of the file and stores them in a list.
        lines = f.readlines()

    # Finds the line containing "-END HEADER-".
    # Adds 1 to get the first line containing actual dataset information.
    skip = next(i for i, line in enumerate(lines) if "-END HEADER-" in line) + 1

    # Reads the CSV file while skipping the NASA metadata header.
    df_raw = pd.read_csv(filepath, skiprows=skip)

    # Replaces NASA's missing-data indicator (-999.0) with NaN.
    return df_raw.replace(-999.0, np.nan)


# Defines the geographical coordinates of three Kerala locations.
# Each location contains its latitude and longitude.
locations = {
    "TVM": (8.5241, 76.9366),  # Thiruvananthapuram coordinates.
    "Kochi": (9.9312, 76.2673),  # Kochi coordinates.
    "Kozhikode": (11.2588, 75.7804),  # Kozhikode coordinates.
}

# Creates an empty list to store weather data from each location.
frames = []

# Iterates through every location and extracts its coordinates.
for name, (lat, lon) in locations.items():

    # Constructs the NASA POWER API URL for the selected location.
    url = (
        "https://power.larc.nasa.gov/api/temporal/daily/point"

        # Specifies the weather parameters to retrieve.
        # PRECTOTCORR = Corrected precipitation.
        # T2M = Temperature at 2 metres.
        # RH2M = Relative humidity at 2 metres.
        # WS10M = Wind speed at 10 metres.
        # PS = Surface pressure.
        f"?parameters=PRECTOTCORR,T2M,RH2M,WS10M,PS&community=AG"

        # Specifies the geographical coordinates of the location.
        f"&longitude={lon}&latitude={lat}"

        # Specifies the data collection period from 1981 to 2025.
        f"&start=19810101&end=20251231&format=JSON"
    )

    # Sends a request to NASA POWER and waits up to 60 seconds.
    # Converts the received JSON response into a Python dictionary.
    res = requests.get(url, timeout=60).json()

    # Extracts the actual weather measurements from the JSON response.
    data = res["properties"]["parameter"]

    # Converts the extracted weather measurements into a Pandas DataFrame.
    df_loc = pd.DataFrame(data)

    # Converts the YYYYMMDD date index into proper Pandas datetime values.
    df_loc.index = pd.to_datetime(df_loc.index, format="%Y%m%d")

    # Replaces missing-data indicators with NaN.
    df_loc = df_loc.replace(-999.0, np.nan)

    # Adds a column identifying the location from which the data was collected.
    df_loc["location"] = name

    # Adds the current location's DataFrame to the list.
    frames.append(df_loc)

# Combines the weather records from all three locations.
# Groups records by date and calculates the average of each weather parameter.
# This creates one daily regional weather dataset for Kerala's three selected locations.
daily = pd.concat(frames).groupby(level=0)[
    ["PRECTOTCORR", "T2M", "RH2M", "WS10M", "PS"]
].mean()

# Extracts the year from each date and stores it in a separate column.
daily["year"] = daily.index.year

# Extracts the month from each date and stores it in a separate column.
daily["month"] = daily.index.month

# Selects records belonging to June, July, August, and September.
# These four months represent the Indian southwest monsoon period.
# Groups the selected records by year and calculates seasonal weather statistics.
jjas = daily[daily["month"].isin([6, 7, 8, 9])].groupby("year").agg(

    # Adds daily precipitation values to calculate total monsoon rainfall.
    jjas_rain_mm=("PRECTOTCORR", "sum"),

    # Calculates the average temperature during the monsoon.
    jjas_temp_c=("T2M", "mean"),

    # Calculates average monsoon relative humidity.
    jjas_rh=("RH2M", "mean"),

    # Calculates average monsoon wind speed.
    jjas_wind=("WS10M", "mean"),

    # Calculates average monsoon surface pressure.
    jjas_pressure=("PS", "mean"),
)

# Selects records belonging to March, April, and May.
# These months represent the pre-monsoon or summer period.
# Groups the selected records by year and calculates seasonal statistics.
mam = daily[daily["month"].isin([3, 4, 5])].groupby("year").agg(

    # Calculates total rainfall during March, April, and May.
    mam_rain_mm=("PRECTOTCORR", "sum"),

    # Calculates average pre-monsoon temperature.
    mam_temp_c=("T2M", "mean"),

    # Calculates average pre-monsoon relative humidity.
    mam_rh=("RH2M", "mean"),

    # Calculates average pre-monsoon wind speed.
    mam_wind=("WS10M", "mean"),

    # Calculates average pre-monsoon atmospheric pressure.
    mam_pressure=("PS", "mean"),
)

# Downloads NOAA's Oceanic Niño Index (ONI) historical dataset.
# sep=r"\s+" tells Pandas to separate columns using one or more whitespace characters.
oni_raw = pd.read_csv(
    "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt",
    sep=r"\s+"
)

# Reshapes ONI data from a long format into a year-based table.
# Each season becomes a separate column.
# Adds the prefix "oni_" to the seasonal column names.
oni_pivot = oni_raw.pivot(
    index="YR",
    columns="SEAS",
    values="ANOM"
).add_prefix("oni_")

# Downloads NOAA's Relative Oceanic Niño Index (RONI) historical dataset.
roni_raw = pd.read_csv(
    "https://www.cpc.ncep.noaa.gov/data/indices/RONI.ascii.txt",
    sep=r"\s+"
)

# Reshapes the RONI dataset into a year-based table.
# Each seasonal RONI value becomes a separate column.
# Adds the prefix "roni_" to identify these columns.
roni_pivot = roni_raw.pivot(
    index="YR",
    columns="SEAS",
    values="ANOM"
).add_prefix("roni_")

# Stores the URL containing the historical Indian Ocean Dipole Mode Index data.
dmi_url = "https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/dmi.had.long.data"

# Sends an HTTP request to NOAA and retrieves the DMI dataset as text.
dmi_text = requests.get(dmi_url, timeout=30).text

# Creates an empty list to store valid yearly DMI records.
valid_rows = []

# Processes the downloaded DMI dataset one line at a time.
for line in dmi_text.splitlines():

    # Removes unnecessary spaces and splits each line into separate values.
    parts = line.strip().split()

    # Checks whether the line contains exactly 13 values:
    # One year followed by twelve monthly DMI values.
    # Also checks that the first value is a four-digit year.
    if len(parts) == 13 and parts[0].isdigit() and len(parts[0]) == 4:

        # Converts the year into an integer.
        # Converts the twelve monthly DMI measurements into floating-point values.
        # Stores the complete yearly record in valid_rows.
        valid_rows.append([int(parts[0])] + [float(x) for x in parts[1:]])

# Converts the valid yearly DMI records into a Pandas DataFrame.
# Creates one column for the year and twelve columns for monthly measurements.
dmi_df = pd.DataFrame(
    valid_rows,
    columns=["year"] + [f"m_{i}" for i in range(1, 13)]
)

# Replaces missing DMI indicators with NaN.
dmi_df = dmi_df.replace([-9999.0, -999.0], np.nan)

# Sets the year column as the DataFrame index.
dmi_df = dmi_df.set_index("year")

# Calculates the average DMI value for March, April, and May.
dmi_df["dmi_mam"] = dmi_df[
    ["m_3", "m_4", "m_5"]
].mean(axis=1)

# Calculates the average DMI value for June, July, August, and September.
dmi_df["dmi_jjas"] = dmi_df[
    ["m_6", "m_7", "m_8", "m_9"]
].mean(axis=1)

# Combines the seasonal Kerala weather data with ocean-related datasets.
# join() matches records using their year indexes.
# Includes rainfall, temperature, humidity, wind, pressure,
# ONI, RONI, and Indian Ocean Dipole measurements.
df = (
    jjas
    .join(mam)
    .join(oni_pivot)
    .join(roni_pivot)
    .join(dmi_df[["dmi_mam", "dmi_jjas"]])
)

# Calculates the average ONI during June–September.
# Uses the June–July–August (JJA) and July–August–September (JAS) seasons.
df["oni_monsoon"] = df[
    ["oni_JJA", "oni_JAS"]
].mean(axis=1)

# Calculates the average RONI during June–September.
df["roni_monsoon"] = df[
    ["roni_JJA", "roni_JAS"]
].mean(axis=1)

# Defines a function to classify ENSO conditions using RONI values.
def classify_enso(val):

    # Values of +0.5 or higher are classified as El Niño.
    if val >= 0.5:
        return "El Nino"

    # Values of -0.5 or lower are classified as La Niña.
    if val <= -0.5:
        return "La Nina"

    # Values between -0.5 and +0.5 are classified as Neutral.
    return "Neutral"

# Applies the ENSO classification function to every year's monsoon RONI.
# Stores the resulting ENSO phase in a new column.
df["enso_phase"] = df["roni_monsoon"].apply(classify_enso)

# Calculates the percentage difference between each year's monsoon rainfall
# and the overall average rainfall in the dataset.
# Positive values indicate above-average rainfall.
# Negative values indicate below-average rainfall.
df["rain_pct_anomaly"] = (
    (df["jjas_rain_mm"] / df["jjas_rain_mm"].mean() - 1) * 100
)

# Displays the number of missing values present in each column.
print("Missing values:\n", df.isna().sum())

# Saves the final combined dataset as a CSV file.
# The output filename matches the dataset expected by the machine learning script.
df.to_csv("kerala_enso_iod_seasonal.csv")

# Displays the last ten yearly records for selected important variables.
# Includes monsoon rainfall, temperature, RONI, DMI, and ENSO classification.
print(
    df[
        ["jjas_rain_mm", "jjas_temp_c", "roni_monsoon", "dmi_jjas", "enso_phase"]
    ].tail(10)
)
