
import sys  # Provides access to system functions, including exiting the program.
import pandas as pd  # Used for loading, processing, and manipulating CSV data.

from sklearn.dummy import DummyRegressor  # Creates a simple baseline regression model.
from sklearn.linear_model import LogisticRegression, Ridge  # Imports classification and regression algorithms.
from sklearn.pipeline import make_pipeline  # Combines preprocessing and machine learning models.
from sklearn.preprocessing import StandardScaler  # Standardizes numerical features.
from sklearn.ensemble import RandomForestRegressor  # Imports the Random Forest regression algorithm.
from sklearn.metrics import (
    accuracy_score,  # Measures classification accuracy.
    confusion_matrix,  # Shows correct and incorrect classification counts.
    mean_absolute_error,  # Measures average prediction error.
    r2_score,  # Measures how well a regression model explains variations in data.
)

# Name of the CSV dataset containing Kerala weather and ocean-related measurements.
CSV_FILE = "kerala_enso_iod_seasonal.csv"

# Years up to 2015 are used for training the models.
TRAIN_END_YEAR = 2015

# Testing starts from 2016.
TEST_START_YEAR = 2016

# Testing ends at 2025.
TEST_END_YEAR = 2025

# Ocean-related measurements used to predict ENSO conditions.
OCEAN_METRICS = [
    "roni_DJF",  # Relative Oceanic Niño Index during December–January–February.
    "roni_FMA",  # Relative Oceanic Niño Index during February–March–April.
    "roni_MAM",  # Relative Oceanic Niño Index during March–April–May.
    "roni_spring_trend",  # Change in RONI between winter and spring.
    "dmi_mam",  # Indian Ocean Dipole Mode Index during March–April–May.
]

# Weather measurements used to predict Kerala's monsoon conditions.
WEATHER_METRICS = [
    "mam_temp_c",  # Kerala's average temperature during March–April–May.
    "mam_rh",  # Relative humidity during March–April–May.
    "mam_wind",  # Wind measurement during March–April–May.
    "mam_pressure",  # Atmospheric pressure during March–April–May.
    "mam_rain_mm",  # Rainfall during March–April–May.
    "prev_jjas_rain",  # Previous year's June–September rainfall.
]

# Combines ocean and weather measurements into one feature list.
ALL_METRICS = OCEAN_METRICS + WEATHER_METRICS

# Defines the weather variables that the models must predict.
# Each tuple contains the display name, CSV column name, and measurement unit.
WEATHER_TARGETS = [
    ("Kerala Monsoon Rainfall", "jjas_rain_mm", "mm"),
    ("Kerala Monsoon Temperature", "jjas_temp_c", "°C"),
]

try:
    # Reads the CSV dataset into a Pandas DataFrame.
    df = pd.read_csv(CSV_FILE)

except FileNotFoundError:
    # Displays an error if the CSV file cannot be found.
    print(f"ERROR: Could not find '{CSV_FILE}'.")
    print("Put the CSV in the same folder as this Python script.")
    sys.exit(1)  # Stops the program because the dataset is unavailable.

# Lists all columns that must exist in the dataset.
required_columns = [
    "year",
    "jjas_rain_mm",
    "jjas_temp_c",
    "roni_DJF",
    "roni_FMA",
    "roni_MAM",
    "dmi_mam",
    "mam_temp_c",
    "mam_rh",
    "mam_wind",
    "mam_pressure",
    "mam_rain_mm",
    "enso_phase",
    "roni_monsoon",
]

# Identifies required columns that are missing from the CSV.
missing_columns = [col for col in required_columns if col not in df.columns]

if missing_columns:
    # Displays an error if any required dataset column is missing.
    print("ERROR: The CSV is missing these required columns:")

    for col in missing_columns:
        print(f"  - {col}")  # Prints each missing column name.

    sys.exit(1)  # Stops execution if the dataset structure is incorrect.

# Converts the year column into numerical values.
# Invalid year values are converted into NaN.
df["year"] = pd.to_numeric(df["year"], errors="coerce")

# Removes rows where the year is missing or invalid.
df = df.dropna(subset=["year"]).copy()

# Converts the year values into integers.
df["year"] = df["year"].astype(int)

# Sorts the dataset chronologically.
# Removes duplicate years, keeping the last occurrence.
df = df.sort_values("year").drop_duplicates(
    subset="year", keep="last"
).reset_index(drop=True)

if df.empty:
    # Checks whether the dataset contains any usable records.
    print("ERROR: The CSV contains no usable year records.")
    sys.exit(1)

print("=== DATASET CHECK ===")

# Displays the number of available records.
print(f"Rows: {len(df)}")

# Displays the earliest and latest years in the dataset.
print(f"Available years: {df['year'].min()}–{df['year'].max()}")

# Creates a separate copy for machine learning preparation.
ml_df = df.copy()

# Calculates the difference between spring and winter RONI.
# This helps represent how ENSO conditions change during spring.
ml_df["roni_spring_trend"] = ml_df["roni_MAM"] - ml_df["roni_DJF"]

# Creates a new column containing the previous year's monsoon rainfall.
# shift(1) moves the rainfall values down by one row.
ml_df["prev_jjas_rain"] = ml_df["jjas_rain_mm"].shift(1)

# Selects only the columns needed for machine learning.
needed_columns = (
    ["year"]
    + ALL_METRICS
    + ["enso_phase", "roni_monsoon", "jjas_rain_mm", "jjas_temp_c"]
)

# Creates a dataset containing only the selected columns.
ml_df = ml_df[needed_columns].copy()

# Identifies all columns that must contain numerical values.
numeric_columns = [
    col for col in needed_columns
    if col not in ("year", "enso_phase")
]

# Converts the selected columns into numerical data.
# Invalid values are replaced with NaN.
for col in numeric_columns:
    ml_df[col] = pd.to_numeric(ml_df[col], errors="coerce")

# Removes unnecessary spaces from ENSO phase labels.
ml_df["enso_phase"] = ml_df["enso_phase"].astype("string").str.strip()

# Replaces positive and negative infinity values with missing values.
ml_df = ml_df.replace([float("inf"), float("-inf")], pd.NA)

# Removes rows containing missing values in any required column.
ml_df = ml_df.dropna(subset=needed_columns).copy()

# Sorts the cleaned machine learning dataset by year.
ml_df = ml_df.sort_values("year").reset_index(drop=True)

if ml_df.empty:
    # Stops the program if no complete records remain.
    print("ERROR: No complete rows remain after feature preparation.")
    sys.exit(1)

# Creates the training dataset using records up to 2015.
train = ml_df[ml_df["year"] <= TRAIN_END_YEAR].copy()

# Creates the testing dataset using records from 2016 to 2025.
test = ml_df[
    (ml_df["year"] >= TEST_START_YEAR)
    & (ml_df["year"] <= TEST_END_YEAR)
].copy()

print("\n=== CHRONOLOGICAL SPLIT ===")

# Displays the number of training records.
print(f"Training rows (through {TRAIN_END_YEAR}): {len(train)}")

# Displays the number of testing records.
print(
    f"Testing rows ({TEST_START_YEAR}–{TEST_END_YEAR}): "
    f"{len(test)}"
)

if train.empty:
    # Checks whether the training dataset contains records.
    print("ERROR: Training set is empty. Check the CSV year range.")
    sys.exit(1)

if test.empty:
    # Checks whether the testing dataset contains records.
    print("ERROR: Test set is empty. Check the CSV year range.")
    print("The supplied dataset should contain years from 2016 to 2025.")
    sys.exit(1)

if train["enso_phase"].nunique() < 2:
    # Logistic Regression requires at least two different classes.
    print("ERROR: Training data has fewer than two ENSO classes.")
    sys.exit(1)

# Creates the ENSO classification model.
enso_clf_eval = make_pipeline(
    StandardScaler(),  # Standardizes ocean measurements before training.
    LogisticRegression(max_iter=1000, class_weight=None),  # Classifies ENSO phases.
)

# Trains the classification model using historical ocean measurements.
enso_clf_eval.fit(train[OCEAN_METRICS], train["enso_phase"])

# Predicts ENSO phases for the testing years.
phase_predictions = enso_clf_eval.predict(test[OCEAN_METRICS])

# Creates a regression model to predict monsoon RONI.
enso_reg_eval = make_pipeline(
    StandardScaler(),  # Standardizes input features.
    Ridge(alpha=5.0),  # Uses Ridge Regression to predict numerical RONI values.
)

# Trains the RONI prediction model using historical ocean measurements.
enso_reg_eval.fit(train[OCEAN_METRICS], train["roni_monsoon"])

# Predicts monsoon RONI values for the testing years.
roni_predictions = enso_reg_eval.predict(test[OCEAN_METRICS])

print("\n=== MODEL 1: ENSO / MONSOON OCEAN CONDITIONS ===")

# Calculates and displays the percentage of correctly predicted ENSO phases.
print(
    "ENSO phase accuracy: "
    f"{accuracy_score(test['enso_phase'], phase_predictions) * 100:.1f}%"
)

# Calculates the average absolute difference between actual and predicted RONI.
print(
    "Monsoon RONI MAE: "
    f"{mean_absolute_error(test['roni_monsoon'], roni_predictions):.3f}"
)

# Creates a comparison table containing actual and predicted results.
comparison = pd.DataFrame({
    "Year": test["year"].to_numpy(),
    "Actual ENSO Phase": test["enso_phase"].to_numpy(),
    "Predicted ENSO Phase": phase_predictions,
    "Actual Monsoon RONI": test["roni_monsoon"].to_numpy(),
    "Predicted Monsoon RONI": roni_predictions,
})

print("\nActual vs predicted:")

# Displays the comparison table without row indexes.
print(comparison.to_string(index=False))

print("\nENSO confusion matrix (labels shown in order):")

# Extracts the ENSO classes recognized by the trained Logistic Regression model.
class_labels = list(enso_clf_eval.named_steps["logisticregression"].classes_)

# Displays the order of ENSO classes.
print("Labels:", class_labels)

# Displays the confusion matrix comparing actual and predicted ENSO classes.
print(confusion_matrix(test["enso_phase"], phase_predictions, labels=class_labels))

# Uses all ocean and weather measurements for weather predictions.
weather_inputs = ALL_METRICS

# Loops through rainfall and temperature prediction targets.
for label, target_column, unit in WEATHER_TARGETS:

    # Displays the name of the weather variable being evaluated.
    print(f"\n=== MODEL 2: {label} ({TEST_START_YEAR}–{TEST_END_YEAR}) ===")

    # Creates three different regression models for comparison.
    models = {
        # Predicts the average training value for every test record.
        "Simple Average Baseline": DummyRegressor(strategy="mean"),

        # Ridge Regression uses standardized inputs and regularization.
        "Ridge Regression": make_pipeline(
            StandardScaler(),
            Ridge(alpha=10.0),
        ),

        # Random Forest combines multiple decision trees.
        # max_depth limits tree complexity to reduce overfitting.
        "Random Forest (Shallow)": RandomForestRegressor(
            n_estimators=200,  # Builds 200 decision trees.
            max_depth=3,  # Limits each tree to three levels.
            min_samples_leaf=2,  # Requires at least two samples in each leaf.
            random_state=42,  # Makes results reproducible.
        ),
    }

    # Trains and evaluates each regression model.
    for model_name, model in models.items():

        # Trains the current model using historical weather inputs and target values.
        model.fit(train[weather_inputs], train[target_column])

        # Predicts rainfall or temperature for the testing dataset.
        predictions = model.predict(test[weather_inputs])

        # Calculates the Mean Absolute Error.
        mae = mean_absolute_error(test[target_column], predictions)

        # Calculates the R-squared score.
        r2 = r2_score(test[target_column], predictions)

        # Displays model performance with the corresponding measurement unit.
        print(
            f"{model_name:26s} | "
            f"MAE: {mae:8.2f} {unit} | "
            f"R²: {r2:7.3f}"
        )

# Creates the final ENSO classification model using all available cleaned data.
final_enso_clf = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000),
)

# Trains the final ENSO classifier on the complete dataset.
final_enso_clf.fit(ml_df[OCEAN_METRICS], ml_df["enso_phase"])

# Creates the final monsoon RONI regression model.
final_enso_reg = make_pipeline(
    StandardScaler(),
    Ridge(alpha=5.0),
)

# Trains the final RONI model using all available ocean measurements.
final_enso_reg.fit(ml_df[OCEAN_METRICS], ml_df["roni_monsoon"])

# Creates the final Kerala rainfall prediction model.
rain_model = make_pipeline(
    StandardScaler(),
    Ridge(alpha=10.0),
)

# Trains the rainfall model using all historical weather and ocean measurements.
rain_model.fit(ml_df[weather_inputs], ml_df["jjas_rain_mm"])

# Creates the final Kerala temperature prediction model.
temp_model = make_pipeline(
    StandardScaler(),
    Ridge(alpha=10.0),
)

# Trains the temperature model using all historical weather and ocean measurements.
temp_model.fit(ml_df[weather_inputs], ml_df["jjas_temp_c"])

# Calculates the historical average Kerala monsoon rainfall.
historical_average_rain = ml_df["jjas_rain_mm"].mean()

# Defines a function that accepts user-provided ocean and weather measurements.
def predict_from_metrics(
    roni_djf,  # RONI during December–January–February.
    roni_fma,  # RONI during February–March–April.
    roni_mam,  # RONI during March–April–May.
    dmi_mam,  # Indian Ocean Dipole index during March–April–May.
    mam_temp_c,  # Average March–May temperature.
    mam_rh,  # March–May relative humidity.
    mam_wind,  # March–May wind measurement.
    mam_pressure,  # March–May atmospheric pressure.
    mam_rain_mm,  # March–May rainfall.
    prev_jjas_rain,  # Previous year's monsoon rainfall.
):

    # Creates a one-row DataFrame containing the supplied measurements.
    row = pd.DataFrame([{
        "roni_DJF": roni_djf,
        "roni_FMA": roni_fma,
        "roni_MAM": roni_mam,

        # Calculates the spring RONI trend from the supplied values.
        "roni_spring_trend": roni_mam - roni_djf,

        "dmi_mam": dmi_mam,
        "mam_temp_c": mam_temp_c,
        "mam_rh": mam_rh,
        "mam_wind": mam_wind,
        "mam_pressure": mam_pressure,
        "mam_rain_mm": mam_rain_mm,
        "prev_jjas_rain": prev_jjas_rain,
    }])

    # Arranges the input columns in the same order used during model training.
    row = row[ALL_METRICS]

    # Predicts the ENSO phase using the final classification model.
    phase = final_enso_clf.predict(row[OCEAN_METRICS])[0]

    # Calculates the probability of each possible ENSO phase.
    probabilities = final_enso_clf.predict_proba(row[OCEAN_METRICS])[0]

    # Retrieves the ENSO class names recognized by the classifier.
    classes = final_enso_clf.named_steps["logisticregression"].classes_

    # Combines class names and probabilities into a dictionary.
    # Converts probability values into percentages rounded to one decimal place.
    phase_probabilities = {
        class_name: round(float(probability * 100), 1)
        for class_name, probability in zip(classes, probabilities)
    }

    # Predicts the monsoon RONI value using Ridge Regression.
    predicted_roni = final_enso_reg.predict(row[OCEAN_METRICS])[0]

    # Predicts Kerala's June–September rainfall in millimetres.
    estimated_rain = rain_model.predict(row)[0]

    # Predicts Kerala's June–September temperature in degrees Celsius.
    estimated_temp = temp_model.predict(row)[0]

    # Calculates how much predicted rainfall differs from historical average.
    # A positive value means above-average rainfall.
    # A negative value means below-average rainfall.
    percentage_difference = (
        (estimated_rain / historical_average_rain) - 1
    ) * 100 if historical_average_rain else 0

    print("\n=== LIVE WHAT-IF PREDICTION ===")

    # Displays the predicted ENSO phase.
    print(f"Predicted ENSO phase: {phase}")

    # Displays the probability of belonging to each ENSO phase.
    print(f"ENSO class probabilities: {phase_probabilities}")

    # Displays the predicted monsoon RONI value.
    print(f"Predicted monsoon RONI: {predicted_roni:.3f}")

    # Displays predicted rainfall and its percentage difference from historical average.
    print(
        f"Predicted Kerala JJAS rainfall: {estimated_rain:.0f} mm "
        f"({percentage_difference:+.1f}% vs historical average)"
    )

    # Displays predicted monsoon temperature.
    print(f"Predicted Kerala JJAS temperature: {estimated_temp:.2f} °C")

    # Explains that the predictions are statistical estimates, not official forecasts.
    print(
        "\nNote: These are statistical estimates from the supplied "
        "historical dataset, not official seasonal forecasts."
    )

# Checks whether this Python file is being executed directly.
# Prevents the prediction function from running automatically when imported elsewhere.
if __name__ == "__main__":

    # Calls the prediction function with sample ocean and weather measurements.
    predict_from_metrics(
        roni_djf=0.1,
        roni_fma=0.4,
        roni_mam=0.8,
        dmi_mam=-0.2,
        mam_temp_c=30.2,
        mam_rh=74.0,
        mam_wind=2.6,
        mam_pressure=100.6,
        mam_rain_mm=180.0,
        prev_jjas_rain=1950.0,
    )
