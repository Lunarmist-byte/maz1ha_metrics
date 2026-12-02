import sys
import pandas as pd

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    mean_absolute_error,
    r2_score,
)

CSV_FILE = "kerala_enso_iod_seasonal.csv"
TRAIN_END_YEAR = 2015
TEST_START_YEAR = 2016
TEST_END_YEAR = 2025

OCEAN_METRICS = [
    "roni_DJF",
    "roni_FMA",
    "roni_MAM",
    "roni_spring_trend",
    "dmi_mam",
]

WEATHER_METRICS = [
    "mam_temp_c",
    "mam_rh",
    "mam_wind",
    "mam_pressure",
    "mam_rain_mm",
    "prev_jjas_rain",
]

ALL_METRICS = OCEAN_METRICS + WEATHER_METRICS
WEATHER_TARGETS = [
    ("Kerala Monsoon Rainfall", "jjas_rain_mm", "mm"),
    ("Kerala Monsoon Temperature", "jjas_temp_c", "°C"),
]

try:
    df = pd.read_csv(CSV_FILE)
except FileNotFoundError:
    print(f"ERROR: Could not find '{CSV_FILE}'.")
    print("Put the CSV in the same folder as this Python script.")
    sys.exit(1)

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

missing_columns = [col for col in required_columns if col not in df.columns]
if missing_columns:
    print("ERROR: The CSV is missing these required columns:")
    for col in missing_columns:
        print(f"  - {col}")
    sys.exit(1)

df["year"] = pd.to_numeric(df["year"], errors="coerce")
df = df.dropna(subset=["year"]).copy()
df["year"] = df["year"].astype(int)
df = df.sort_values("year").drop_duplicates(subset="year", keep="last").reset_index(drop=True)

if df.empty:
    print("ERROR: The CSV contains no usable year records.")
    sys.exit(1)

print("=== DATASET CHECK ===")
print(f"Rows: {len(df)}")
print(f"Available years: {df['year'].min()}–{df['year'].max()}")

ml_df = df.copy()

ml_df["roni_spring_trend"] = ml_df["roni_MAM"] - ml_df["roni_DJF"]

ml_df["prev_jjas_rain"] = ml_df["jjas_rain_mm"].shift(1)

needed_columns = (
    ["year"]
    + ALL_METRICS
    + ["enso_phase", "roni_monsoon", "jjas_rain_mm", "jjas_temp_c"]
)

ml_df = ml_df[needed_columns].copy()

numeric_columns = [
    col for col in needed_columns
    if col not in ("year", "enso_phase")
]
for col in numeric_columns:
    ml_df[col] = pd.to_numeric(ml_df[col], errors="coerce")

ml_df["enso_phase"] = ml_df["enso_phase"].astype("string").str.strip()
ml_df = ml_df.replace([float("inf"), float("-inf")], pd.NA)
ml_df = ml_df.dropna(subset=needed_columns).copy()
ml_df = ml_df.sort_values("year").reset_index(drop=True)

if ml_df.empty:
    print("ERROR: No complete rows remain after feature preparation.")
    sys.exit(1)

train = ml_df[ml_df["year"] <= TRAIN_END_YEAR].copy()
test = ml_df[
    (ml_df["year"] >= TEST_START_YEAR)
    & (ml_df["year"] <= TEST_END_YEAR)
].copy()

print("\n=== CHRONOLOGICAL SPLIT ===")
print(f"Training rows (through {TRAIN_END_YEAR}): {len(train)}")
print(
    f"Testing rows ({TEST_START_YEAR}–{TEST_END_YEAR}): "
    f"{len(test)}"
)

if train.empty:
    print("ERROR: Training set is empty. Check the CSV year range.")
    sys.exit(1)

if test.empty:
    print("ERROR: Test set is empty. Check the CSV year range.")
    print("The supplied dataset should contain years from 2016 to 2025.")
    sys.exit(1)

if train["enso_phase"].nunique() < 2:
    print("ERROR: Training data has fewer than two ENSO classes.")
    sys.exit(1)

enso_clf_eval = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000, class_weight=None),
)
enso_clf_eval.fit(train[OCEAN_METRICS], train["enso_phase"])

phase_predictions = enso_clf_eval.predict(test[OCEAN_METRICS])

enso_reg_eval = make_pipeline(
    StandardScaler(),
    Ridge(alpha=5.0),
)
enso_reg_eval.fit(train[OCEAN_METRICS], train["roni_monsoon"])

roni_predictions = enso_reg_eval.predict(test[OCEAN_METRICS])

print("\n=== MODEL 1: ENSO / MONSOON OCEAN CONDITIONS ===")
print(
    "ENSO phase accuracy: "
    f"{accuracy_score(test['enso_phase'], phase_predictions) * 100:.1f}%"
)
print(
    "Monsoon RONI MAE: "
    f"{mean_absolute_error(test['roni_monsoon'], roni_predictions):.3f}"
)

comparison = pd.DataFrame({
    "Year": test["year"].to_numpy(),
    "Actual ENSO Phase": test["enso_phase"].to_numpy(),
    "Predicted ENSO Phase": phase_predictions,
    "Actual Monsoon RONI": test["roni_monsoon"].to_numpy(),
    "Predicted Monsoon RONI": roni_predictions,
})
print("\nActual vs predicted:")
print(comparison.to_string(index=False))

print("\nENSO confusion matrix (labels shown in order):")
class_labels = list(enso_clf_eval.named_steps["logisticregression"].classes_)
print("Labels:", class_labels)
print(confusion_matrix(test["enso_phase"], phase_predictions, labels=class_labels))

weather_inputs = ALL_METRICS

for label, target_column, unit in WEATHER_TARGETS:
    print(f"\n=== MODEL 2: {label} ({TEST_START_YEAR}–{TEST_END_YEAR}) ===")

    models = {
        "Simple Average Baseline": DummyRegressor(strategy="mean"),
        "Ridge Regression": make_pipeline(
            StandardScaler(),
            Ridge(alpha=10.0),
        ),
        "Random Forest (Shallow)": RandomForestRegressor(
            n_estimators=200,
            max_depth=3,
            min_samples_leaf=2,
            random_state=42,
        ),
    }

    for model_name, model in models.items():
        model.fit(train[weather_inputs], train[target_column])
        predictions = model.predict(test[weather_inputs])

        mae = mean_absolute_error(test[target_column], predictions)
        r2 = r2_score(test[target_column], predictions)

        print(
            f"{model_name:26s} | "
            f"MAE: {mae:8.2f} {unit} | "
            f"R²: {r2:7.3f}"
        )

final_enso_clf = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000),
)
final_enso_clf.fit(ml_df[OCEAN_METRICS], ml_df["enso_phase"])

final_enso_reg = make_pipeline(
    StandardScaler(),
    Ridge(alpha=5.0),
)
final_enso_reg.fit(ml_df[OCEAN_METRICS], ml_df["roni_monsoon"])

rain_model = make_pipeline(
    StandardScaler(),
    Ridge(alpha=10.0),
)
rain_model.fit(ml_df[weather_inputs], ml_df["jjas_rain_mm"])

temp_model = make_pipeline(
    StandardScaler(),
    Ridge(alpha=10.0),
)
temp_model.fit(ml_df[weather_inputs], ml_df["jjas_temp_c"])

historical_average_rain = ml_df["jjas_rain_mm"].mean()

def predict_from_metrics(
    roni_djf,
    roni_fma,
    roni_mam,
    dmi_mam,
    mam_temp_c,
    mam_rh,
    mam_wind,
    mam_pressure,
    mam_rain_mm,
    prev_jjas_rain,
):

    row = pd.DataFrame([{
        "roni_DJF": roni_djf,
        "roni_FMA": roni_fma,
        "roni_MAM": roni_mam,
        "roni_spring_trend": roni_mam - roni_djf,
        "dmi_mam": dmi_mam,
        "mam_temp_c": mam_temp_c,
        "mam_rh": mam_rh,
        "mam_wind": mam_wind,
        "mam_pressure": mam_pressure,
        "mam_rain_mm": mam_rain_mm,
        "prev_jjas_rain": prev_jjas_rain,
    }])

    row = row[ALL_METRICS]

    phase = final_enso_clf.predict(row[OCEAN_METRICS])[0]
    probabilities = final_enso_clf.predict_proba(row[OCEAN_METRICS])[0]
    classes = final_enso_clf.named_steps["logisticregression"].classes_
    phase_probabilities = {
        class_name: round(float(probability * 100), 1)
        for class_name, probability in zip(classes, probabilities)
    }

    predicted_roni = final_enso_reg.predict(row[OCEAN_METRICS])[0]
    estimated_rain = rain_model.predict(row)[0]
    estimated_temp = temp_model.predict(row)[0]

    percentage_difference = (
        (estimated_rain / historical_average_rain) - 1
    ) * 100 if historical_average_rain else 0

    print("\n=== LIVE WHAT-IF PREDICTION ===")
    print(f"Predicted ENSO phase: {phase}")
    print(f"ENSO class probabilities: {phase_probabilities}")
    print(f"Predicted monsoon RONI: {predicted_roni:.3f}")
    print(
        f"Predicted Kerala JJAS rainfall: {estimated_rain:.0f} mm "
        f"({percentage_difference:+.1f}% vs historical average)"
    )
    print(f"Predicted Kerala JJAS temperature: {estimated_temp:.2f} °C")
    print(
        "\nNote: These are statistical estimates from the supplied "
        "historical dataset, not official seasonal forecasts."
    )

if __name__ == "__main__":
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
