from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, confusion_matrix, mean_absolute_error, r2_score

# --- Step 1: Build Early-Year (Winter + Spring) Metrics ---
ml_df = df.copy()
ml_df["roni_spring_trend"] = ml_df["roni_MAM"] - ml_df["roni_DJF"]
ml_df["prev_jjas_rain"] = ml_df["jjas_rain_mm"].shift(1)

ocean_metrics = ["roni_DJF", "roni_FMA", "roni_MAM", "roni_spring_trend", "dmi_mam"]
weather_metrics = [
    "mam_temp_c", "mam_rh", "mam_wind", "mam_pressure",
    "mam_rain_mm", "prev_jjas_rain"
]
all_metrics = ocean_metrics + weather_metrics

needed_cols = all_metrics + ["enso_phase", "roni_monsoon", "jjas_rain_mm", "jjas_temp_c"]
ml_df = ml_df[needed_cols].dropna()

# Split in real calendar order: Train 1982–2015 | Test 2016–2025
train = ml_df.loc[:2015].copy()
test = ml_df.loc[2016:].copy()

# --- Step 2: Model 1 — Predict El Nino / La Nina / Neutral ---
enso_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
enso_clf.fit(train[ocean_metrics], train["enso_phase"])
phase_preds = enso_clf.predict(test[ocean_metrics])

enso_reg = make_pipeline(StandardScaler(), Ridge(alpha=5.0))
enso_reg.fit(train[ocean_metrics], train["roni_monsoon"])
train["pred_roni"] = enso_reg.predict(train[ocean_metrics])
test["pred_roni"] = enso_reg.predict(test[ocean_metrics])

print("=== MODEL 1: Predicting Upcoming ENSO Phase (2016–2025) ===")
print(f"Phase Accuracy: {accuracy_score(test['enso_phase'], phase_preds) * 100:.1f}%")
print(f"RONI Score Avg Miss (MAE): {mean_absolute_error(test['roni_monsoon'], test['pred_roni']):.2f} °C")
print("Actual vs Predicted Table:")
print(pd.DataFrame({"Actual": test["enso_phase"], "Predicted": phase_preds}))

# --- Step 3: Model 2 — Predict Kerala Monsoon Rain & Temperature ---
weather_inputs = all_metrics + ["pred_roni"]

for label, target_col, unit in [
    ("Kerala Monsoon Rainfall", "jjas_rain_mm", "mm"),
    ("Kerala Monsoon Temperature", "jjas_temp_c", "°C"),
]:
    print(f"\n=== MODEL 2: Predicting {label} (2016–2025) ===")
    models = {
        "Simple Average Baseline": DummyRegressor(strategy="mean"),
        "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "Random Forest (Shallow)": RandomForestRegressor(n_estimators=100, max_depth=3, random_state=42),
    }
    for name, model in models.items():
        model.fit(train[weather_inputs], train[target_col])
        preds = model.predict(test[weather_inputs])
        mae = mean_absolute_error(test[target_col], preds)
        r2 = r2_score(test[target_col], preds)
        print(f"{name:26s} | Avg Miss (MAE): {mae:6.1f} {unit} | R2: {r2:6.2f}")

# Fit final Ridge models for our interactive tester
rain_model = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(train[weather_inputs], train["jjas_rain_mm"])
temp_model = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(train[weather_inputs], train["jjas_temp_c"])

# --- Step 4: Try Your Own Metrics ("What-If" Predictor) ---
def predict_from_metrics(roni_djf, roni_fma, roni_mam, dmi_mam,
                         mam_temp_c, mam_rh, mam_wind, mam_pressure,
                         mam_rain_mm, prev_jjas_rain):
    row = pd.DataFrame([{
        "roni_DJF": roni_djf, "roni_FMA": roni_fma, "roni_MAM": roni_mam,
        "roni_spring_trend": roni_mam - roni_djf, "dmi_mam": dmi_mam,
        "mam_temp_c": mam_temp_c, "mam_rh": mam_rh, "mam_wind": mam_wind,
        "mam_pressure": mam_pressure, "mam_rain_mm": mam_rain_mm,
        "prev_jjas_rain": prev_jjas_rain,
    }])
    phase = enso_clf.predict(row[ocean_metrics])[0]
    probs = dict(zip(enso_clf.classes_, (enso_clf.predict_proba(row[ocean_metrics])[0] * 100).round(1)))
    row["pred_roni"] = enso_reg.predict(row[ocean_metrics])

    est_rain = rain_model.predict(row[weather_inputs])[0]
    est_temp = temp_model.predict(row[weather_inputs])[0]
    avg_rain = train["jjas_rain_mm"].mean()
    pct_diff = (est_rain / avg_rain - 1) * 100

    print("\n--- LIVE PREDICTION FROM YOUR METRICS ---")
    print(f"Predicted ENSO Phase : {phase}  (Chances %: {probs})")
    print(f"Predicted Monsoon Rain: {est_rain:.0f} mm  ({pct_diff:+.1f}% vs normal)")
    print(f"Predicted Monsoon Temp: {est_temp:.2f} °C")

# Example test: Warming Pacific (El Nino building) + hot, dry spring in Kerala
predict_from_metrics(
    roni_djf=0.1, roni_fma=0.4, roni_mam=0.8, dmi_mam=-0.2,
    mam_temp_c=30.2, mam_rh=74.0, mam_wind=2.6, mam_pressure=100.6,
    mam_rain_mm=180.0, prev_jjas_rain=1950.0
)
