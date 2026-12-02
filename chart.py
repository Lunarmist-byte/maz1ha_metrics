import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr

palette = {"El Nino": "#d62728", "Neutral": "#7f7f7f", "La Nina": "#1f77b4"}
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Chart 1: Yearly Monsoon Rain (% Above/Below Average)
colors = df["enso_phase"].map(palette)
axes[0, 0].bar(df.index, df["rain_pct_anomaly"], color=colors)
axes[0, 0].axhline(0, color="black", lw=1)
axes[0, 0].axhline(-19, color="red", ls="--", lw=1, label="IMD Dry Line (-19%)")
axes[0, 0].axhline(19, color="blue", ls="--", lw=1, label="IMD Wet Line (+19%)")
axes[0, 0].set_title("Kerala Monsoon Rain (% vs. Average) by Phase")
axes[0, 0].set_ylabel("% Above / Below Average")
axes[0, 0].legend()

# Chart 2: Spread of Rain Across Phases
order = ["El Nino", "Neutral", "La Nina"]
sns.boxplot(data=df, x="enso_phase", y="jjas_rain_mm", order=order, palette=palette, ax=axes[0, 1])
sns.stripplot(data=df, x="enso_phase", y="jjas_rain_mm", order=order, color="black", alpha=0.6, ax=axes[0, 1])
axes[0, 1].set_title("Monsoon Rain Spread by Phase")
axes[0, 1].set_ylabel("Rainfall (mm)")

# Chart 3: Ocean Index vs. Kerala Monsoon Rain
r, p_val = pearsonr(df["roni_monsoon"], df["jjas_rain_mm"])
sns.regplot(data=df, x="roni_monsoon", y="jjas_rain_mm", ax=axes[1, 0], scatter_kws={"alpha": 0.7})
axes[1, 0].set_title(f"Monsoon RONI vs. Kerala Rain (r = {r:.2f}, p = {p_val:.3f})")
axes[1, 0].set_xlabel("Monsoon RONI (°C)")
axes[1, 0].set_ylabel("Monsoon Rain (mm)")

# Chart 4: Average Rain Each Month by Phase
monthly = daily.groupby(["year", "month"])["PRECTOTCORR"].sum().reset_index()
monthly = monthly.merge(df[["enso_phase"]], left_on="year", right_index=True)
sns.lineplot(data=monthly, x="month", y="PRECTOTCORR", hue="enso_phase", palette=palette, marker="o", errorbar=None, ax=axes[1, 1])
axes[1, 1].set_title("Kerala Monthly Rain by ENSO Phase")
axes[1, 1].set_xticks(range(1, 13))
axes[1, 1].set_xlabel("Month")
axes[1, 1].set_ylabel("Monthly Rain (mm)")

plt.tight_layout()
plt.show()
