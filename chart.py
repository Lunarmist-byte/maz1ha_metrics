
import matplotlib.pyplot as plt  # Used to create charts, graphs, and figures.
import seaborn as sns  # Provides advanced statistical visualizations.
from scipy.stats import pearsonr  # Calculates Pearson correlation and its p-value.

# Defines colors for the three ENSO phases.
# El Niño = Red, Neutral = Grey, La Niña = Blue.
palette = {
    "El Nino": "#d62728",
    "Neutral": "#7f7f7f",
    "La Nina": "#1f77b4"
}

# Creates a figure containing four subplots arranged in 2 rows and 2 columns.
# figsize controls the overall width and height of the figure.
fig, axes = plt.subplots(2, 2, figsize=(14, 10))


# ==========================================
# CHART 1: YEARLY MONSOON RAINFALL ANOMALY
# ==========================================

# Assigns a color to each year based on its ENSO phase.
# Each rainfall bar will have the color corresponding to its ENSO classification.
colors = df["enso_phase"].map(palette)

# Creates a bar chart showing yearly rainfall percentage anomalies.
# df.index represents the years.
# rain_pct_anomaly represents the percentage above or below average rainfall.
axes[0, 0].bar(
    df.index,
    df["rain_pct_anomaly"],
    color=colors
)

# Draws a horizontal line at zero.
# Zero represents the historical average rainfall.
axes[0, 0].axhline(0, color="black", lw=1)

# Draws a dashed red line at -19%.
# This represents the IMD threshold used to identify deficient rainfall.
axes[0, 0].axhline(
    -19,
    color="red",
    ls="--",
    lw=1,
    label="IMD Dry Line (-19%)"
)

# Draws a dashed blue line at +19%.
# This represents the IMD threshold used to identify excess rainfall.
axes[0, 0].axhline(
    19,
    color="blue",
    ls="--",
    lw=1,
    label="IMD Wet Line (+19%)"
)

# Adds a title to the first chart.
axes[0, 0].set_title("Kerala Monsoon Rain (% vs. Average) by Phase")

# Labels the vertical axis with the rainfall anomaly percentage.
axes[0, 0].set_ylabel("% Above / Below Average")

# Displays the legend explaining the horizontal reference lines.
axes[0, 0].legend()


# ==========================================
# CHART 2: RAINFALL DISTRIBUTION BY ENSO PHASE
# ==========================================

# Defines the order in which ENSO categories should appear on the horizontal axis.
order = ["El Nino", "Neutral", "La Nina"]

# Creates a boxplot showing the distribution of Kerala monsoon rainfall
# for each ENSO phase.
# A boxplot displays the median, quartiles, and potential outliers.
sns.boxplot(
    data=df,
    x="enso_phase",
    y="jjas_rain_mm",
    order=order,
    palette=palette,
    ax=axes[0, 1]
)

# Adds individual black data points over the boxplot.
# Each point represents one year's monsoon rainfall.
# alpha controls the transparency of the points.
sns.stripplot(
    data=df,
    x="enso_phase",
    y="jjas_rain_mm",
    order=order,
    color="black",
    alpha=0.6,
    ax=axes[0, 1]
)

# Adds a title to the second chart.
axes[0, 1].set_title("Monsoon Rain Spread by Phase")

# Labels the vertical axis with rainfall measured in millimetres.
axes[0, 1].set_ylabel("Rainfall (mm)")


# ==========================================
# CHART 3: RONI VS KERALA MONSOON RAINFALL
# ==========================================

# Calculates Pearson's correlation coefficient between:
# Monsoon RONI and Kerala monsoon rainfall.
# r represents the strength and direction of the linear relationship.
# p_val represents the statistical significance of the correlation.
r, p_val = pearsonr(
    df["roni_monsoon"],
    df["jjas_rain_mm"]
)

# Creates a regression plot.
# Displays individual data points and a fitted linear regression line.
# scatter_kws controls the appearance of the individual points.
sns.regplot(
    data=df,
    x="roni_monsoon",
    y="jjas_rain_mm",
    ax=axes[1, 0],
    scatter_kws={"alpha": 0.7}
)

# Adds a chart title containing the calculated correlation coefficient
# and its p-value.
axes[1, 0].set_title(
    f"Monsoon RONI vs. Kerala Rain (r = {r:.2f}, p = {p_val:.3f})"
)

# Labels the horizontal axis with monsoon RONI.
axes[1, 0].set_xlabel("Monsoon RONI (°C)")

# Labels the vertical axis with Kerala monsoon rainfall.
axes[1, 0].set_ylabel("Monsoon Rain (mm)")


# ==========================================
# CHART 4: MONTHLY RAINFALL BY ENSO PHASE
# ==========================================

# Groups the daily weather data by year and month.
# Adds all daily precipitation values to calculate monthly rainfall totals.
monthly = daily.groupby(
    ["year", "month"]
)["PRECTOTCORR"].sum().reset_index()

# Adds the ENSO phase corresponding to each year.
# left_on="year" matches the monthly dataset's year column.
# right_index=True matches the year index in the main dataset.
monthly = monthly.merge(
    df[["enso_phase"]],
    left_on="year",
    right_index=True
)

# Creates a line chart showing average monthly rainfall patterns
# for El Niño, Neutral, and La Niña years.
# hue separates the three ENSO phases using different colors.
# marker="o" adds circular markers to the data points.
# errorbar=None disables the default confidence interval display.
sns.lineplot(
    data=monthly,
    x="month",
    y="PRECTOTCORR",
    hue="enso_phase",
    palette=palette,
    marker="o",
    errorbar=None,
    ax=axes[1, 1]
)

# Adds a title to the fourth chart.
axes[1, 1].set_title("Kerala Monthly Rain by ENSO Phase")

# Sets the horizontal axis ticks to represent all twelve months.
axes[1, 1].set_xticks(range(1, 13))

# Labels the horizontal axis as month.
axes[1, 1].set_xlabel("Month")

# Labels the vertical axis as monthly rainfall in millimetres.
axes[1, 1].set_ylabel("Monthly Rain (mm)")


# ==========================================
# FINAL DISPLAY
# ==========================================

# Automatically adjusts spacing between charts.
# Prevents titles, labels, and charts from overlapping.
plt.tight_layout()

# Displays the complete figure containing all four charts.
plt.show()
