"""
Exploratory Data Analysis of the Global Landslide Catalog
(reconstruction of the analysis described in the Team Yellow EDA report)

Input : Global_Landslide_Catalog_Export.csv
Output: figures saved in ./figures and tables printed / saved in ./tables
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import chi2_contingency, mannwhitneyu
from sklearn.metrics import mutual_info_score

sns.set_style("whitegrid")
os.makedirs("figures", exist_ok=True)
os.makedirs("tables", exist_ok=True)

CSV_PATH = "Global_Landslide_Catalog_Export.csv"


# ---------------------------------------------------------------------
# 1. LOAD
# ---------------------------------------------------------------------
raw = pd.read_csv(CSV_PATH)
raw["event_date"] = pd.to_datetime(raw["event_date"], errors="coerce", format="mixed")

print("Shape:", raw.shape)
print("Memory (MB):", round(raw.memory_usage(deep=True).sum() / 1e6, 1))
print(raw.dtypes.value_counts())


# ---------------------------------------------------------------------
# 2. CLASS DISTRIBUTION (raw, log scale) -> Figure 1
# ---------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
cat_raw = raw["landslide_category"].value_counts()
trg_raw = raw["landslide_trigger"].value_counts()

axes[0].barh(cat_raw.index[::-1], cat_raw.values[::-1], color="#2b7099")
axes[0].set_xscale("log")
axes[0].set_title("Landslide category (raw, log scale)")
axes[0].set_xlabel("Number of records (log scale)")

axes[1].barh(trg_raw.index[::-1], trg_raw.values[::-1], color="#63a4c8")
axes[1].set_xscale("log")
axes[1].set_title("Landslide trigger (raw, log scale)")
axes[1].set_xlabel("Number of records (log scale)")
plt.tight_layout()
plt.savefig("figures/fig1_category_trigger.png", dpi=150)
plt.close()


# ---------------------------------------------------------------------
# 3. DATA QUALITY ASSESSMENT
# ---------------------------------------------------------------------
miss = (raw.isna().mean() * 100).sort_values(ascending=False).round(1)
print("\nMissing values (%):\n", miss[miss > 0])

print("\nTest records:", (raw["event_import_source"] == "test").sum())
test_rows = raw[raw["event_import_source"] == "test"]
print("Test records date range:", test_rows["event_date"].min(), "-", test_rows["event_date"].max())
print("Deaths in test records:", test_rows["fatality_count"].sum())

print("\nExact duplicate rows:", raw.duplicated().sum())
print("Repeated event_id:", raw["event_id"].duplicated().sum())
print("Rows sharing lat/lon/timestamp with another:",
      raw.duplicated(subset=["latitude", "longitude", "event_date"], keep=False).sum())

links = raw["source_link"].dropna()
print("Repeated source_link values:", links.duplicated().sum(), "of", len(links))

# Invalid values
print("\nLat out of range:", (~raw["latitude"].between(-90, 90)).sum())
print("Lon out of range:", (~raw["longitude"].between(-180, 180)).sum())
print("(0,0) points:", ((raw["latitude"] == 0) & (raw["longitude"] == 0)).sum())
print("Negative fatalities:", (raw["fatality_count"] < 0).sum())
print("Negative injuries:", (raw["injury_count"] < 0).sum())

# Missing geography by year
no_country = raw[raw["country_name"].isna()]
print("\nRows without country by year:\n", no_country["event_date"].dt.year.value_counts().sort_index())


# ---------------------------------------------------------------------
# 4. CLEANING
# ---------------------------------------------------------------------
df = raw.drop(columns=["notes", "storm_name", "photo_link"])           # 30 -> 27 columns
df = df[df["event_import_source"].astype(str).str.lower() != "test"].copy()  # 11,010 -> 10,920
# A population of 0 is a placeholder, not a real value -> treat as missing
df["admin_division_population"] = df["admin_division_population"].replace(0, np.nan)
df["year"] = df["event_date"].dt.year
df["month"] = df["event_date"].dt.month
print("\nCleaned shape:", df.shape)
print("Deaths raw/clean:", raw["fatality_count"].sum(), df["fatality_count"].sum())
print("Injuries raw/clean:", raw["injury_count"].sum(), df["injury_count"].sum())

# Table 2: category before / after
t2 = pd.DataFrame({
    "Before": raw["landslide_category"].value_counts(),
    "After": df["landslide_category"].value_counts(),
}).fillna(0).astype(int)
t2["Removed"] = t2["Before"] - t2["After"]
t2.loc["Total"] = t2.sum()
print("\nTable 2:\n", t2)
t2.to_csv("tables/table2_category_before_after.csv")

# Class shares (cleaned)
print("\nCategory share (%):\n", (df["landslide_category"].value_counts(normalize=True) * 100).round(1))
print("\nTrigger share (%):\n", (df["landslide_trigger"].value_counts(normalize=True) * 100).round(1))
print("\nSize share (%):\n", (df["landslide_size"].value_counts(normalize=True) * 100).round(1))
print("\nSetting share (%):\n", (df["landslide_setting"].value_counts(normalize=True) * 100).round(1))
cc = df["landslide_category"].value_counts()
print("Largest : smallest category ratio =", cc.max(), ":", cc.min())


# ---------------------------------------------------------------------
# 5. TEMPORAL AND GEOGRAPHIC STRUCTURE
# ---------------------------------------------------------------------
print("\nEvents before 2007:", (df["year"] < 2007).sum(), "| last event:", df["event_date"].max())
d = df[df["year"] >= 2007]

events_per_year = d["year"].value_counts().sort_index()
known_fat = d[d["fatality_count"].notna()].copy()
known_fat["fatal"] = known_fat["fatality_count"] >= 1
fatal_share_year = known_fat.groupby("year")["fatal"].mean() * 100
inj_missing_year = d.groupby("year")["injury_count"].apply(lambda s: s.isna().mean() * 100)

print("\nFatal-event share by year (%):\n", fatal_share_year.round(1))
early = known_fat[known_fat["year"].between(2007, 2009)]["fatal"]
late = known_fat[known_fat["year"] >= 2010]["fatal"]
print("2007-2009 fatal share: %.1f%% (n=%d) | 2010+: %.1f%% (n=%d)" %
      (early.mean() * 100, len(early), late.mean() * 100, len(late)))
print("Injury missing 2007-2013: %.1f%% | 2014+: %.1f%%" % (
    d[d["year"] <= 2013]["injury_count"].isna().mean() * 100,
    d[d["year"] >= 2014]["injury_count"].isna().mean() * 100))

# Figure 2
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].bar(events_per_year.index, events_per_year.values, color="#2b7099")
ax[0].set_title("(a) Events per year")
ax[1].plot(fatal_share_year.index, fatal_share_year.values, "o-", color="#c0393b")
ax[1].set_ylim(0, 100)
ax[1].set_title("(b) Share of events with ≥ 1 death (%)")
ax[2].bar(inj_missing_year.index, inj_missing_year.values, color="#63a4c8")
ax[2].set_ylim(0, 100)
ax[2].set_title("(c) Missing injury_count (%)")
plt.tight_layout()
plt.savefig("figures/fig2_reporting_artefacts.png", dpi=150)
plt.close()

# Seasonality + top countries -> Figure 3
month_counts = df["month"].value_counts().sort_index()
country_counts = df["country_name"].value_counts()
print("\nBusiest month:", month_counts.idxmax(), month_counts.max(),
      "| quietest:", month_counts.idxmin(), month_counts.min())
print("July+August share: %.1f%%" % ((month_counts[7] + month_counts[8]) / month_counts.sum() * 100))
n_country = df["country_name"].notna().sum()
print("Events with a country:", n_country)
print("Top 5 countries share: %.1f%%" % (country_counts.head(5).sum() / n_country * 100))
print("Countries with <10 events (raw):", (raw["country_name"].value_counts() < 10).sum(),
      "| exactly 1:", (raw["country_name"].value_counts() == 1).sum())
print("Largest sources (raw):\n", raw["source_name"].value_counts().head(5))
print("Location accuracy (%):\n", (df["location_accuracy"].value_counts(normalize=True) * 100).round(1))

fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].bar(month_counts.index, month_counts.values, color="#2b7099")
ax[0].set_xticks(range(1, 13))
ax[0].set_title("(a) Events by calendar month")
ax[0].set_xlabel("Month")
top10 = country_counts.head(10)[::-1]
ax[1].barh(top10.index, top10.values, color="#63a4c8")
ax[1].set_title("(b) Top 10 countries by number of events")
plt.tight_layout()
plt.savefig("figures/fig3_month_country.png", dpi=150)
plt.close()

# Figure 4: map of events
plt.figure(figsize=(13, 5))
plt.scatter(df["longitude"], df["latitude"], s=3, alpha=0.4, color="#c0393b")
plt.xlim(-180, 180)
plt.ylim(-60, 80)
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title(f"Event locations (all {len(df):,} cleaned events)")
plt.tight_layout()
plt.savefig("figures/fig4_event_map.png", dpi=150)
plt.close()


# ---------------------------------------------------------------------
# 6. UNIVARIATE ANALYSIS
# ---------------------------------------------------------------------
num_cols = ["fatality_count", "injury_count", "admin_division_population",
            "gazeteer_distance", "latitude", "longitude"]

rows = []
for c in num_cols:
    s = df[c].dropna()
    rows.append({
        "Feature": c, "n": len(s), "Median": s.median(),
        "99th pct.": s.quantile(0.99), "Maximum": s.max(),
        "Skewness": stats.skew(s), "Kurtosis": stats.kurtosis(s),
    })
t4 = pd.DataFrame(rows).round(2)
print("\nTable 4:\n", t4.to_string(index=False))
t4.to_csv("tables/table4_summary_stats.csv", index=False)
print("Mean fatalities:", round(df["fatality_count"].mean(), 2))
print("Max fatality event:\n", df.loc[df["fatality_count"].idxmax(),
      ["event_title", "country_name", "event_date", "fatality_count"]])

# Figure 5: raw vs log1p
feats = ["fatality_count", "injury_count", "admin_division_population", "gazeteer_distance"]
titles = ["Fatality count", "Injury count", "Admin division population", "Gazetteer distance"]
fig, axes = plt.subplots(2, 4, figsize=(18, 7))
for i, (c, t) in enumerate(zip(feats, titles)):
    s = df[c].dropna()
    axes[0, i].hist(s, bins=60, color="#2b7099")
    axes[0, i].set_title(t)
    axes[0, i].set_ylabel("Count")
    axes[1, i].hist(np.log1p(s), bins=60, color="#63a4c8")
    axes[1, i].set_title(f"log1p({t})")
    axes[1, i].set_ylabel("Count")
plt.tight_layout()
plt.savefig("figures/fig5_raw_vs_log.png", dpi=150)
plt.close()


# ---------------------------------------------------------------------
# 7. OUTLIER ANALYSIS
# ---------------------------------------------------------------------
def tukey_rate(s):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return hi, ((s < lo) | (s > hi)).mean() * 100

rows = []
for c in ["fatality_count", "admin_division_population", "gazeteer_distance"]:
    s = df[c].dropna()
    hi_raw, r_raw = tukey_rate(s)
    _, r_log = tukey_rate(np.log1p(s))
    rows.append({
        "Feature": c, "Upper fence (raw)": round(hi_raw, 1),
        "Outliers raw (%)": round(r_raw, 1), "Outliers log (%)": round(r_log, 1),
        "Max / 99th pct.": round(s.max() / s.quantile(0.99), 1),
    })
t5 = pd.DataFrame(rows)
print("\nTable 5:\n", t5.to_string(index=False))
t5.to_csv("tables/table5_outliers.csv", index=False)

inj = df["injury_count"].dropna()
print("injury_count IQR:", inj.quantile(0.75) - inj.quantile(0.25),
      "| non-zero share: %.1f%%" % ((inj > 0).mean() * 100))

# 7.2 Concentration of deaths
fd = df[df["fatality_count"].notna()].sort_values("fatality_count", ascending=False)
total_deaths = fd["fatality_count"].sum()
print("\nTop 10 deaths share: %.1f%%" % (fd["fatality_count"].head(10).sum() / total_deaths * 100))
print("Top 100 deaths share: %.1f%%" % (fd["fatality_count"].head(100).sum() / total_deaths * 100))
top100 = fd.head(100)
print("Top-100 triggers:\n", top100["landslide_trigger"].value_counts().head(5))
print("Top-100 sizes:\n", top100["landslide_size"].value_counts())
print("Top-100 countries:\n", top100["country_name"].value_counts().head(5))
print("Deadliest events:\n", fd[["event_title", "country_name", "event_date", "fatality_count"]].head(3))

# 7.3 Size table (Table 6)
def fatal_table(data, by, order=None):
    g = data.groupby(by)["fatality_count"]
    out = pd.DataFrame({
        "Events": g.size(),
        "With >=1 death (%)": g.apply(lambda s: (s >= 1).mean() * 100).round(1),
        "Mean deaths": g.mean().round(2),
        "Median": g.median(),
        "Total deaths": g.sum().astype(int),
    })
    if order is not None:
        out = out.reindex(order)
    return out

t6 = fatal_table(fd, "landslide_size",
                 ["small", "medium", "large", "very_large", "catastrophic", "unknown"])
t6["Outlier rate (>=3 deaths, %)"] = fd.groupby("landslide_size")["fatality_count"] \
    .apply(lambda s: (s >= 3).mean() * 100).round(1)
print("\nTable 6:\n", t6)
t6.to_csv("tables/table6_size.csv")

# 7.4 Trigger table (Table 7) and setting
top_triggers = fd["landslide_trigger"].value_counts().head(10).index
t7 = fatal_table(fd[fd["landslide_trigger"].isin(top_triggers)], "landslide_trigger") \
    .loc[top_triggers].drop(columns=["Median"])
print("\nTable 7:\n", t7)
t7.to_csv("tables/table7_trigger.csv")

setting_tbl = fatal_table(fd, "landslide_setting").sort_values("Events", ascending=False)
print("\nSetting table:\n", setting_tbl)

# Figure 6: fatal rate by trigger x size (cells with n >= 20)
fd["fatal"] = (fd["fatality_count"] >= 1).astype(int)
sub = fd[fd["landslide_trigger"].isin(top_triggers[:8]) &
         fd["landslide_size"].isin(["small", "medium", "large", "very_large"])]
rate = sub.pivot_table(index="landslide_trigger", columns="landslide_size",
                       values="fatal", aggfunc="mean") * 100
cnt = sub.pivot_table(index="landslide_trigger", columns="landslide_size",
                      values="fatal", aggfunc="size")
rate = rate.where(cnt >= 20).reindex(
    index=[t for t in top_triggers if t in rate.index],
    columns=["small", "medium", "large", "very_large"])
plt.figure(figsize=(8, 5))
sns.heatmap(rate, annot=True, fmt=".0f", cmap="viridis", vmin=0, vmax=100,
            cbar_kws={"label": "% of events with ≥ 1 death"})
plt.title("Fatal-event rate by trigger and size (cells with n ≥ 20)")
plt.xlabel("Landslide size")
plt.ylabel("Trigger")
plt.tight_layout()
plt.savefig("figures/fig6_trigger_size_heatmap.png", dpi=150)
plt.close()


# ---------------------------------------------------------------------
# 8. FEATURE RELEVANCE: FATAL vs NON-FATAL
# ---------------------------------------------------------------------
model_df = df[df["fatality_count"].notna()].copy()
model_df["fatal"] = (model_df["fatality_count"] >= 1).astype(int)
print("\nKnown-count events: %d | fatal: %d (%.1f%%)" %
      (len(model_df), model_df["fatal"].sum(), model_df["fatal"].mean() * 100))


def cramers_v(x, y):
    ct = pd.crosstab(x, y)
    chi2 = chi2_contingency(ct, correction=False)[0]
    n = ct.values.sum()
    k = min(ct.shape) - 1
    return np.sqrt(chi2 / (n * k)) if k > 0 else np.nan


cat_feats = ["country_name", "landslide_setting", "landslide_size",
             "location_accuracy", "landslide_trigger", "landslide_category", "source_name"]
rows = []
for c in cat_feats:
    sub = model_df[[c, "fatal"]].dropna()
    rows.append({
        "Feature": c,
        "Levels": sub[c].nunique(),
        "Cramer's V": round(cramers_v(sub[c], sub["fatal"]), 3),
        "MI (nats)": round(mutual_info_score(sub[c], sub["fatal"]), 3),
    })
t8 = pd.DataFrame(rows).sort_values("Cramer's V", ascending=False)
print("\nTable 8:\n", t8.to_string(index=False))
t8.to_csv("tables/table8_categorical_relevance.csv", index=False)


def mw_auc(values, target):
    """AUC = P(random fatal > random non-fatal); effect size = |2*AUC - 1|."""
    a = values[target == 1]
    b = values[target == 0]
    u, _ = mannwhitneyu(a, b, alternative="two-sided")
    auc = u / (len(a) * len(b))
    return auc, abs(2 * auc - 1)


num_feats = ["longitude", "latitude", "admin_division_population",
             "month", "gazeteer_distance", "year"]
rows = []
for c in num_feats:
    sub = model_df[[c, "fatal"]].dropna()
    auc, eff = mw_auc(sub[c].values, sub["fatal"].values)
    rows.append({"Feature": c, "n": len(sub), "AUC": round(auc, 3), "Effect size": round(eff, 3)})
t9 = pd.DataFrame(rows).sort_values("Effect size", ascending=False)
print("\nTable 9:\n", t9.to_string(index=False))
t9.to_csv("tables/table9_numeric_relevance.csv", index=False)

print("\nDone. Figures in ./figures, tables in ./tables")
