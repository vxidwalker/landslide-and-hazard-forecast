"""
Build, execute and export the LEWS exploratory data analysis.

Covers every dataset LEWS uses EXCEPT the raw and cleaned NASA Global
Landslide Catalog (Global_Landslide_Catalog_Export.csv, glc_clean.csv and its
imputed copies), which the Team Yellow EDA already covers.

Outputs (this folder):
  LEWS_EDA.ipynb          executed notebook, code + outputs
  LEWS_EDA_report.html    the same, code hidden (for reading / sharing)
  LEWS_EDA_report.pdf     printed from the HTML with Microsoft Edge (if found)

  py -3.13 build_eda.py
"""
import os
import subprocess
import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient
from nbconvert import HTMLExporter

HERE = Path(__file__).resolve().parent
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


# =============================================================================
md(r"""
# LEWS — Exploratory Data Analysis of the project datasets

**Landslide Early Warning System (north-eastern India)** · datasets behind the live ensemble, the catalog
fatality model and the regional seasonal forecast.

**Scope.** Every dataset the project uses **except** the raw and cleaned NASA Global Landslide Catalog
(`Global_Landslide_Catalog_Export.csv`, `glc_clean.csv` and its imputed copy), which the Team Yellow EDA covers.
Datasets *derived* from that catalogue for other purposes — the NE-India event table used by the ensemble and the
regional monthly panel — are included.

**Datasets analysed**

1. Kaggle landslide dataset (`kaggle_dataset.csv`)
2. GSI field-validated landslide inventory — raw (`landslide_events.csv`) and cleaned (`inventory_cleaned.csv`)
3. Unified / enriched training tables (`landslide_unified.csv`, `landslide_full_enriched.csv`,
   `landslide_unique_enriched.csv`, `unified_landslide_dataset.csv`)
4. NE-India dated landslide events (`ner_landslides.csv`)
5. Ensemble time-series training sets (`temporal_dataset.csv`, `forecast_dataset.csv` + their pre-enrichment versions)
6. Regional monthly panel + NASA POWER climate (`regional_panel.csv`, `regional_climate.csv`)
7. Spatial layers and the live district lattice (risk grid, susceptibility grid, boundaries, corridors,
   `district_grid.npz`, `district_scores.npz`)

Re-run: `py -3.13 build_eda.py` in this folder (re-executes everything against the current data).
""")

code(r"""
import json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.path import Path as MPath
from IPython.display import display, Markdown

warnings.filterwarnings('ignore')
pd.set_option('display.width', 160); pd.set_option('display.max_columns', 30); pd.set_option('display.precision', 3)
plt.rcParams.update({'figure.dpi': 110, 'axes.grid': True, 'grid.alpha': 0.25, 'axes.spines.top': False,
                     'axes.spines.right': False, 'font.size': 9, 'axes.titlesize': 10, 'axes.titleweight': 'bold'})
C = {'pos': '#d62728', 'neg': '#1f77b4', 'main': '#2b6cb0', 'accent': '#dd6b20', 'grey': '#718096'}

DATA = Path('..') / 'lews-updated-live-map' / 'backend' / 'data'
RAW, PROC = DATA / 'raw', DATA / 'processed'
KW = dict(keep_default_na=False, na_values=[''], low_memory=False)

STATES = json.loads((RAW / 'ner_states.geojson').read_text(encoding='utf-8'))
def state_rings():
    for f in STATES['features']:
        g = f['geometry']
        for poly in (g['coordinates'] if g['type'] == 'MultiPolygon' else [g['coordinates']]):
            yield f['properties'].get('name'), np.asarray(poly[0])
RINGS = list(state_rings())

def draw_states(ax, lw=0.6):
    for _, r in RINGS:
        ax.plot(r[:, 0], r[:, 1], color='#4a5568', lw=lw)
    ax.set_xlim(87.8, 97.6); ax.set_ylim(21.7, 29.6); ax.set_aspect('equal')
    ax.set_xlabel('longitude'); ax.set_ylabel('latitude')

def inside_ne(lon, lat):
    pts = np.column_stack([lon, lat]); m = np.zeros(len(pts), bool)
    for _, r in RINGS:
        m |= MPath(r).contains_points(pts)
    return m

def overview(df, name):
    miss = df.isna().mean().mul(100).round(1)
    display(Markdown(f'**{name}** — {df.shape[0]:,} rows × {df.shape[1]} columns · exact duplicate rows: '
                     f'{int(df.duplicated().sum()):,} · columns with missing values: '
                     + (', '.join(f'`{c}` {v}%' for c, v in miss[miss > 0].items()) or 'none')))

def barh(ax, s, title, color=None, fmt='{:,.0f}'):
    s = s.sort_values()
    ax.barh(s.index.astype(str), s.values, color=color or C['main'])
    for i, v in enumerate(s.values):
        ax.text(v, i, ' ' + fmt.format(v), va='center', fontsize=7)
    ax.set_title(title)
""")

# ----------------------------------------------------------------------------- inventory
md("## 0. Dataset inventory")
code(r"""
def shape_of(p):
    if p.suffix == '.csv':
        df = pd.read_csv(p, **KW); return df.shape
    if p.suffix == '.npz':
        z = np.load(p, allow_pickle=True); return (len(z['lat']) if 'lat' in z.files else len(z['score']), len(z.files) - 1)
    j = json.loads(p.read_text(encoding='utf-8'))
    if 'features' in j: return (len(j['features']), len(j['features'][0]['properties']))
    if 'cells' in j: return (len(j['cells']), len(j['cells'][0]))
    if 'states' in j: return (sum(len(s['districts']) for s in j['states']), None)
    return (None, None)

inv = [
    ('Kaggle landslide dataset', RAW / 'kaggle_dataset.csv', 'raw (synthetic tabular)', 'ensemble tabular members (RF / PINN / CNN-1D)'),
    ('GSI inventory — raw text dump', RAW / 'landslide_events.csv', 'raw', 'parsed into the unified tables'),
    ('GSI inventory — cleaned', PROC / 'inventory_cleaned.csv', 'derived', 'map red dots, unified tables'),
    ('Unified inventory + Kaggle', RAW / 'landslide_unified.csv', 'derived', 'legacy tabular training'),
    ('Unified (full, enriched)', PROC / 'landslide_full_enriched.csv', 'derived', 'legacy tabular training'),
    ('Unified (unique slides, enriched)', PROC / 'landslide_unique_enriched.csv', 'derived', 'legacy tabular training'),
    ('Unified (cleaned inventory + Kaggle)', PROC / 'unified_landslide_dataset.csv', 'derived', 'legacy tabular training'),
    ('NE-India dated events', RAW / 'ner_landslides.csv', 'raw (NASA catalogue NE subset)', 'positives of the time-series sets, map history'),
    ('Temporal training set', PROC / 'temporal_dataset.csv', 'derived', 'attention / LSTM member'),
    ('Forecast training set', PROC / 'forecast_dataset.csv', 'derived', 'lead-time forecast head'),
    ('Regional monthly panel', PROC / 'regional_panel.csv', 'derived', 'regional seasonal forecast'),
    ('NASA POWER regional climate', PROC / 'regional_climate.csv', 'derived (NASA POWER)', 'regional seasonal forecast'),
    ('Risk grid (~18 km cells)', RAW / 'risk_grid.json', 'derived (model output)', 'spatial prior / Live Inspector'),
    ('Susceptibility grid', RAW / 'susceptibility_grid.geojson', 'derived (static snapshot)', 'map layer'),
    ('NE state boundaries', RAW / 'ner_states.geojson', 'reference', 'state lookup, SDMA routing'),
    ('NE districts', RAW / 'ner_districts.json', 'reference', 'district lookup'),
    ('Road corridors', RAW / 'corridors.geojson', 'reference', 'connectivity layer'),
    ('District lattice (~1.1 km)', PROC / 'district_grid.npz', 'derived (DEM)', 'live district scan'),
    ('Latest live scores', PROC / 'district_scores.npz', 'live model output', 'live dots, alerts'),
]
rows = []
for name, p, kind, role in inv:
    r, c = shape_of(p)
    rows.append({'dataset': name, 'file': p.name, 'rows': r, 'columns': c, 'kind': kind, 'used for': role,
                 'size_kb': round(p.stat().st_size / 1024)})
inventory = pd.DataFrame(rows)
display(inventory)
""")

# ----------------------------------------------------------------------------- 1 kaggle
md(r"""
## 1. Kaggle landslide dataset

A public tabular dataset: rainfall, slope, soil saturation, vegetation cover, earthquake activity, distance to water,
one-hot soil type and a binary `Landslide` label. It feeds the ensemble's tabular members.
""")
code(r"""
k = pd.read_csv(RAW / 'kaggle_dataset.csv', **KW)
overview(k, 'kaggle_dataset.csv')
display(k.describe().T[['mean', 'std', 'min', '50%', 'max']])
print('label balance:', k.Landslide.value_counts().to_dict())
print('distinct values per column:', {c: k[c].nunique() for c in k.columns})
soil = k[['Soil_Type_Gravel', 'Soil_Type_Sand', 'Soil_Type_Silt']].sum(1)
print('rows with no soil flag set (implicit 4th soil class):', int((soil == 0).sum()))
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
bins = [0, 10, 20, 25, 30, 35, 45, 60]
rate = k.groupby(pd.cut(k.Slope_Angle, bins), observed=True).Landslide.mean()
axes[0].bar([str(i) for i in rate.index], rate.values * 100, color=C['accent'])
axes[0].set_title('Landslide share by slope band (%)'); axes[0].set_xlabel('slope (deg)'); axes[0].set_ylabel('% labelled landslide')
for lab, col in ((0, C['neg']), (1, C['pos'])):
    axes[1].hist(k.loc[k.Landslide == lab, 'Slope_Angle'], bins=40, alpha=0.6, color=col, label=f'Landslide={lab}')
axes[1].axvline(25, ls='--', c='k', lw=0.8); axes[1].axvline(30, ls='--', c='k', lw=0.8)
axes[1].set_title('Slope by label: the classes split at 25-30 deg'); axes[1].legend()
plt.tight_layout(); plt.show()
""")
code(r"""
feats = ['Rainfall_mm', 'Slope_Angle', 'Soil_Saturation', 'Vegetation_Cover', 'Earthquake_Activity', 'Proximity_to_Water']
fig, axes = plt.subplots(2, 3, figsize=(11, 5))
for ax, f in zip(axes.flat, feats):
    for lab, col in ((0, C['neg']), (1, C['pos'])):
        ax.hist(k.loc[k.Landslide == lab, f], bins=30, alpha=0.6, color=col, label=f'label {lab}')
    ax.set_title(f)
axes[0, 0].legend(); plt.tight_layout(); plt.show()

corr = k.corr()
fig, ax = plt.subplots(figsize=(6.2, 5))
im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=60, ha='right'); ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f'{corr.iloc[i, j]:.2f}', ha='center', va='center', fontsize=6)
ax.set_title('Correlation matrix'); fig.colorbar(im, shrink=0.8); ax.grid(False); plt.show()
print('correlation of each feature with the label:', corr['Landslide'].drop('Landslide').round(3).to_dict())
""")
md(r"""
**Findings — Kaggle dataset**

* 2,000 rows, no missing values, **exactly 1,000 / 1,000** classes, and every continuous column has 2,000 distinct
  values — the signature of a generated (synthetic) dataset rather than field observations.
* The label is essentially a **slope threshold**: 0 % landslides below 25°, 100 % above 30°, a mix only in 25–30°.
* Every feature is strongly correlated with the label (|r| ≥ 0.75; soil saturation 0.87, vegetation −0.87,
  earthquake activity 0.86), so the two classes barely overlap and any model separates them almost perfectly.
* 478 rows have no soil flag set — an implicit fourth soil class that is not named.

**Implications.** Accuracy on this dataset says little about real slopes. Models trained on it learn "steep = landslide,
flat = safe" by construction; mixed with real NE-India rows this produced the slope confound noted in the project
(hotspots on flat valley floors). It is not NE-India data and has no location or date.
""")

# ----------------------------------------------------------------------------- 2 GSI
md(r"""
## 2. GSI field-validated landslide inventory

The Geological Survey of India inventory of mapped landslides in the NE states. The raw file is a printed table
exported to CSV; `inventory_cleaned.csv` is the parsed, de-duplicated version (one row per slide).
""")
code(r"""
raw = pd.read_csv(RAW / 'landslide_events.csv', header=None, **KW)
col0 = raw[0].astype(str)
print('raw shape:', raw.shape, '| columns that hold any value:', int((raw.notna().sum() > 0).sum()))
print('repeated page-header rows ("Sl.No."):', int(col0.str.contains('Sl.No', regex=False).sum()),
      '| "Type" continuation rows:', int((col0.str.strip() == 'Type').sum()),
      '| empty rows:', int(raw[0].isna().sum()))
print('\nfirst lines of column 0:')
for line in col0.head(5):
    print('   ', line[:150])
""")
code(r"""
g = pd.read_csv(PROC / 'inventory_cleaned.csv', **KW)
overview(g, 'inventory_cleaned.csv')
print('landslide_occurred values:', g.landslide_occurred.value_counts().to_dict(), '| history (date) filled:', int(g.history.notna().sum()))
print('duplicate coordinates:', int(g.duplicated(['latitude', 'longitude']).sum()))
dec = g.latitude.astype(str).str.split('.').str[1].str.len()
print('latitude decimals:', dec.value_counts().sort_index().to_dict(), '(2 decimals = ~1.1 km precision)')
print('material (raw spellings):', g.material.value_counts(dropna=False).to_dict())
print('movement (raw spellings):', g.movement.value_counts(dropna=False).to_dict())
""")
code(r"""
g['material_n'] = g.material.str.strip().str.capitalize()
g['movement_n'] = g.movement.str.strip().str.capitalize()
fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
barh(axes[0], g.state.value_counts(), 'Slides per state')
barh(axes[1], g.material_n.value_counts(), 'Material (case-normalised)', C['accent'])
barh(axes[2], g.movement_n.value_counts(), 'Movement type (case-normalised)', C['grey'])
plt.tight_layout(); plt.show()

fig, ax = plt.subplots(figsize=(7, 5.6))
cols = {'Debris': '#d69e2e', 'Rock': '#4a5568', 'Earth': '#9c4221', 'Soil': '#38a169'}
for m, col in cols.items():
    s = g[g.material_n == m]
    ax.scatter(s.longitude, s.latitude, s=2, c=col, label=f'{m} ({len(s):,})', alpha=0.7)
draw_states(ax); ax.legend(markerscale=4, fontsize=7); ax.set_title('GSI slides by material')
plt.show()
""")
md(r"""
**Findings — GSI inventory**

* The raw file is **not a table**: the whole printout sits in column 0 (fixed-width text), with **904 repeated page
  headers** and "Type" continuation lines from wrapped cells. It must be parsed before any use.
* The cleaned inventory has **11,311 slides** across the 9 NE units (Mizoram 2,587, Nagaland 1,788, WB hills 1,711,
  Manipur 1,590, Arunachal 1,199, Meghalaya 915, Assam 751, Sikkim 680, Tripura 90).
* It is **presence-only** (every row is a landslide) and has **no dates** (`history` empty) — it can show *where*
  slopes failed but not *when*, so it cannot support time-series or event-level weather modelling.
* Environmental columns are 100 % empty (correctly — nothing was measured), `location` is empty and `district`
  is missing for 71 % of rows. Coordinate precision is mixed: ~70 % carry 6 decimals, but ~10 % have only 1–2
  decimals (≈ 1–11 km), so those points are approximate. 518 rows share coordinates with another slide, and
  material / movement have inconsistent capitalisation (`Slide` 8,863 vs `slide` 1,611 vs `SLIDE` 10) that needs
  normalising.
* Debris slides dominate (≈65 %), followed by rock (≈26 %).
""")

# ----------------------------------------------------------------------------- 3 unified
md(r"""
## 3. Unified / enriched training tables

Four derived tables combine the parsed GSI inventory with the 2,000 Kaggle rows and attach "environmental"
features to the inventory rows.
""")
code(r"""
files = {'landslide_unified.csv (raw)': RAW / 'landslide_unified.csv',
         'landslide_full_enriched.csv': PROC / 'landslide_full_enriched.csv',
         'landslide_unique_enriched.csv': PROC / 'landslide_unique_enriched.csv',
         'unified_landslide_dataset.csv': PROC / 'unified_landslide_dataset.csv'}
U = {n: pd.read_csv(p, **KW) for n, p in files.items()}
summ = []
for n, df in U.items():
    summ.append({'table': n, 'rows': len(df), 'columns': df.shape[1],
                 'inventory rows': int((df.source != 'kaggle_synthetic').sum()),
                 'kaggle rows': int((df.source == 'kaggle_synthetic').sum()),
                 'continuation rows': int(df.get('is_continuation', pd.Series(0, index=df.index)).sum()),
                 'positives': int(df.landslide_occurred.sum()), 'negatives': int((df.landslide_occurred == 0).sum()),
                 'feature origin': ', '.join(df['feature_origin'].unique()) if 'feature_origin' in df else 'n/a'})
display(pd.DataFrame(summ))
print('landslide_unified.csv identical to landslide_full_enriched.csv:',
      U['landslide_unified.csv (raw)'].equals(U['landslide_full_enriched.csv']))
""")
code(r"""
u = U['landslide_unified.csv (raw)']
invr = u[u.source == 'inventory_enriched']
pairs = {'rainfall_mm': 'Rainfall_mm', 'slope_angle_deg': 'Slope_Angle', 'soil_saturation': 'Soil_Saturation',
         'vegetation_cover': 'Vegetation_Cover', 'earthquake_activity': 'Earthquake_Activity', 'proximity_to_water': 'Proximity_to_Water'}
prov = pd.DataFrame({f: {'inventory rows: mean': invr[f].mean(), 'inventory rows: sd': invr[f].std(),
                         'Kaggle positives: mean': k.loc[k.Landslide == 1, kf].mean(), 'Kaggle positives: sd': k.loc[k.Landslide == 1, kf].std(),
                         'Kaggle negatives: mean': k.loc[k.Landslide == 0, kf].mean()} for f, kf in pairs.items()}).T
display(prov.round(3))
fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
for ax, (f, kf) in zip(axes, list(pairs.items())[:3]):
    ax.hist(invr[f], bins=40, density=True, alpha=0.55, color=C['main'], label='GSI inventory rows (enriched)')
    ax.hist(k.loc[k.Landslide == 1, kf], bins=40, density=True, alpha=0.55, color=C['pos'], label='Kaggle positives')
    ax.set_title(f)
axes[0].legend(fontsize=7); plt.tight_layout(); plt.show()
""")
md(r"""
**Findings — unified tables**

* `landslide_unified.csv` and `landslide_full_enriched.csv` are **byte-identical** (one is redundant).
* In the full tables **37,186 of 48,513 inventory rows (77 %) are continuation fragments** of wrapped records;
  the unique tables reduce them to ~11.3 k slides + 2,000 Kaggle rows.
* The environmental features of the inventory rows are tagged `kaggle_positive_sampled+jitter`, and the numbers
  confirm it: their means and standard deviations match the **Kaggle positive class to three decimals** (e.g. slope
  42.27 vs 42.25°, soil saturation 0.797 vs 0.798). They were **sampled, not measured** — they carry no information
  about the real slide sites.
* The class balance is extreme (≈ 49.5 k positives vs 1,000 Kaggle negatives in the full table) and the only
  negatives are synthetic.

**Implications.** Training on these tables teaches a model the Kaggle generator, not NE-India terrain or weather.
Real site inputs (DEM slope, NDVI, soil moisture, Sentinel-1) were later fetched for the time-series sets instead
(Section 5).
""")

# ----------------------------------------------------------------------------- 4 NER
md(r"""
## 4. NE-India dated landslide events (`ner_landslides.csv`)

The NE-region subset of the NASA Global Landslide Catalog (2007–2017) with a state label, a coarse slope class and a
static risk value. These are the project's **only dated NE landslides** and the positives of the time-series sets.
""")
code(r"""
n = pd.read_csv(RAW / 'ner_landslides.csv', **KW)
overview(n, 'ner_landslides.csv')
n['inside_ne'] = inside_ne(n.longitude.values, n.latitude.values)
print(f"events: {len(n)} | fatal events: {(n.fatalities > 0).sum()} ({(n.fatalities > 0).mean():.1%}) | deaths: {int(n.fatalities.sum())} | max per event: {int(n.fatalities.max())}")
print(f"inside the 9 NE state polygons: {n.inside_ne.sum()} | outside: {(~n.inside_ne).sum()} ({(~n.inside_ne).mean():.1%}), "
      f"carrying {int(n.loc[~n.inside_ne, 'fatalities'].sum())} of {int(n.fatalities.sum())} deaths")
display(n.nlargest(6, 'fatalities')[['date', 'title', 'state', 'fatalities', 'inside_ne']])
""")
code(r"""
fig, axes = plt.subplots(2, 2, figsize=(11, 6.4))
barh(axes[0, 0], n.state.value_counts(), 'Events by labelled state')
axes[0, 1].bar(n.year.value_counts().sort_index().index, n.year.value_counts().sort_index().values, color=C['main'])
axes[0, 1].set_title('Events per year (reporting effort changes)')
m = n.month.value_counts().reindex(range(1, 13), fill_value=0)
axes[1, 0].bar(['J', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D'], m.values, color=C['accent'])
axes[1, 0].set_title(f'Events by month: Jun-Aug hold {m.loc[6:8].sum() / m.sum():.0%}')
barh(axes[1, 1], n.trigger.value_counts().head(8), 'Trigger', C['grey'])
plt.tight_layout(); plt.show()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
ax = axes[0]
ax.scatter(n.loc[n.inside_ne, 'longitude'], n.loc[n.inside_ne, 'latitude'], s=10, c=C['main'], label='inside NE states')
ax.scatter(n.loc[~n.inside_ne, 'longitude'], n.loc[~n.inside_ne, 'latitude'], s=14, c=C['pos'], marker='x', label='outside (Bangladesh / Myanmar / Bhutan ...)')
draw_states(ax); ax.set_xlim(87.5, 97.8); ax.set_ylim(21.5, 29.8); ax.legend(fontsize=7); ax.set_title('Event locations vs NE state boundaries')
axes[1].hist(n.fatalities[n.fatalities > 0], bins=np.logspace(0, np.log10(150), 20), color=C['pos'])
axes[1].set_xscale('log'); axes[1].set_title('Deaths per fatal event (log scale)'); axes[1].set_xlabel('deaths')
plt.tight_layout(); plt.show()
print('slope_deg distinct values:', n.slope_deg.nunique(), '| static_risk quantiles:', n.static_risk.quantile([.1, .25, .5, .75]).round(3).to_dict())
""")
md(r"""
**Findings — NE events**

* 665 events, 2007–2017; **211 fatal (31.7 %)**, 1,529 deaths, heavily skewed (max 128 in one event).
* Strongly **monsoonal**: June–August hold ≈ 65 % of events; triggers are almost all rain (downpour, rain,
  continuous rain, monsoon); mining causes 23.
* Counts jump in 2010, 2015 and 2017 — reporting effort, not necessarily more landslides.
* **18.5 % of the events (123) lie outside the 9 NE state boundaries** — Bangladesh (Chittagong, Rangamati), Myanmar
  (Hpakant jade mines), Bhutan — yet carry **60 % of the deaths (912)**. 52 are labelled only "North-Eastern Region"
  and others carry a nearby Indian state's name, so the `state` column is a *nearest-region* tag, not the true state.
* `static_risk` is saturated (median 0.99) and `slope_deg` is a coarse class (65 values) — weak descriptors.

**Implications.** Filter to the NE polygons (or keep the cross-border events deliberately) before state-level
statistics; fatality analyses are dominated by a few non-Indian disasters.
""")

# ----------------------------------------------------------------------------- 5 temporal / forecast
md(r"""
## 5. Ensemble time-series training sets

* `temporal_dataset.csv` — one row per (site, date): a 7-day weather window ending on the date; **positives** are
  NE events, **negatives** are synthetic (the same site on another date).
* `forecast_dataset.csv` — the same idea with a lead time (0–7 days before the event) for the forecast head.
* The `.pre-enrich` versions are the tables before real vegetation / terrain / Sentinel-1 inputs were added.
""")
code(r"""
t = pd.read_csv(PROC / 'temporal_dataset.csv', **KW)
fc = pd.read_csv(PROC / 'forecast_dataset.csv', **KW)
tp = pd.read_csv(PROC / 'temporal_dataset.pre-enrich.csv', **KW)
overview(t, 'temporal_dataset.csv'); overview(fc, 'forecast_dataset.csv')
print('temporal classes:', t.landslide_occurred.value_counts().to_dict(), '| synthetic negatives:', t.is_synthetic_negative.astype(str).value_counts().to_dict())
print('forecast rows per lead day:', fc.lead_days.value_counts().sort_index().to_dict(), '| positive share per lead:', fc.groupby('lead_days').landslide_occurred.mean().to_dict())
print('enrichment added:', sorted(set(t.columns) - set(tp.columns)), '| removed placeholders:', sorted(set(tp.columns) - set(t.columns)))
pos, neg = t[t.landslide_occurred == 1], t[t.landslide_occurred == 0]
same = len(set(zip(pos.latitude.round(4), pos.longitude.round(4))) & set(zip(neg.latitude.round(4), neg.longitude.round(4))))
print(f'negatives placed at a positive site: {same} of {len(neg)}')
display(t.groupby('landslide_occurred')[['slope_angle_deg', 'elevation_m', 'relief_m', 'rainfall_mm', 'rainfall_7d_sum',
                                          'soil_saturation', 'soil_moisture_deep', 'ndvi', 'temp_spike_c']].mean().T.round(3))
""")
code(r"""
wf = ['rainfall_mm', 'rainfall_7d_sum', 'soil_saturation', 'soil_moisture_deep', 'temp_spike_c', 'ndvi']
fig, axes = plt.subplots(1, len(wf), figsize=(13, 3.2))
for ax, f in zip(axes, wf):
    ax.boxplot([neg[f].dropna(), pos[f].dropna()], tick_labels=['no slide', 'slide'], widths=0.6, showfliers=False)
    ax.set_title(f)
plt.suptitle('Temporal set: weather / vegetation inputs by class', y=1.02, fontweight='bold'); plt.tight_layout(); plt.show()

fig, axes = plt.subplots(1, 3, figsize=(13, 3.3))
dt = pd.to_datetime(t.date, errors='coerce')
for lab, col, nm in ((0, C['neg'], 'synthetic negatives'), (1, C['pos'], 'positives')):
    axes[0].hist(dt[t.landslide_occurred == lab].dt.year, bins=range(1999, 2027), alpha=0.6, color=col, label=nm)
axes[0].set_title('Dates by class'); axes[0].legend(fontsize=7)
seq = np.array([json.loads(s) for s in t.daily_sequence])          # (rows, 7 days, 5 channels)
for lab, col, nm in ((0, C['neg'], 'no slide'), (1, C['pos'], 'slide')):
    axes[1].plot(range(-6, 1), seq[t.landslide_occurred.values == lab, :, 0].mean(0), marker='o', color=col, label=nm)
axes[1].set_title('Mean daily rainfall in the 7-day window (mm)'); axes[1].set_xlabel('day relative to date'); axes[1].legend(fontsize=7)
s1 = t.assign(year=dt.dt.year).groupby('year').s1_available.mean()
axes[2].bar(s1.index, s1.values * 100, color=C['grey']); axes[2].set_title('Sentinel-1 patch available (% of rows)')
plt.tight_layout(); plt.show()

fig, ax = plt.subplots(figsize=(6, 3))
g7 = fc.groupby(['lead_days', 'landslide_occurred']).rainfall_7d_sum.mean().unstack()
ax.plot(g7.index, g7[1], marker='o', c=C['pos'], label='slide'); ax.plot(g7.index, g7[0], marker='o', c=C['neg'], label='no slide')
ax.set_title('Forecast set: 7-day rain before the window end, by lead'); ax.set_xlabel('lead days'); ax.legend(); plt.show()
""")
md(r"""
**Findings — time-series sets**

* Small and balanced: 300 rows (150 / 150) and 3,000 rows (1,500 / 1,500, 500 per lead day 0, 1, 2, 3, 5, 7).
* **All negatives sit at the coordinates of a positive** — slope, elevation and relief are identical across the
  classes — so the model can only learn from **weather / time**, which is intended (when, not where).
* The weather signal is real: slides follow wetter windows (mean 7-day rain 161 vs 94 mm in the temporal set;
  daily rain rises towards the event day), and the gap shrinks as the forecast lead grows.
* **Date ranges differ by class**: positives 2007–2017, negatives 1999–2025 — a model could pick up era effects
  (e.g. data source changes) instead of weather. Matching negative dates to the positive years would remove that.
* Sentinel-1 is missing for ≈ 62–65 % of rows (no data before late 2014); NDVI is missing for 1–3 %.
* Enrichment replaced placeholders (`proximity_to_water`, soil types) with real NDVI, DEM elevation/relief, deep
  soil moisture and Sentinel-1 backscatter.
""")

# ----------------------------------------------------------------------------- 6 regional
md(r"""
## 6. Regional monthly panel + NASA POWER climate

Monthly counts of reported landslides per region (933 global 2° squares + 9 NE-India states, 2010-01 … 2017-09)
and each region's monthly NASA POWER precipitation and root-zone soil wetness (2001–2020).
""")
code(r"""
p = pd.read_csv(PROC / 'regional_panel.csv')
cl = pd.read_csv(PROC / 'regional_climate.csv')
overview(p, 'regional_panel.csv'); overview(cl, 'regional_climate.csv')
tot = p.groupby('region_id').events.sum()
print(f"regions: {p.region_id.nunique()} | months: {p.ym.nunique()} | events: {int(p.events.sum()):,} | zero region-months: {(p.events == 0).mean():.1%} | max in one region-month: {p.events.max()}")
print('events per region (quantiles):', tot.quantile([.5, .75, .9, .99, 1]).to_dict())
cl['year'] = cl.ym.str[:4].astype(int); cl['month'] = cl.ym.str[5:].astype(int)
norm = cl[cl.year.between(2001, 2020)].groupby(['region_id', 'month'])[['precip', 'wet_root']].mean().rename(columns=lambda c: c + '_n')
pc = p.merge(cl, on=['region_id', 'ym'], how='left')
pc = pc.join(norm, on=['region_id', 'month'])
pc['p_anom'] = np.log((pc.precip + 0.2) / (pc.precip_n + 0.2))
""")
code(r"""
fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
mt = p.groupby('ym').events.sum()
axes[0].plot(pd.to_datetime(mt.index), mt.values, color=C['main']); axes[0].set_title('Reported landslides per month (all regions)')
axes[1].hist(tot, bins=np.logspace(0, np.log10(tot.max() + 1), 30), color=C['accent']); axes[1].set_xscale('log')
axes[1].set_title('Events per region 2010-17 (log)')
pc['anom_bin'] = pd.cut(pc.p_anom, [-4, -1, -0.5, -0.2, 0.2, 0.5, 1, 4])
ab = pc[pc.region_id.str.startswith('g_')].groupby('anom_bin', observed=True).apply(lambda d: d.events.sum() / d.events.size)
axes[2].bar([str(i) for i in ab.index], ab.values, color=C['pos']); axes[2].set_title('Mean events per region-month by rain anomaly')
axes[2].set_xlabel('log(rain / normal rain) for that month'); axes[2].tick_params(axis='x', rotation=45)
plt.tight_layout(); plt.show()

ner = pc[pc.region_id.str.startswith('ner_')]
hm = ner.pivot_table(index='region_id', columns='month', values='events', aggfunc='sum').fillna(0)
hm.index = [i.replace('ner_', '').replace('_', ' ').title() for i in hm.index]
fig, ax = plt.subplots(figsize=(8, 3.6))
im = ax.imshow(hm.values, cmap='Reds', aspect='auto')
ax.set_xticks(range(12)); ax.set_xticklabels(['J', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D']); ax.set_yticks(range(len(hm))); ax.set_yticklabels(hm.index)
for i in range(hm.shape[0]):
    for j in range(12):
        if hm.values[i, j]: ax.text(j, i, int(hm.values[i, j]), ha='center', va='center', fontsize=7)
ax.set_title('NE-India states: reported landslides by calendar month (2010-17)'); ax.grid(False); fig.colorbar(im, shrink=0.8); plt.show()
""")
md(r"""
**Findings — regional panel**

* 942 regions × 93 months; **94 % of region-months are zero** and totals are extremely skewed (median 3 events per
  region over 8 years, one region — coastal Oregon — has 551). Count models need a Poisson / negative-binomial form.
* The climate panel is complete (no missing values) and the weather signal is strong and monotonic: the mean number
  of reported slides per region-month rises from **0.02 in the driest months to 0.46 in the wettest** (≈ 23×), with
  normal-rain months at 0.10 — even though the pooled raw correlation is only 0.14 (zeros and level differences hide it).
* NE-India events concentrate in **June–September**, with Assam and Arunachal Pradesh the busiest states; the
  catalogue ends 28 Sep 2017, so Oct–Dec 2017 are missing, not zero.
""")

# ----------------------------------------------------------------------------- 7 spatial
md(r"""
## 7. Spatial layers and the live district lattice

Reference geometry (states, districts, corridors), the ~18 km risk grid, the static susceptibility snapshot, the
~1.1 km district lattice (239 k points with DEM slope / elevation) and its **latest live ensemble scores**.
""")
code(r"""
rg = json.loads((RAW / 'risk_grid.json').read_text(encoding='utf-8'))
cells = pd.DataFrame(rg['cells'])
sg = pd.DataFrame([f['properties'] for f in json.loads((RAW / 'susceptibility_grid.geojson').read_text(encoding='utf-8'))['features']])
cor = pd.DataFrame([f['properties'] for f in json.loads((RAW / 'corridors.geojson').read_text(encoding='utf-8'))['features']])
dj = json.loads((RAW / 'ner_districts.json').read_text(encoding='utf-8'))
grid = np.load(PROC / 'district_grid.npz', allow_pickle=True)
sc = np.load(PROC / 'district_scores.npz', allow_pickle=True)
lat, lon, slope, elev, dist = grid['lat'], grid['lon'], grid['slope'], grid['elev'], grid['dist']
score, at = sc['score'], sc['at']
print(f"states: {len(STATES['features'])} | districts: {sum(len(s['districts']) for s in dj['states'])} | corridors: {len(cor)} {cor.status.value_counts().to_dict()}")
print(f"risk grid: {len(cells)} cells, cell size {rg.get('cellSize')} | susceptibility grid: {len(sg)} cells")
print(f"district lattice: {lat.size:,} points | slope missing: {np.isnan(slope).mean():.1%} | elevation range {np.nanmin(elev):.0f}-{np.nanmax(elev):.0f} m"
      f" | impossible elevations (< -100 m): {int((elev < -100).sum())} | 0.1-99.9 % range: {np.nanquantile(elev, .001):.0f}-{np.nanquantile(elev, .999):.0f} m")
gmeta = grid['meta'].item()
gmeta = json.loads(gmeta) if isinstance(gmeta, str) else gmeta
grid_states = np.array([d['state'] for d in gmeta['districts']])     # the lattice's own district order
ts = pd.to_datetime(at[at > 0].max(), unit='s', utc=True)
print(f"live scores: {np.isfinite(score).sum():,} scored, latest scan {ts:%Y-%m-%d %H:%M} UTC | quantiles:",
      ', '.join(f"{k} {v:.3f}" for k, v in zip(['min', 'p25', 'median', 'p75', 'p95', 'max'],
                                                 np.nanquantile(score, [0, .25, .5, .75, .95, 1]))))
bands = [(0.40, 'LOW'), (0.60, 'MODERATE'), (0.89, 'HIGH'), (0.95, 'SEVERE'), (1.01, 'CRITICAL')]
lv = pd.cut(score, [0] + [b for b, _ in bands], labels=[n for _, n in bands], include_lowest=True).value_counts()
print('live band split:', lv.to_dict())
""")
code(r"""
rng = np.random.default_rng(0); sub = rng.choice(lat.size, size=min(60000, lat.size), replace=False)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
sca = axes[0].scatter(lon[sub], lat[sub], c=score[sub], s=0.6, cmap='RdYlGn_r', vmin=0.1, vmax=0.7)
draw_states(axes[0]); axes[0].set_title(f'Latest live ensemble score ({ts:%d %b %Y}) — 60 k of {lat.size:,} points'); fig.colorbar(sca, ax=axes[0], shrink=0.75)
sca2 = axes[1].scatter(cells.lon, cells.lat, c=cells.risk, s=9, marker='s', cmap='RdYlGn_r')
draw_states(axes[1]); axes[1].set_title('Risk grid (~18 km cells), latest rescoring'); fig.colorbar(sca2, ax=axes[1], shrink=0.75)
plt.tight_layout(); plt.show()

fig, axes = plt.subplots(1, 3, figsize=(13, 3.3))
axes[0].hist(slope[np.isfinite(slope)], bins=60, color=C['grey']); axes[0].set_title('Lattice DEM slope (deg)')
axes[1].hist(score[np.isfinite(score)], bins=60, color=C['main'])
for b, nme in bands[:-1]:
    axes[1].axvline(b, ls='--', c='k', lw=0.7)
axes[1].set_title('Live score distribution (dashed = band limits)')
dfp = pd.DataFrame({'state': grid_states[dist], 'score': score}).dropna()
order = dfp.groupby('state').score.median().sort_values().index
axes[2].boxplot([dfp.loc[dfp.state == s, 'score'] for s in order], tick_labels=list(order),
                orientation='horizontal', showfliers=False)
axes[2].set_title('Live score by state')
plt.tight_layout(); plt.show()
bins_s = pd.cut(slope, [0, 5, 10, 20, 30, 45, 90])
display(pd.DataFrame({'slope band': bins_s, 'score': score}).groupby('slope band', observed=True).score.agg(['median', 'mean', 'size']).round(3))
""")
md(r"""
**Findings — spatial & live layers**

* Reference layers are complete: 9 state polygons (West Bengal restricted to the hill districts in the app),
  130 districts, 10 road corridors with a status, a 2,597-cell risk grid (~18 km) and a matching susceptibility snapshot.
* The live lattice has **239,206 points** with DEM slope and elevation for every one; each 2-hourly scan scores all
  of them. A handful of DEM values are impossible (4 points below −100 m, minimum −9,821 m) — no-data artefacts to mask.
* In the latest scan the scores are **moderate everywhere** (median ≈ 0.34, max ≈ 0.72 — late-November dry season):
  most points are LOW, some MODERATE, very few HIGH and none SEVERE / CRITICAL. This is why the map shows the live
  field by *rank* (top 5 % red) as well as by absolute band.
* The score-by-slope table is worth tracking: flat bands should not score higher than steep ones (the slope confound
  inherited from the Kaggle data, Section 1).
""")

# ----------------------------------------------------------------------------- 8 summary
md(r"""
## 8. Summary — data-quality issues and implications

| Dataset | Main issues found | Implication |
|---|---|---|
| Kaggle | synthetic (perfect balance, unique values), label = slope threshold, \|r\| ≥ 0.75 for every feature | inflates accuracy; teaches "flat = safe"; source of the flat-valley slope confound |
| GSI raw | fixed-width text in one CSV column, 904 page headers, wrapped lines | must be parsed; never read directly |
| GSI cleaned | presence-only, **no dates**, district missing 71 %, ~10 % of coordinates only 1–2 decimals, 518 duplicate locations, inconsistent capitalisation | good for *where* (map layer, susceptibility), unusable for *when*; flag low-precision points |
| Unified / enriched | one file duplicated, 77 % continuation fragments, environmental features **copied from Kaggle positives**, only synthetic negatives | do not train on these features; use real site inputs |
| NE events | 18.5 % outside NE India carrying 60 % of deaths, `state` is a nearest-region tag, reporting-effort jumps, saturated `static_risk` | filter by polygon for state statistics; treat counts as reports |
| Temporal / forecast | small (300 / 3,000), negatives at the same sites (by design), **negative dates span 1999–2025 vs positives 2007–2017**, Sentinel-1 missing ~63 % | match negative dates to positive years; keep S1 optional |
| Regional panel | 94 % zeros, extreme skew, catalogue ends Sep 2017 | Poisson / NB models; forecasts are in reporting units |
| Live lattice | dry-season scores all moderate; scores fall with slope; 4 DEM no-data values (min −9,821 m) | rank view for operations; mask impossible elevations; check slope monotonicity after retraining |

**Overall.** The *real* information in the project comes from the dated NE events (with their weather windows), the
GSI locations, the DEM / NDVI / Sentinel-1 site inputs and the NASA POWER climate. The Kaggle-derived features add
synthetic signal that should be dropped or down-weighted, and every count-based dataset reflects reporting as much
as landslide occurrence.
""")

# =============================================================================
def main():
    if sys.platform == "win32":     # zmq needs a selector loop on Windows (silences a harmless warning)
        import asyncio
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3.13", "language": "python"}
    nb.metadata["title"] = "LEWS — Exploratory Data Analysis"
    print("executing notebook ...", flush=True)
    NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
    nbf.write(nb, HERE / "LEWS_EDA.ipynb")
    exp = HTMLExporter(template_name="lab")
    exp.exclude_input = True
    exp.exclude_input_prompt = True
    exp.exclude_output_prompt = True
    html, _ = exp.from_notebook_node(nb, resources={"metadata": {"name": "LEWS — Exploratory Data Analysis"}})
    (HERE / "LEWS_EDA_report.html").write_text(html, encoding="utf-8")
    print("wrote LEWS_EDA.ipynb and LEWS_EDA_report.html")
    edge = next((p for p in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                             r"C:\Program Files\Microsoft\Edge\Application\msedge.exe") if os.path.exists(p)), None)
    if edge:
        pdf = HERE / "LEWS_EDA_report.pdf"
        subprocess.run([edge, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={pdf}", (HERE / "LEWS_EDA_report.html").as_uri()],
                       check=False, timeout=180, capture_output=True)
        print("wrote LEWS_EDA_report.pdf" if pdf.exists() else "PDF export failed (open the HTML and print to PDF)")


if __name__ == "__main__":
    main()
