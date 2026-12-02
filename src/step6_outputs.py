"""
Step 6 - maps, charts and the one-page site sheets.

Outputs (all in outputs/):
  map_top50.html          interactive map (open in a browser)
  map_top50.png           static map of the top 50 for the slides
  sites_example_philadelphia.png   how accidents were grouped into sites
  model_fit.png           observed vs Poisson vs NB count distribution
  validation_chart.png    top-50 lists compared on later years
  site_sheet_1..3.pdf     one-page sheet per top-3 site
"""
import json

import folium
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")                       # draw to files, no window
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

import config

BLUE, ORANGE, GREY, DARK = "#257de0", "#f47230", "#b8b8b8", "#191919"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#888888"})


def load():
    sites = pd.read_parquet(config.DATA_DIR / "sites_ranked.parquet")
    acc = pd.read_parquet(config.ACC_SITES_FILE)
    return sites, acc


# ------------------------------------------------------------------ maps
def interactive_map(sites):
    eb = sites.sort_values("rank_eb").head(config.TOP_N)
    raw_only = sites[(sites["rank_raw"] <= config.TOP_N) & (sites["rank_eb"] > config.TOP_N)]
    m = folium.Map(location=[40.9, -77.6], zoom_start=7, tiles="cartodbpositron")
    for _, r in eb.iterrows():
        popup = (f"<b>EB rank {int(r.rank_eb)}</b> ({r.site_type})<br>{r.Street}, {r.city}<br>"
                 f"observed {r.observed_per_year:.1f}/yr, expected {r.expected_per_year:.1f}/yr<br>"
                 f"EB {r.eb_per_year:.1f}/yr, weighted excess {r.weighted_excess:.1f}<br>"
                 f"2020-21 accidents: {int(r.n_test)}"
                 + ("<br><i>flag: unstable reporting</i>" if r.unstable_reporting else ""))
        folium.CircleMarker([r.lat, r.lng], radius=7, color=BLUE, fill=True,
                            fill_opacity=0.85, popup=popup,
                            tooltip=f"#{int(r.rank_eb)} {r.Street}").add_to(m)
    for _, r in raw_only.iterrows():
        folium.CircleMarker([r.lat, r.lng], radius=6, color=ORANGE, fill=False, weight=2,
                            tooltip=f"Raw-count top 50 only: {r.Street}").add_to(m)
    legend = ("<div style='position:fixed;bottom:20px;left:20px;z-index:999;background:white;"
              "padding:8px;border:1px solid #999;font-size:13px'>"
              f"<span style='color:{BLUE}'>&#9679;</span> EB top 50 (ours)<br>"
              f"<span style='color:{ORANGE}'>&#9675;</span> only in raw-count top 50</div>")
    m.get_root().html.add_child(folium.Element(legend))
    m.save(config.OUT_DIR / "map_top50.html")


def static_map(sites, acc):
    train = acc[acc["Year"].isin(config.TRAIN_YEARS)]
    eb = sites.sort_values("rank_eb").head(config.TOP_N)
    raw_only = sites[(sites["rank_raw"] <= config.TOP_N) & (sites["rank_eb"] > config.TOP_N)]
    fig, ax = plt.subplots(figsize=(11, 6.5))
    # every 2016-19 accident as a faint dot: this draws the road network
    ax.scatter(train["Start_Lng"], train["Start_Lat"], s=0.8, c="#9a9a9a", alpha=0.5, lw=0)
    ax.scatter(raw_only["lng"], raw_only["lat"], s=60, facecolors="none",
               edgecolors=ORANGE, lw=1.5, label="Only in raw-count top 50")
    ax.scatter(eb["lng"], eb["lat"], s=40, c=BLUE, edgecolors="white", lw=1,
               label="EB top 50 (ours)", zorder=3)
    ax.set_aspect(1 / np.cos(np.radians(41)))        # rough equal-area look
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.set_title("Pennsylvania: top 50 sites to redesign (Empirical Bayes, 2016-2019)",
                 loc="left", fontsize=12)
    ax.legend(loc="upper left", frameon=False)
    for city, (lng, lat) in {"Philadelphia": (-75.16, 39.95), "Pittsburgh": (-80.0, 40.44),
                             "Harrisburg": (-76.88, 40.27)}.items():
        ax.annotate(city, (lng, lat), xytext=(5, 8), textcoords="offset points",
                    fontsize=9, color="#444444")
    fig.tight_layout()
    fig.savefig(config.OUT_DIR / "map_top50.png", dpi=160)
    plt.close(fig)


def sites_example(sites, acc):
    """Zoom into central Philadelphia to show what a 'site' is."""
    box = dict(lat=(39.94, 39.985), lng=(-75.20, -75.13))
    inb = lambda d, la, ln: d[la].between(*box["lat"]) & d[ln].between(*box["lng"])
    a = acc[acc["Year"].isin(config.TRAIN_YEARS)]
    a = a[inb(a, "Start_Lat", "Start_Lng")]
    s = sites[inb(sites, "lat", "lng")]
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.scatter(a["Start_Lng"], a["Start_Lat"], s=3, c="#666666", alpha=0.5, lw=0,
               label="Accident 2016-19")
    deg = lambda m: m / 111_000                     # metres -> degrees latitude
    for _, r in s.iterrows():
        is_int = r.site_type == "intersection"
        rad = deg(config.INTERSECTION_RADIUS_M if is_int else config.SEGMENT_RADIUS_M)
        ax.add_patch(Ellipse((r.lng, r.lat), 2 * rad / np.cos(np.radians(40)), 2 * rad,
                             fill=False, lw=0.8, color=BLUE if is_int else ORANGE, alpha=0.8))
    ax.plot([], [], color=BLUE, label="Intersection site (76 m)")
    ax.plot([], [], color=ORANGE, label="Stretch site (250 m, same street)")
    ax.set_xlim(box["lng"]); ax.set_ylim(box["lat"])
    ax.set_aspect(1 / np.cos(np.radians(40)))
    ax.set_title("How accidents become sites: central Philadelphia", loc="left")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(config.OUT_DIR / "sites_example_philadelphia.png", dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------ charts
def model_fit_chart():
    f = pd.read_csv(config.OUT_DIR / "model_fit_frequency_table.csv")
    x = np.arange(len(f))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x, f["observed"], color="#d9d9d9", label="Observed sites", width=0.8)
    ax.plot(x, f["poisson"], "o-", color=ORANGE, lw=2, ms=6, label="Poisson predicts")
    ax.plot(x, f["neg_binomial"], "s-", color=BLUE, lw=2, ms=6, label="Negative binomial predicts")
    ax.set_xticks(x, f["k"]); ax.set_xlabel("Accidents at the site, 2016-2019")
    ax.set_ylabel("Number of sites")
    ax.set_title("Poisson cannot produce this many quiet AND very busy sites; NB comes closer",
                 loc="left", fontsize=11)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(config.OUT_DIR / "model_fit.png", dpi=160)
    plt.close(fig)


def validation_chart():
    v = pd.read_csv(config.OUT_DIR / "validation_all_sources.csv")
    b = pd.read_csv(config.OUT_DIR / "backtest_same_feed_2016_17_to_2018_19.csv")
    # leave out the "stable sites" lists: they answer a different question
    v = v[(v["top_n"] == config.TOP_N) & ~v["list"].str.contains("stable sites")]
    b = b[b["top_n"] == config.TOP_N]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, d, col, title in [
        (axes[0], b, "accidents_2018_19", "Same-feed backtest: rank 2016-17, count 2018-19"),
        (axes[1], v, "accidents_2020_21", "Required test: rank 2016-19, count 2020-21"),
    ]:
        d = d.iloc[::-1]
        # blue = our ranking, orange = ablations (severity on/off), grey = the rest
        colors = [BLUE if n == "EB excess (ours)" else ORANGE if "severity" in n else GREY
                  for n in d["list"]]
        ax.barh(d["list"], d[col], color=colors, height=0.6)
        for y, val in enumerate(d[col]):
            ax.text(val, y, f" {val:,}", va="center", fontsize=9)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("Accidents at the 50 listed sites")
        ax.set_xlim(0, d[col].max() * 1.18)
    fig.tight_layout()
    fig.savefig(config.OUT_DIR / "validation_chart.png", dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------ site sheets
def what_to_check(a, r):
    """Plain, data-backed prompts for the site visit. These are questions
    for an engineer, not conclusions - the data cannot see the road."""
    out = []
    night = (a["Sunrise_Sunset"] == "Night").mean()
    wet = a["Weather_Condition"].fillna("").str.contains("Rain|Snow|Drizzle|Sleet|Ice", case=False).mean()
    peak = a["Start_Time"].dt.hour.between(15, 18).mean()
    if night > 0.35:
        out.append(f"{night:.0%} of accidents at night: check lighting and sign visibility.")
    if wet > 0.20:
        out.append(f"{wet:.0%} in rain/snow: check drainage, skid resistance, ponding.")
    if peak > 0.35:
        out.append(f"{peak:.0%} between 3 and 7 pm: check queues backing onto the main line.")
    if r.site_type == "intersection":
        out.append("Junction/ramp area: check merge length, signal timing, sight lines.")
    else:
        out.append("Stretch: check lane drops, curves, weaving between close exits.")
    if r.unstable_reporting:
        out.append("Counts jump between years: confirm the data feed before spending.")
    return out


def site_sheet(r, acc, rank, pdf_path):
    a = acc[acc["site_id"] == r.site_id]
    a_tr = a[a["Year"].isin(config.TRAIN_YEARS)]
    fig = plt.figure(figsize=(8.27, 11.69))                 # A4 portrait
    fig.text(0.06, 0.965, f"Site sheet #{rank}: {r.Street}, {r.city}", fontsize=15, weight="bold")
    fig.text(0.06, 0.945, f"{r.site_type.title()} site  |  {r.county} County  |  road class: "
             f"{r.road_class}  |  centre {r.lat:.5f}, {r.lng:.5f}  |  id {r.site_id}",
             fontsize=9, color="#555555")

    # key numbers
    facts = [
        ("Observed accidents / year (2016-19)", f"{r.observed_per_year:.1f}"),
        ("Expected for a site like this / year", f"{r.expected_per_year:.1f}"),
        ("Empirical Bayes estimate / year", f"{r.eb_per_year:.1f}"),
        ("Excess over expected / year", f"{r.excess_per_year:.1f}"),
        ("Severity factor (1.0 = state average)", f"{r.severity_factor:.2f}"),
        ("Severity-weighted excess (ranking score)", f"{r.weighted_excess:.1f}"),
        ("Rank by raw 2016-19 count", f"{int(r.rank_raw)}"),
        ("Accidents 2020-21 (test years, not used)", f"{int(r.n_test)}"),
    ]
    for i, (k, v) in enumerate(facts):
        y = 0.91 - i * 0.022
        fig.text(0.06, y, k, fontsize=10)
        fig.text(0.50, y, v, fontsize=10, weight="bold")

    # yearly counts
    ax1 = fig.add_axes([0.07, 0.56, 0.40, 0.15])
    yrs = list(range(2016, 2024))
    counts = [a[a["Year"] == y].shape[0] for y in yrs]
    ax1.bar(yrs, counts, color=[BLUE if y in config.TRAIN_YEARS else GREY for y in yrs])
    ax1.set_title("Accidents per year (blue = used for ranking)", fontsize=9, loc="left")
    ax1.set_xticks(yrs, [str(y)[2:] for y in yrs], fontsize=8)

    # severity mix
    ax2 = fig.add_axes([0.57, 0.56, 0.36, 0.15])
    sev = a_tr["Severity"].value_counts().reindex([1, 2, 3, 4], fill_value=0)
    ax2.bar([str(s) for s in sev.index], sev.values, color=BLUE)
    ax2.set_title("Severity 2016-19 (1 = minor delay, 4 = major)", fontsize=9, loc="left")

    # local map
    ax3 = fig.add_axes([0.07, 0.22, 0.40, 0.29])
    ax3.scatter(a["Start_Lng"], a["Start_Lat"], s=8, alpha=0.5, lw=0,
                c=np.where(a["Year"].isin(config.TRAIN_YEARS), BLUE, GREY))
    rad = (config.INTERSECTION_RADIUS_M if r.site_type == "intersection"
           else config.SEGMENT_RADIUS_M) / 111_000
    # a circle of radius `rad` metres is wider in degrees of longitude
    ax3.add_patch(Ellipse((r.lng, r.lat), 2 * rad / np.cos(np.radians(r.lat)), 2 * rad,
                          fill=False, color=DARK, ls="--"))
    ax3.set_aspect(1 / np.cos(np.radians(r.lat)))
    ax3.set_xlim(r.lng - 2 * rad / np.cos(np.radians(r.lat)), r.lng + 2 * rad / np.cos(np.radians(r.lat))); ax3.set_ylim(r.lat - 1.4 * rad, r.lat + 1.4 * rad)
    ax3.set_title("Accident points (blue 2016-19, grey later)", fontsize=9, loc="left")
    ax3.set_xticks([]); ax3.set_yticks([])
    # 100 m scale bar in the bottom-left corner
    x0, y0 = r.lng - 1.8 * rad / np.cos(np.radians(r.lat)), r.lat - 1.25 * rad
    ax3.plot([x0, x0 + 100 / (111_000 * np.cos(np.radians(r.lat)))], [y0, y0], color=DARK, lw=2)
    ax3.text(x0, y0 + 0.08 * rad, "100 m", fontsize=8)

    # hour of day
    ax4 = fig.add_axes([0.57, 0.22, 0.36, 0.13])
    hrs = a_tr["Start_Time"].dt.hour.value_counts().reindex(range(24), fill_value=0)
    ax4.bar(hrs.index, hrs.values, color=BLUE, width=0.8)
    ax4.set_title("Hour of day, 2016-19", fontsize=9, loc="left")
    ax4.tick_params(labelsize=7)
    wx = a_tr["Weather_Condition"].fillna("Unknown").value_counts(normalize=True).head(4)
    fig.text(0.57, 0.47, "Top weather, 2016-19", fontsize=9, weight="bold")
    for i, (k, v) in enumerate(wx.items()):
        fig.text(0.57, 0.45 - i * 0.017, f"{k}: {v:.0%}", fontsize=9)
    fig.text(0.57, 0.375, f"Night: {(a_tr['Sunrise_Sunset'] == 'Night').mean():.0%} of accidents",
             fontsize=9)

    # visit prompts + example description
    fig.text(0.06, 0.17, "What to check on site (from the data; to confirm in the field)",
             fontsize=11, weight="bold")
    for i, line in enumerate(what_to_check(a_tr, r)):
        fig.text(0.07, 0.15 - i * 0.018, "- " + line, fontsize=9)
    ex = a_tr["Description"].dropna()
    if len(ex):
        fig.text(0.06, 0.045, "Typical record: " + ex.iloc[len(ex) // 2][:120],
                 fontsize=8, style="italic", color="#555555")
    fig.text(0.06, 0.02, "Note: Severity in this dataset measures traffic delay, not injury. "
             "No traffic volume is available; 'expected' is for similar sites in the same county.",
             fontsize=7, color="#777777")
    fig.savefig(pdf_path)
    plt.close(fig)


def run():
    sites, acc = load()
    interactive_map(sites)
    static_map(sites, acc)
    sites_example(sites, acc)
    model_fit_chart()
    validation_chart()
    top3 = sites.sort_values("rank_eb").head(3)
    for i, (_, r) in enumerate(top3.iterrows(), start=1):
        site_sheet(r, acc, i, config.OUT_DIR / f"site_sheet_{i}.pdf")
    print("Saved maps, charts and site sheets to", config.OUT_DIR)


if __name__ == "__main__":
    run()
