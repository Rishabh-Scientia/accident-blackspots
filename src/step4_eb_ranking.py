"""
Step 4 - Empirical Bayes (EB) ranking.

For each site we have two numbers for 2016-2019:
  mu = what a typical site LIKE THIS records (from the NB model, step 3)
  y  = what THIS site actually recorded
EB blends them:
  EB = w * mu + (1 - w) * y,   with   w = 1 / (1 + alpha * mu)
  * alpha is the NB over-dispersion from step 3.
  * If similar sites vary a lot (big alpha * mu), w is small and we
    trust the site's own count. If they vary little, w is big and an
    unusual count is mostly treated as luck.
  * The result is the best estimate of the site's TRUE long-run
    accident level, with the luck (regression to the mean) taken out.

Excess = EB - mu: how many more accidents the site has than a typical
site of its kind. That is the part a redesign can hope to remove.

Severity: accidents with Severity 3-4 count more (weights in config).
Each site's average weight is shrunk toward the state average, so one
Severity-4 accident at a quiet site does not dominate. Then
  weighted_excess = excess * site_severity_factor   (per year)
We rank by weighted_excess. Only sites with POSITIVE excess can enter
the list: a site that is safer than its peers is not a blackspot.
"""
import json

import numpy as np
import pandas as pd

import config

N_TRAIN_YEARS = len(config.TRAIN_YEARS)


def severity_factor(acc, sites):
    """Shrunken average severity weight per site (2016-2019 only)."""
    train = acc[acc["Year"].isin(config.TRAIN_YEARS) & acc["site_id"].notna()].copy()
    train["w"] = train["Severity"].map(config.SEVERITY_WEIGHTS)
    state_mean = train["w"].mean()
    g = train.groupby("site_id")["w"].agg(["sum", "count"])
    k = config.SEVERITY_PRIOR_N
    # like adding k "average" accidents to every site before averaging
    factor = (g["sum"] + k * state_mean) / (g["count"] + k)
    # express relative to the state average: 1.0 = typical severity mix
    return (factor / state_mean).reindex(sites["site_id"]).fillna(1.0).to_numpy(), state_mean


def run():
    sites = pd.read_parquet(config.DATA_DIR / "sites_modelled.parquet")
    acc = pd.read_parquet(config.ACC_SITES_FILE)
    alpha = json.loads((config.DATA_DIR / "alpha.json").read_text())["alpha"]

    y = sites["n_train"].to_numpy()
    mu = sites["mu_train"].to_numpy()

    w = 1.0 / (1.0 + alpha * mu)                 # EB weight on the model
    eb = w * mu + (1 - w) * y                    # EB estimate (4 years)
    sev, _ = severity_factor(acc, sites)

    sites["eb_weight"] = w
    sites["eb_per_year"] = eb / N_TRAIN_YEARS
    sites["expected_per_year"] = mu / N_TRAIN_YEARS
    sites["observed_per_year"] = y / N_TRAIN_YEARS
    sites["excess_per_year"] = (eb - mu) / N_TRAIN_YEARS
    sites["severity_factor"] = sev
    sites["weighted_excess"] = sites["excess_per_year"] * sev

    # Reporting-stability flag. EB assumes a site's counts come from one
    # steady process. A site that jumps between 0 and many accidents in
    # different years (e.g. 0,0,2,48) is almost always a change in the
    # data feed (road renamed, new sensor coverage), not a change in
    # safety. We do not drop these sites, we flag them for a manual check.
    Y = sites[[f"n_{yr}" for yr in config.TRAIN_YEARS]].to_numpy()
    big = Y.max(axis=1) >= 8
    sites["unstable_reporting"] = big & (Y.max(axis=1) > 6 * np.maximum(Y.min(axis=1), 0.5))

    # the three rankings we compare in step 5
    sites["rank_eb"] = sites["weighted_excess"].rank(ascending=False, method="first")
    sites["rank_raw"] = sites["n_train"].rank(ascending=False, method="first")
    sites["rank_raw_2019"] = sites["n_2019"].rank(ascending=False, method="first")

    sites.to_parquet(config.DATA_DIR / "sites_ranked.parquet", index=False)

    cols = ["site_id", "site_type", "Street", "city", "county", "road_class",
            "n_train", "expected_per_year", "observed_per_year", "eb_per_year",
            "excess_per_year", "severity_factor", "weighted_excess", "rank_raw",
            "unstable_reporting",
            "lat", "lng"]
    top = sites.sort_values("rank_eb").head(config.TOP_N)[cols].round(3)
    top.insert(0, "rank", range(1, len(top) + 1))
    top.to_csv(config.OUT_DIR / "top50_eb.csv", index=False)
    raw = sites.sort_values("rank_raw").head(config.TOP_N)[cols].round(3)
    raw.insert(0, "rank", range(1, len(raw) + 1))
    raw.to_csv(config.OUT_DIR / "top50_raw_count.csv", index=False)

    print(f"alpha = {alpha:.3f}")
    print(top.head(10)[["rank", "site_type", "Street", "city", "observed_per_year",
                        "expected_per_year", "eb_per_year", "weighted_excess"]].to_string(index=False))
    overlap = len(set(top["site_id"]) & set(raw["site_id"]))
    print(f"Overlap between EB top {config.TOP_N} and raw-count top {config.TOP_N}: {overlap}")
    return sites


if __name__ == "__main__":
    run()
