"""
Step 5 - prove it: did the EB list really pick the worse sites?

Everything was ranked with 2016-2019 only. Now we look at 2020-2021,
which the ranking never saw, and ask for each top-50 list:
  * how many accidents did its sites have in 2020-2021?
  * how much did they "drop" compared to 2016-2019?
    (a big drop = the list was chasing bad luck: regression to the mean)

Lists compared:
  EB excess  - our ranking (severity-weighted excess, step 4)
  EB total   - sites with the highest EB estimate (not excess)
  Raw 4-year - the obvious method: most accidents in 2016-2019
  Raw 2019   - "last year's count", the method the brief warns about
Ablations (which part of our ranking does the work?):
  EB excess, no severity - our ranking without the severity factor
  Raw count x severity   - the raw count times the same severity factor
  Result: the severity factor, not EB, makes the difference at the
  top 50. Top sites have 68-254 accidents, so EB puts 70-95% of its
  weight on the site's own count and hardly changes their order.

Data warning: the feeds behind this dataset changed. In Pennsylvania
2016-2019 is ~87% "Source2" while 2020-2021 is ~75% "Source1", and
Source1 places accidents at slightly different points and assigns
Severity differently. So we also:
  1. use the SAME sites for every list (differences in coverage hit all
     lists alike - we compare lists, not years);
  2. repeat the test counting only Source2 accidents in 2020-2021
     (the same feed as the training years);
  3. run a SAME-FEED backtest inside the training years: rank with
     2016-2017, test on 2018-2019 (84% and 91% Source2), which mostly
     separates regression to the mean from feed changes;
  4. check across all sites whether EB predicts 2020-2021 counts better
     than the raw count does (correlation and error after scaling for
     the overall change in volume);
  5. compare "stable sites only" lists for EB AND the raw count, so the
     unstable-reporting filter is judged fairly.
"""
import json

import numpy as np
import pandas as pd
from scipy import stats

import config
from step3_expected_model import design_matrix
import statsmodels.api as sm


def future_counts(acc, sites, source=None):
    """2020-2021 accidents (and severity-weighted) per site."""
    a = acc[acc["Year"].isin(config.TEST_YEARS) & acc["site_id"].notna()].copy()
    if source:
        a = a[a["Source"] == source]
    a["w"] = a["Severity"].map(config.SEVERITY_WEIGHTS)
    g = a.groupby("site_id").agg(n=("ID", "size"), w=("w", "sum"))
    g = g.reindex(sites["site_id"]).fillna(0)
    return g["n"].to_numpy(), g["w"].to_numpy()


def compare_lists(sites, fut_n, fut_w, top_n):
    rows = []
    lists = {
        "EB excess (ours)": sites["rank_eb"],
        "EB total": sites["eb_per_year"].rank(ascending=False, method="first"),
        "Raw count 2016-19": sites["rank_raw"],
        "Raw count 2019 only": sites["rank_raw_2019"],
        # same EB ranking, skipping sites flagged as unstable reporting
        "EB excess, stable sites": sites["weighted_excess"].where(
            ~sites["unstable_reporting"], -np.inf).rank(ascending=False, method="first"),
        # the same filter on the raw count, so the comparison is fair
        "Raw count 2016-19, stable sites": sites["n_train"].where(
            ~sites["unstable_reporting"], -np.inf).rank(ascending=False, method="first"),
        # ablations: which part of our ranking does the work?
        "EB excess, no severity": sites["excess_per_year"].rank(ascending=False, method="first"),
        "Raw count 2016-19 x severity": (sites["n_train"] * sites["severity_factor"]).rank(
            ascending=False, method="first"),
    }
    for name, rank in lists.items():
        m = (rank <= top_n).to_numpy()
        past_per_year = sites.loc[m, "n_train"].sum() / len(config.TRAIN_YEARS)
        fut_per_year = fut_n[m].sum() / len(config.TEST_YEARS)
        rows.append({
            "list": name, "top_n": top_n,
            "accidents_2020_21": int(fut_n[m].sum()),
            "severity_weighted_2020_21": float(fut_w[m].sum()),
            "past_per_year": round(past_per_year, 1),
            "future_per_year": round(fut_per_year, 1),
            "future_vs_past": round(fut_per_year / past_per_year, 3),
        })
    return pd.DataFrame(rows)


def same_feed_backtest(sites):
    """Rank on 2016-2017, test on 2018-2019 (mostly the same data feed).
    The counts and the NB model used for ranking are refit on 2016-2017
    only. Some 2018-19 information does remain: site locations, site
    features and the severity factor are built from 2016-2019. That
    effect is small: a severity factor from 2016-2017 alone gives 2,583
    instead of 2,591 at top 50."""
    X = design_matrix(sites)
    y = (sites["n_2016"] + sites["n_2017"]).to_numpy()
    fut = (sites["n_2018"] + sites["n_2019"]).to_numpy()
    nb = sm.NegativeBinomial(y, X, loglike_method="nb2").fit(disp=0, maxiter=300)
    mu, alpha = nb.predict(), nb.params["alpha"]
    w = 1 / (1 + alpha * mu)
    eb = w * mu + (1 - w) * y
    scores = {
        "EB excess (ours)": (eb - mu) * sites["severity_factor"].to_numpy(),
        "EB total": eb,
        "Raw count 2016-17": y.astype(float),
        "Raw count 2017 only": sites["n_2017"].to_numpy().astype(float),
        # ablations, as in compare_lists
        "EB excess, no severity": eb - mu,
        "Raw count 2016-17 x severity": y * sites["severity_factor"].to_numpy(),
    }
    rows = []
    for top_n in (20, 50, 100):
        for name, sc in scores.items():
            idx = np.argsort(-sc, kind="stable")[:top_n]
            rows.append({"list": name, "top_n": top_n,
                         "accidents_2016_17": int(y[idx].sum()),
                         "accidents_2018_19": int(fut[idx].sum()),
                         "future_vs_past": round(fut[idx].sum() / y[idx].sum(), 3)})
    return pd.DataFrame(rows)


def prediction_check(sites, fut_n):
    """Across ALL sites: which 2016-19 number predicts 2020-21 better?"""
    past_raw = sites["n_train"].to_numpy() / len(config.TRAIN_YEARS)
    past_eb = sites["eb_per_year"].to_numpy()
    fut = fut_n / len(config.TEST_YEARS)
    # overall volume changed between periods (feeds, COVID); scale both
    # predictors by the same factor so only the ranking/shape is judged
    scale = fut.sum() / past_raw.sum()
    out = {"volume_scale_factor": float(scale)}
    for name, p in [("raw_count", past_raw), ("eb_estimate", past_eb)]:
        p = p * scale * past_raw.sum() / p.sum()       # same total for both
        out[f"{name}_spearman"] = float(stats.spearmanr(p, fut).statistic)
        out[f"{name}_mae"] = float(np.mean(np.abs(p - fut)))
        # error on sites that looked bad: past count in the top 1%
        hi = past_raw >= np.quantile(past_raw, 0.99)
        out[f"{name}_mae_top1pct"] = float(np.mean(np.abs(p[hi] - fut[hi])))
    return out


def run():
    sites = pd.read_parquet(config.DATA_DIR / "sites_ranked.parquet")
    acc = pd.read_parquet(config.ACC_SITES_FILE)

    fut_n, fut_w = future_counts(acc, sites)
    sites["n_test"] = fut_n
    res = pd.concat([compare_lists(sites, fut_n, fut_w, k) for k in (20, 50, 100, 200)])

    fn2, fw2 = future_counts(acc, sites, source="Source2")
    res_src2 = compare_lists(sites, fn2, fw2, config.TOP_N)

    pred = prediction_check(sites, fut_n)
    backtest = same_feed_backtest(sites)

    # coverage table for the slides: accidents per year by source
    cov = pd.crosstab(acc["Year"], acc["Source"])
    cov["matched_to_site"] = acc.groupby("Year")["site_id"].apply(lambda s: s.notna().mean()).round(3)

    res.to_csv(config.OUT_DIR / "validation_all_sources.csv", index=False)
    res_src2.to_csv(config.OUT_DIR / "validation_source2_only.csv", index=False)
    backtest.to_csv(config.OUT_DIR / "backtest_same_feed_2016_17_to_2018_19.csv", index=False)
    cov.to_csv(config.OUT_DIR / "coverage_by_year_source.csv")
    (config.OUT_DIR / "prediction_check.json").write_text(json.dumps(pred, indent=2))
    sites.to_parquet(config.DATA_DIR / "sites_ranked.parquet", index=False)

    print(res.to_string(index=False))
    print("\nSource2 only:\n" + res_src2.to_string(index=False))
    print("\nSame-feed backtest:\n" + backtest.to_string(index=False))
    print(json.dumps(pred, indent=2))
    print(cov.to_string())


if __name__ == "__main__":
    run()
