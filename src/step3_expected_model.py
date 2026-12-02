"""
Step 3 - how many accidents SHOULD a site like this have per year?

This is a "safety performance function" (SPF): a count regression of
2016-2019 accidents on the site's features. Road-safety engineers
normally put traffic volume (AADT) in the SPF. This dataset has none,
so we use proxies that track volume:
  * road class (interstate > US route > state route > local)
  * site type (intersection vs stretch)
  * share of the site's accidents near a signal / stop / crossing,
    and whether there is a railway crossing
  * county (urban vs rural, and also how well the data feeds cover it)
So "expected" here means "expected for a site of this kind in this
county", not "expected per vehicle". Section 5 of the README says
what that costs us.

Two important details:
  1. Poisson vs negative binomial. Poisson forces variance = mean.
     Accident counts usually vary MORE than that between similar sites
     (unmeasured volume, geometry...). The NB adds a parameter alpha:
     variance = mu + alpha * mu^2. We test whether alpha > 0.
  2. Truncation. Our sites exist only because they had at least one
     accident in 2016-2019 (we have no list of all roads). The textbook
     fix is a ZERO-TRUNCATED NB. We try it (check_truncated_nb), but on
     this data its alpha runs off to more than 1,000 and never converges:
     there are far more one-accident sites than any NB can produce, so
     the "population of all roads" behind them cannot be recovered.
     We therefore fit the ordinary NB to the sites we have and read the
     result as "expected count for a site that is on our list". This
     makes the expected values somewhat too high (every site has >= 1),
     which makes the excess estimates conservative, not inflated.
"""
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.discrete.truncated_model import TruncatedLFNegativeBinomialP

import config

TRAIN_COLS = [f"n_{y}" for y in config.TRAIN_YEARS]


def design_matrix(sites):
    """Turn site features into numbers the regression can use."""
    X = pd.DataFrame(index=sites.index)
    X["intersection"] = (sites["site_type"] == "intersection").astype(float)
    # road class as dummies, 'local' is the baseline
    for rc in ["interstate", "us_route", "state_route", "major_local"]:
        X[f"road_{rc}"] = (sites["road_class"] == rc).astype(float)
    for f in ["signal", "stop", "crossing", "junction", "railway"]:
        X[f] = sites[f].astype(float)
    # the 10 counties with most sites get their own effect; rest = "other"
    top = sites["county"].value_counts().index[:10]
    for c in top:
        X[f"county_{c}"] = (sites["county"] == c).astype(float)
    return sm.add_constant(X)


def frequency_table(y, mu, alpha=None, max_k=10):
    """Observed vs model-predicted number of sites with k accidents
    (k = 1..max_k, and 'max_k+'). Every site has >= 1 accident, so the
    model probabilities are rescaled to "given at least one" before
    comparing. A good model matches the observed column."""
    rows = []
    for k in range(1, max_k + 1):
        if alpha is None:
            p, p0 = stats.poisson.pmf(k, mu), stats.poisson.pmf(0, mu)
        else:
            n = 1 / alpha                       # scipy's NB parametrisation
            p = stats.nbinom.pmf(k, n, n / (n + mu))
            p0 = stats.nbinom.pmf(0, n, n / (n + mu))
        rows.append((str(k), int((y == k).sum()), float((p / (1 - p0)).sum())))
    tbl = pd.DataFrame(rows, columns=["k", "observed", "expected"])
    tail = pd.DataFrame([{"k": f"{max_k + 1}+",
                          "observed": int((y > max_k).sum()),
                          "expected": len(y) - tbl["expected"].sum()}])
    return pd.concat([tbl, tail], ignore_index=True)


def check_truncated_nb(y, X, start):
    """Try the zero-truncated NB (see module doc, point 2). Returns its
    alpha and whether the optimiser converged - reported, not used."""
    try:
        m = TruncatedLFNegativeBinomialP(y, X, truncation=0)
        r = m.fit(start_params=start, method="nm", maxiter=2000, disp=0)
        r = m.fit(start_params=r.params, method="bfgs", maxiter=200, disp=0)
        return float(r.params["alpha"]), bool(r.mle_retvals.get("converged"))
    except Exception:                      # numerical failure is itself the answer
        return float("nan"), False


def run():
    sites = pd.read_parquet(config.SITES_FILE)
    sites["n_train"] = sites[TRAIN_COLS].sum(axis=1)
    # sites that lost all their accidents to a nearby intersection
    # (assignment rule in step 2) have no 2016-19 data: drop them
    sites = sites[sites["n_train"] > 0].reset_index(drop=True)

    X = design_matrix(sites)
    y = sites["n_train"].to_numpy()

    pois = sm.Poisson(y, X).fit(disp=0, maxiter=300)
    nb = sm.NegativeBinomial(y, X, loglike_method="nb2").fit(disp=0, maxiter=300)
    alpha = float(nb.params["alpha"])
    zt_alpha, zt_ok = check_truncated_nb(y, X, np.append(nb.params.values[:-1], 1.0))

    # Likelihood-ratio test: is the extra NB parameter worth it?
    # alpha=0 sits on the boundary, so the p-value is halved (chi-bar^2).
    lr = 2 * (nb.llf - pois.llf)
    p_lr = 0.5 * stats.chi2.sf(lr, df=1)

    # Expected 4-year count for each site - what Empirical Bayes needs.
    mu_pois = pois.predict()
    mu_nb = nb.predict()

    # Pearson dispersion of the Poisson fit: ~1 if Poisson fits,
    # much bigger than 1 means over-dispersion -> use the NB
    dispersion = np.sum((y - mu_pois) ** 2 / mu_pois) / (len(y) - X.shape[1])

    ft_p = frequency_table(y, mu_pois)
    ft_nb = frequency_table(y, mu_nb, alpha)
    freq = ft_p.rename(columns={"expected": "poisson"}).merge(
        ft_nb[["k", "expected"]].rename(columns={"expected": "neg_binomial"}), on="k")

    summary = {
        "n_sites": int(len(y)),
        "poisson_loglik": float(pois.llf), "poisson_aic": float(pois.aic),
        "negbin_loglik": float(nb.llf), "negbin_aic": float(nb.aic),
        "negbin_alpha": alpha,
        "lr_statistic": float(lr), "lr_p_value": float(p_lr),
        "poisson_pearson_dispersion": float(dispersion),
        "zero_truncated_nb_alpha": zt_alpha,
        "zero_truncated_nb_converged": zt_ok,
    }
    config.OUT_DIR.mkdir(exist_ok=True)
    (config.OUT_DIR / "model_comparison.json").write_text(json.dumps(summary, indent=2))
    freq.to_csv(config.OUT_DIR / "model_fit_frequency_table.csv", index=False)
    coefs = pd.DataFrame({"coef": nb.params, "std_err": nb.bse,
                          "rate_ratio": np.exp(nb.params)}).round(4)
    coefs.to_csv(config.OUT_DIR / "negbin_coefficients.csv")

    # keep what step 4 needs: expected 4-year count and alpha
    sites["mu_train"] = mu_nb
    sites.to_parquet(config.DATA_DIR / "sites_modelled.parquet", index=False)
    (config.DATA_DIR / "alpha.json").write_text(json.dumps({"alpha": alpha}))

    print(json.dumps(summary, indent=2))
    print(freq.round(1).to_string(index=False))
    print(coefs.to_string())
    return sites, alpha


if __name__ == "__main__":
    run()
