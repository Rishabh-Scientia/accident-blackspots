# Which accident blackspots should Pennsylvania fix first?

*Rishabh Yadav · December 2026*

Case 3 of the AI/ML case study. This project ranks road locations in one US state by how many
accidents they have **beyond what a similar site would normally have**, using the Empirical Bayes
(EB) method that road-safety engineers use. It then checks on later years whether that ranking
beats a simple "most accidents" list.

## Run it (4 commands, about 5 minutes)

Needs Python 3.12 or newer (tested on 3.13).

```bash
pip install -r requirements.txt
export KAGGLE_API_TOKEN=<your Kaggle API token>      # Kaggle > Settings > API > Create New Token
kaggle datasets download sobhanmoosavi/us-accidents -p data
python run_all.py
```

On Windows PowerShell, the second line is `$env:KAGGLE_API_TOKEN="<your Kaggle API token>"`.

Step 1 reads the 3 GB CSV **straight out of the zip** in chunks, keeps only Pennsylvania rows and
22 of the 46 columns, saves `data/accidents_state.parquet` (about 17 MB), and **deletes the
650 MB zip**. No unzipped copy is ever written to disk. Everything else runs from the small file.
**Shortcut:** this folder already includes `data/accidents_state.parquet`. If it is there, skip the
Kaggle commands and just run `pip install -r requirements.txt` and `python run_all.py`. Step 1 sees the file and
skips the download.

Step 3 prints two `ConvergenceWarning` lines. They come from the zero-truncated NB that we try and
expect to fail (see section 2); the Poisson and NB models we use both converge.

Outputs land in `outputs/`. Open `outputs/map_top50.html` in a browser for the interactive map.

## Assumptions (written down, as the brief asks)

| Topic | Assumption | Why |
|---|---|---|
| State | **Pennsylvania** (296,620 accidents, 2016–2023) | No state had been assigned yet. PA is mid-sized, has city grids and long rural interstates, and has data every year. To rerun for another state, change `STATE` in `src/config.py`, **and** replace the Pennsylvania-specific parts: the road-name alias table and the `PA-` road-class rule in `src/step2_sites.py`, and the map centre, city labels and Philadelphia example in `src/step6_outputs.py`. |
| Traffic volume | Not in the data. We use **proxies**: road class from the street name, intersection vs stretch, signal/stop/crossing flags, county. | "Expected" therefore means "for a site of this kind in this county", not "per vehicle". See *Limitations*. |
| Severity | Dataset severity 1–4 measures **traffic delay, not injury**. Weights 1, 1, 2, 4. | We still weight higher-impact events more, but gently, and shrink each site's severity mix toward the state average. |
| Site universe | Sites are built only from 2016–2019 accidents. | Keeps 2020–2021 completely out of site building, so the test is fair. |

## What each step does

| Step | File | Brief task |
|---|---|---|
| 1 | `src/step1_load_state.py` | Data handling: keep one state, small file, delete the big zip |
| 2 | `src/step2_sites.py` | Task 1: group accidents into intersections and stretches |
| 3 | `src/step3_expected_model.py` | Task 2: expected accidents, Poisson vs negative binomial |
| 4 | `src/step4_eb_ranking.py` | Task 3: Empirical Bayes, severity-weighted excess, ranking |
| 5 | `src/step5_validate.py` | Task 4: test the top 50 on 2020–2021 (and a same-feed backtest) |
| 6 | `src/step6_outputs.py` | Maps, charts, one-page sheets for the top 3 sites |
| – | `DESIGN_india_chainage.md` | Task 5: written design answer |
| – | `WALKTHROUGH.md` | Plain-language walkthrough of every step, with interview Q&A |

All tunable numbers (radii, years, weights) are in `src/config.py`.

### 1. Sites (task 1)
* **Intersection site:** an accident flagged junction, signal, stop, crossing, give-way or
  roundabout. Radius **76 m (250 ft)**, the usual US "intersection-related" distance.
* **Stretch site:** every other accident, grouped **per street**, radius **250 m** (stretches of
  up to about 500 m). Grouping per street stops two parallel roads from merging.
* **Method:** "leader" clustering. The busiest accident becomes a centre, and every accident within
  the radius joins it. Repeat. Unlike DBSCAN this cannot chain a whole road into one cluster, so
  every site has a comparable size. This matters because we have no road lengths.
* Result: **7,600 intersections and 19,154 stretches** from 90,467 accidents in 2016–2019.
  25,965 of these sites keep at least one 2016–19 accident after assignment and are ranked.
* Street names are normalised (`I-76 E` = `I-76`). A small alias table maps old freeway names to
  route numbers (`Schuylkill Expy` = `I-76`), because the feed renamed roads in 2020 and sites
  otherwise "dropped to zero". The table is not complete (see *Limitations*).
* Map: `outputs/sites_example_philadelphia.png`, `outputs/map_top50.png`, `outputs/map_top50.html`.

### 2. Expected accidents (task 2)
Count regression of each site's 2016–2019 total on its features (25,965 sites with ≥ 1 accident).

| | Poisson | Negative binomial |
|---|---|---|
| Log-likelihood | −90,068 | **−56,878** |
| AIC | 180,178 | **113,800** |
| Pearson dispersion | **10.2** (should be ≈ 1) | – |
| alpha (over-dispersion) | – | **0.67** (LR test p < 0.001) |

The variance is about 10 times the mean, so Poisson is wrong: similar sites differ far more than luck
alone explains (unmeasured traffic, geometry). The NB adds `variance = mu + alpha * mu^2`, and
`outputs/model_fit.png` shows it matches the spread of counts much better. It still predicts too few
one-accident sites (7,056 against 14,591 observed), a side effect of building sites from accidents
(see *Truncation* below). Coefficients are in `outputs/negbin_coefficients.csv`. For example,
interstate sites expect about 3.1 times as many accidents as local roads.

*Truncation:* every site has ≥ 1 accident by construction. We tried a zero-truncated NB first. Its
alpha ran off to more than 1,000 without converging (far more one-accident sites than any NB can
produce), so we use the ordinary NB and say so. This makes "expected" slightly too high, which
makes the excess estimates **conservative**.

### 3. Empirical Bayes ranking (task 3)
`EB = w * expected + (1 − w) * observed`, `w = 1 / (1 + alpha * expected)`.
`excess = EB − expected`, then `weighted excess = excess × site severity factor` (per year). Sites
are ranked by weighted excess. Output: `outputs/top50_eb.csv`. Sites whose yearly counts jump
between 0 and many are flagged `unstable_reporting`, because that usually means a data-feed change.

Top 3 (sheets in `outputs/site_sheet_1..3.pdf`):

| # | Site | Observed / yr | Expected / yr | EB / yr | Weighted excess |
|---|---|---|---|---|---|
| 1 | I-376 E interchange, Pittsburgh | 63.5 | 2.6 | 55.8 | 78.2 |
| 2 | Schuylkill Expy (I-76) W stretch, Conshohocken | 57.0 | 2.3 | 49.4 | 67.0 |
| 3 | I-95 S interchange, Philadelphia | 53.3 | 5.6 | 50.3 | 64.4 |

### 4. Prove it (task 4)
Same sites for every list. "Accidents later" = accidents at the 50 listed sites. The two
ablation rows show which part of our ranking does the work.

| Top-50 list | **Same-feed backtest**<br>rank 2016–17 → count 2018–19 | **Required test**<br>rank 2016–19 → count 2020–21 |
|---|---|---|
| **EB excess × severity (ours)** | **2,591** | 2,526 |
| EB total | 2,286 | 2,484 |
| Raw count (all ranking years) | 2,292 | 2,520 |
| Raw count (last year only) | 2,471 | **3,230** |
| *Ablation:* EB excess, no severity | 2,274 | 2,543 |
| *Ablation:* raw count × severity | 2,619 | 2,547 |
| EB excess, stable sites only | – | 2,616 |
| Raw count, stable sites only | – | 2,724 |

**Honest reading:**
* Our ranking beats both raw-count lists when the data feed is stable: +13% against the
  multi-year count and +5% against last year's count, and also at top 20 and top 100.
* **The gain comes from the severity weighting, not from EB.** Without severity weights, EB excess
  scores 2,274, the same as the raw count (2,292). The raw count times the same severity factor
  scores 2,619. The top sites have 68 to 254 accidents in 4 years, so EB puts 70–95% of its weight
  on the site's own count and hardly changes their order. Severity 3 in this feed mostly marks
  freeway incidents (74% of interstate accidents are severity 3–4, against 12% on local roads),
  and freeway sites keep their counts more steadily.
* EB's own value is the per-site estimate: across all sites it predicts 2020–21 counts better than
  the raw count (Spearman 0.485 vs 0.463), with 18% less error on the busiest 1% of sites
  (9.4 vs 11.4).
* On the required 2020–21 test, the multi-year lists land between 2,484 and 2,547, and last year's
  count wins (3,230). That is mostly the data feed changing. In PA, 2016–2019 is 87% "Source2"
  and 2020–2021 is 75% "Source1" (Source2 falls to 24%). Only 56% of 2020–21 accidents fall on a
  2016–19 site. 32 of the "2019 only" top 50 carry the `unstable_reporting` flag: typically about
  3 accidents a year in 2016–18, then 30 or more in 2019 (new coverage, renamed roads). Any method
  that uses older years is penalised for that.
* Counting only Source2 accidents in 2020–21 doesn't remove the gap (Source2 coverage itself moved).
* Dropping flagged sites lifts our list to 2,616, but the same filter lifts the raw count to 2,724.
  So the flag is a data check for engineers, not a ranking gain. (16 of our top 50 carry it,
  against 32 of the "2019 only" list.)
* Even inside the backtest, last year's count beats the 2-year count (2,471 vs 2,292): coverage
  grew within Source2 too (84% of records in 2016–17, 91% in 2018–19). Regression to the mean is
  still visible: the raw 2016–17 top 50 fell 23% in 2018–19 while all accidents fell 12%.
* The backtest is not perfectly clean: site locations, site features and the severity factor use
  2016–2019. A severity factor from 2016–17 alone gives 2,583 instead of 2,591.

Files: `outputs/validation_all_sources.csv`, `validation_source2_only.csv`,
`backtest_same_feed_2016_17_to_2018_19.csv`, `coverage_by_year_source.csv`, `validation_chart.png`.

## Limitations
* **No traffic volume.** A busy freeway interchange will always look like it has "excess" relative to
  peers that carry less traffic. With PennDOT AADT counts we would add `log(AADT)` to the SPF.
  That is the single biggest improvement available.
* **Sites only exist where accidents happened** (no road inventory). A road network such as
  OpenStreetMap would give zero-accident sites and a proper SPF.
* **Incomplete road-name aliases.** Some roads appear under two names, so one place can become two
  sites. EB ranks 38 and 40 ("NE Extension Penn Tpke N" and "I-476 N", 140 m apart near Quakertown)
  are one place: the Northeast Extension is I-476. Merged, it would rank about 8th, so the top 50
  holds 49 distinct places. EB rank 8 ("The Officers O'Hanlon and Lorenzo Memorial Hwy") is I-95
  in north-east Philadelphia under a memorial name; the feed switched to "I-95 N" in 2019, which
  is why it is flagged. About 150 pairs of stretch sites show this pattern, mostly Turnpike names.
  We did not add these aliases, because it changes every number; it is the first data fix to make.
* **Feed changes.** Severity coding and coordinates differ by source. Before spending money, check
  each top-50 site's yearly series (the site sheets show it) and the `unstable_reporting` flag.
* **Severity is delay, not injury.** Its weighting drives our ranking's gain (section 4), partly
  because it marks freeway sites. With police injury data we would weight by crash cost instead.
* The dataset covers accidents reported by traffic feeds, not police crash records.

## Data source and tools
* Data: *US Accidents (2016–2023)*, Sobhan Moosavi, Kaggle (`sobhanmoosavi/us-accidents`),
  CC BY-NC-SA 4.0. No other data used.
* Python: pandas, numpy, scikit-learn (BallTree for distances), statsmodels (Poisson / NB),
  scipy, matplotlib, folium.
* AI assistant: Claude (Anthropic) helped write and comment the code (`src/`, `run_all.py`), the
  documents (this README, `WALKTHROUGH.md`, `DESIGN_india_chainage.md`) and the slide deck. I chose
  the approach, reviewed every step and can explain every line (see `WALKTHROUGH.md`).
