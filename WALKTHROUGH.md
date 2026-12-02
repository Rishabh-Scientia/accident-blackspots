# Walkthrough: every step in plain language

This is my study guide for the project. For each step it covers **what** the code does, **why** I did it that way, and the
**questions an interviewer is likely to ask**, with answers. Numbers are from the Pennsylvania run.

---

## 0. The problem in one paragraph

A road authority can redesign 50 places. If it simply picks the 50 places with the most accidents
last year, it partly picks places that just had an **unlucky year**. Those places would have improved
anyway (that's **regression to the mean**, RTM), so the money looks well spent but was wasted. The fix is
to ask two questions about each site: *how many accidents does a typical site like this have?*
and *how many did this site have?* Then blend the two answers according to how much we trust each one. That
blend is **Empirical Bayes (EB)**. We rank by how far a site sits **above** what a typical site
like it would have (the "excess"), because that excess is what a redesign can remove.

**Q: Why not just rank by count?**
A: Counts mix three things: real danger, traffic volume and luck. A site with 10 accidents in one year
may have a long-run average of 4. The next year it drops back to about 4 on its own. If we fixed it, we'd
wrongly credit the fix. EB removes the luck part. Ranking by *excess* also removes the "it's just a busy
type of road" part (as far as our features allow).

**Q: What is regression to the mean, in one sentence?**
A: Extreme measurements tend to be followed by less extreme ones, because part of what made them extreme was chance.

---

## 1. Loading one state (`step1_load_state.py`)

**What:** reads the 3 GB CSV straight out of the zip, 500,000 rows at a time, and keeps only `State == "PA"` and 22
useful columns. It fixes the time format, saves a 17 MB parquet file and deletes the zip.

**Why this way:**
* Loading 7.7 M rows × 46 columns at once needs several GB of RAM. Chunking keeps memory small.
* Reading from inside the zip means no 3 GB unzipped copy on disk (the space requirement).
* Parquet is compressed and typed, so it loads in under a second afterwards.
* `format="mixed"` handles the two timestamp formats in the file (some have fractional seconds).

**Why Pennsylvania:** no state had been assigned, so I wrote down the assumption. It has about 300k
records, so it's big enough for stable models but small enough to run in minutes. It has dense city grids
(Philadelphia, Pittsburgh) and long rural interstates, so both site types appear.

**Q: What did you see in the data first?**
A: Three things that shaped everything else.
(1) **The feed changed.** 2016–19 is 87% "Source2", 2020–21 is 75% "Source1", and yearly totals jump from
about 20k to about 71k. (2) **Severity is coded differently per source.** Source2 gives many 3s, Source1 gives
many 4s. (3) **Severity means traffic delay, not injury.** I kept all three in mind for the test.

---

## 2. Sites (`step2_sites.py`)

**What:** turns accidents into locations.
* *Intersection* if the record flags junction / signal / stop / crossing / give-way / roundabout.
  Radius 76 m.
* *Stretch* for everything else, grouped **per street**, radius 250 m.
* Clustering method ("leader"): count neighbours within the radius for every accident. Take the busiest
  unused accident as a centre, and give it all unused accidents within the radius. Repeat.
* Sites are built from **2016–19 only**. Then *every* accident (all years) is assigned to a site by one
  rule: within 76 m of an intersection centre goes to that intersection. Otherwise, within 250 m of a stretch centre on the
  same street goes to that stretch. Otherwise it stays unmatched.

**Why these numbers:**
* 76 m = 250 ft, the distance the US Highway Safety Manual uses for "intersection-related" crashes.
* 250 m radius gives stretches of up to about 500 m. That's short enough to redesign as one project, and long
  enough to collect several accidents so the counts are not all 0/1.

**Why leader clustering and not DBSCAN or k-means:**
* DBSCAN "chains": along a busy freeway every accident has a neighbour, so the whole road becomes one
  cluster. k-means needs the number of clusters in advance and makes clusters of very different sizes.
* Leader clustering makes every site a circle of the **same size**. Since we have no road lengths,
  equal-size sites are what make counts comparable between sites.
* Centres are always more than one radius apart. Two circles can still overlap a little, but each
  accident goes to one nearest centre, so no accident is counted twice.

**Why per street for stretches:** two roads 100 m apart (a freeway and its service road) are
different problems. Without the street rule they would merge.

**Why the street alias table:** I found sites going from 79 accidents to 0 overnight. The feed
renamed "Schuylkill Expy" to "I-76" in 2020. The alias table maps a handful of well-known old names to
route numbers. I found them by looking at sites whose counts collapsed. That's data cleaning, not tuning.
The table is not complete. "NE Extension Penn Tpke" is I-476, so EB ranks 38 and 40 are one place near
Quakertown (merged, it would rank about 8th). Rank 8, "The Officers O'Hanlon and Lorenzo Memorial Hwy", is
I-95 in north-east Philadelphia. I left these as they are and wrote them in the README Limitations,
because adding them changes every number.

**Q: Why assign accidents to the nearest centre again after clustering?**
A: So that one rule applies to all years. If test-year accidents were placed by a different rule
(or by flags, which changed between feeds: signal flags fell from 27.5% to 16.5% of accidents), the test would compare
apples with oranges.

**Q: Only 56% of 2020–21 accidents match a site. Isn't that a problem?**
A: It's expected and I report it. Some are genuinely new locations, and many are the new feed placing
points differently. It affects all ranking methods equally, because they share the same sites.

**Q: What would you do with more time?**
A: Snap accidents to an OpenStreetMap road network. Then I'd have real intersections, real segment
lengths, and sites with zero accidents.

---

## 3. Expected accidents (`step3_expected_model.py`)

**What:** a regression of each site's 2016–19 accident total on its features:
intersection or not, road class (interstate / US route / state route / major local / local),
share of accidents near a signal / stop / crossing / junction, railway, and the 10 biggest counties.
In road-safety language this is a **safety performance function (SPF)**.

**No traffic volume, so how is it handled?** I said explicitly what the proxies are. Road class is the strongest
volume proxy: interstate sites expect about 3× more accidents than local roads. County captures urban
vs rural, and also how well the feed covers that county. The honest consequence: "expected" means "expected
for this *kind* of site in this county", so a very busy site can show excess just because it is busier
than its peers. I list this as the top limitation.

**Poisson vs negative binomial:**
* Poisson assumes variance = mean. The Pearson dispersion of the Poisson fit is **10.2**. It should be
  about 1, so the counts are about 10 times more variable than Poisson allows.
* NB adds alpha: `variance = mu + alpha·mu²`. Fitted **alpha = 0.67**. Log-likelihood improves from −90,068
  to −56,878 (AIC 180k → 114k). The likelihood-ratio test gives p < 0.001.
* `model_fit.png` compares the number of sites with 1, 2, … 11+ accidents: observed vs predicted. Poisson
  predicts far too few very quiet and very busy sites.

**Why the over-dispersion makes sense:** sites of the "same kind" still differ in traffic, geometry and
enforcement, which we cannot see. That extra between-site variation is exactly what alpha measures, and
**it is the number EB needs** in the next step.

**The truncation issue (good interview point):** every site has at least 1 accident, because sites are made
from accidents. The textbook model for that is a zero-truncated NB, so I tried it. Its alpha ran off to more than 1,000 and didn't
converge. There are many more one-accident sites (56%) than any NB can produce, so the "population of all
road locations" can't be recovered from accident points alone. I fell back to the ordinary NB and
documented why. Effect: expected values are a bit too high, so excess is a bit too *small*.
The error is on the safe side.

**Q: Why log link / exponential?** Counts must be positive, and effects multiply. A signal or an
interstate scales the rate, it doesn't add a fixed number. `exp(coef)` is the "rate ratio" I report.

**Q: Some coefficients look odd: "stop" has rate ratio 0.4. Why?** These are *shares of a site's accidents*
with that flag, not road inventory. Busy freeway sites rarely have stop signs, so "stop" partly
identifies quiet local junctions. I don't read these causally. The SPF is only there to predict a baseline.

---

## 4. Empirical Bayes ranking (`step4_eb_ranking.py`)

**Formula:**
`w = 1 / (1 + alpha × expected)`
`EB = w × expected + (1 − w) × observed`
`excess = EB − expected`

**Intuition for w:** if similar sites vary little (small alpha), or the site expects few accidents,
then w is large and an unusual count is mostly treated as luck. If the site expects many accidents, its own
count is informative and w is small. Example (site #1): expected 10.2 over 4 years, alpha 0.67, so
w ≈ 0.13. EB = 0.13 × 10.2 + 0.87 × 254 ≈ 223 (55.8 per year). With 254 accidents, luck can't explain it.

**Where EB is a theorem, not a trick:** if the true rate of a site is Gamma-distributed around the SPF
mean (which is exactly what an NB model means) and counts are Poisson given the rate, then the expected
true rate given the count is exactly this weighted average (the Gamma–Poisson posterior mean).

**Severity weighting:** Severity 3 counts 2×, severity 4 counts 4×. Each site's average weight is
shrunk toward the state average as if it had 5 extra "average" accidents. Otherwise a quiet site with one
severity-4 event would jump to the top, which is the RTM problem again, this time for severity.
`weighted_excess = excess per year × (site severity factor / state average)`. I kept the weights
**gentle** because severity here is traffic delay, not injury, and its coding changed between feeds.

**Stability flag:** if a site's busiest training year has at least 8 accidents and is more than 6 times its quietest
year (e.g. 0, 0, 2, 48), I flag `unstable_reporting`. EB assumes counts come from one steady process. Such
jumps are almost always feed changes. I flag these sites rather than delete them: a human should check them.

**Q: Why rank by excess rather than by EB total?** EB total answers "where will most accidents
happen?", and that's mostly the busiest roads. Excess answers "where are there more accidents than this kind
of road should have?". That's where design is likely at fault and a redesign can help. The backtest
can't separate the two: EB excess without severity (2,274) scores the same as EB total (2,286). What lifts
our list is the severity weighting (section 5).

**Q: Results?** Top 3: I-376 E interchange in Pittsburgh, Schuylkill Expressway (I-76 W) near
Conshohocken, and an I-95 S interchange in Philadelphia. 39 of the EB top 50 are also in the raw-count top 50.
For very high counts EB agrees with the count. The differences are at the margin.

---

## 5. Prove it (`step5_validate.py`)

**Required test:** rank with 2016–19, then count each list's accidents in 2020–21.

| Top 50 list | Backtest, 2018–19 accidents | Required test, 2020–21 accidents |
|---|---|---|
| EB excess × severity (ours) | 2,591 | 2,526 |
| Raw count, all ranking years | 2,292 | 2,520 |
| Raw count, last year only | 2,471 | 3,230 |
| Ablation: EB excess, no severity | 2,274 | 2,543 |
| Ablation: raw count × severity | 2,619 | 2,547 |

**How I read it honestly:** on 2020–21 our list ties the multi-year count and *loses* to "last year
only". That looks like the opposite of the theory, so I dug in:
* 32 of the "2019 only" top 50 carry the unstable-reporting flag. Typically they had about 3 accidents a
  year in 2016–18, then 30 or more in 2019 (only 8 went from 5 or fewer to 40+). These are roads that came
  into feed coverage or were renamed. "Last year" wins mainly because it follows the **feed**.
* So I added a **same-feed backtest**: rank with 2016–17, test on 2018–19 (84% and 91% Source2). There
  our list wins: **2,591 vs 2,292** (multi-year count) and **2,471** (last-year count). It also wins at top 20
  and top 100.
* **Then I checked which part of the ranking wins (ablation).** Without severity weights, EB excess scores
  2,274, the same as the raw count. The raw count times the same severity factor scores 2,619. So the gain
  comes from the **severity weighting, not from EB**. The top sites have 68 to 254 accidents, so EB puts
  70–95% of its weight on their own count and barely reorders them. Severity 3 mostly marks freeway
  incidents (74% of interstate accidents are severity 3–4, 12% on local roads), and freeway sites keep
  their counts more steadily.
* EB's own value shows in the per-site estimate: across all sites it predicts 2020–21 better than the raw
  count (Spearman 0.485 vs 0.463; error on the busiest 1% of sites 9.4 vs 11.4, 18% less).
* Dropping flagged unstable sites lifts our list to 2,616 on 2020–21, but the same filter lifts the raw
  count to 2,724. So the flag is a data check, not a ranking gain.

**Q: So does your method work or not?** Partly, and I can say which part. Our ranking wins the
stable-feed backtest by 13%, but the ablation shows the severity weighting does that. EB alone ties the
raw count, because the top sites have so many accidents that EB trusts their own counts. EB's value
shows in the per-site estimate: 18% less error on the busiest 1% of sites in 2020–21. When the feed
changes (2020), any method that uses older years is penalised, and the right response is to fix the
data (aliases, stability flags, same-source checks). I report all of it rather than only the flattering part.

**Q: How did you handle the change in sources and coverage?** (1) Same sites for all lists, so
coverage changes hit them equally. (2) Re-ran the test counting only Source2 accidents. (3) Same-feed
backtest. (4) Flagged unstable sites. (5) Reported the share of test accidents that match a site, per year.

**Q: Isn't the backtest leaking, since sites were built from 2016–19?** Slightly: site *locations*,
site *features* (signal share, county, road class) and the *severity factor* use 2018–19 accidents too.
It's the same for every list compared, and the counts and the model used to rank are refit on 2016–17
only. I measured the biggest part: a severity factor from 2016–17 alone gives 2,583 instead of 2,591.

---

## 6. Outputs (`step6_outputs.py`)

* `map_top50.html`: interactive map. Click a dot for its numbers. Orange rings are sites only the raw
  count would pick.
* `map_top50.png`, `sites_example_philadelphia.png`, `model_fit.png`, `validation_chart.png`
* `site_sheet_1..3.pdf`: one page per top site: key numbers, yearly counts (test years in grey),
  severity, local map with the site radius, hour of day, weather, and **what to check on site**. These are
  prompts from the data (night share, wet-weather share, peak hours), not conclusions. The data can't
  see the road.

---

## 7. Design: Indian highway with chainage (see `DESIGN_india_chainage.md`)

Short version: no clustering is needed, because I'd cut the road into fixed 500 m chainage segments with junctions as
separate sites. I'd clean chainage first (rounding to whole km, realignments). Toll-plaza AADT gives real volume per toll
section, which goes into the SPF as `log(AADT)`. Segment length becomes a known offset. Zero-accident segments exist, so there's no
truncation. Indian severity (fatal / grievous / minor) is a real injury scale, so I'd use cost-based weights. Output is a
strip chart along the chainage.

---

## 8. More likely questions

**Q: What would you change first with more time?** Add AADT (PennDOT publishes it) and snap to an
OSM road network. Those two fix the biggest weaknesses: volume and the site universe.

**Q: How confident are you in the top 3?** Very. They have 200+ accidents in 4 years against an expected
9–23, so no plausible model change moves them out of the top 10. The ranks around 40–60 are less certain.
An engineer should review the top ~70 rather than trusting a hard cut-off at 50.

**Q: Why not machine learning (XGBoost etc.) for the expected counts?** It could fit better, but the NB gives
me alpha, which EB needs, and coefficients I can explain to an engineer. For 26k sites with about 20
features, a GLM is the standard and the right tool.

**Q: What is AIC?** 2 × parameters − 2 × log-likelihood. Lower is better. It penalises extra parameters,
and the NB's one extra parameter (alpha) is worth far more than it costs.

**Q: Why 50 and not a budget?** The brief says 50 sites. With costs per redesign I'd rank by excess
per rupee/dollar (expected accidents saved per unit cost) instead.

**Q: 39 of your 50 sites are also in the raw-count top 50. Is EB doing anything?** Not much at the very
top, and I measured it: without severity weights, EB ties the raw count. With 68 to 254 accidents per site,
luck is a small part of the count, so EB rightly trusts it. EB matters for sites with few accidents and for
the size of each site's estimate (18% less error on the busiest 1% of sites).

**Q: Why would severity weighting predict future accident counts?** Partly for the wrong reason, and I say
so. Severity here is traffic delay, so severity 3 mostly marks freeway incidents. Freeway sites are covered
more steadily by the feeds, so their counts hold up. It works as a ranking signal, but it is not an injury
measure.

**Q: "Last year only" beat your 2-year count even in the backtest (2,471 vs 2,292). Doesn't that
contradict regression to the mean?** Coverage grew inside Source2 as well (84% to 91% of records).
Regression to the mean is still visible: the raw 2016–17 top 50 fell 23% in 2018–19, while all accidents
fell only 12%. Recent counts track coverage, which hides part of that effect.

**Q: Your NB also misses the one-accident sites.** Yes: 7,056 predicted against 14,591 observed. Sites are
built from accidents, so there are no zero sites and far too many ones. The zero-truncated NB is the
textbook fix and did not converge. With a road network (OpenStreetMap) I would have zero-accident sites.

**Q: Two of your top 50 are on top of each other near Quakertown.** Yes: "NE Extension Penn Tpke" is I-476,
and my alias table missed that name. Merged, it would rank about 8th. About 150 pairs of stretch sites
show this, mostly Turnpike names; cleaning them is the first data fix I would make.

**Q: What is rank 8?** An I-95 interchange in north-east Philadelphia, recorded mostly under its memorial
name in 2016–18. The feed switched to "I-95 N" in 2019, so the site shows 0 that year and is flagged. Its
road class came out as major local instead of interstate, so its expected count is too low.

**Q: Where did you use AI?** Claude helped draft and comment the code, the documents and the slide deck.
I chose the approach, checked every output and can explain each line, as this walkthrough shows.
