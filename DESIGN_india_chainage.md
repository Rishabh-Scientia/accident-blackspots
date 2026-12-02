# Task 5: An Indian state highway with chainage records and toll-plaza counts

**Situation.** Accidents are recorded by chainage (for example km 42+300), not GPS. Traffic is counted only at
toll plazas. What would I change in this pipeline?

## 1. Sites: cut the road by chainage instead of clustering GPS points
* The road is already one line, so I don't need clustering. I would split it into **fixed 500 m
  segments by chainage** (0+000–0+500, 0+500–1+000, …). That is the same size as my US stretches.
* **Junctions** become their own sites. I would take each junction's chainage from the highway's
  inventory or strip plan, and count every accident within **±100 m** of it as a junction accident. That is a
  little wider than the US 76 m, because chainage recorded by police is rounded.
* **Chainage errors** come first. FIRs often round to the nearest km or use the
  nearest milestone. I would check how often the recorded metres are exactly 000 or 500. If heaping is
  heavy, I would use **1 km segments** or spread each heaped accident over its neighbouring segments.
* **Realignments and bypasses** change chainage over the years. I would keep one reference table
  (old chainage to new chainage) per package or bypass, and convert every year into the current chainage
  before counting. This is the Indian version of my `Schuylkill Expy` to `I-76` alias problem.
* For mapping, I would convert chainage to coordinates once, by walking along the road centreline
  (from the DPR/as-built drawings or OpenStreetMap) and placing each km stone.

## 2. Traffic volume: from toll plazas to every segment
This is actually **better** than the US case, where I had no volume at all.
* Each toll plaza gives an AADT, split by vehicle class, for the stretch around it. I would assign each
  segment the AADT of the **toll section it belongs to** (between two plazas, or between a plaza and
  a major junction where traffic changes).
* Where big towns or junctions between plazas change the flow, I would adjust with a short
  manual count (7-day classified count at 2–3 points), or flag those segments as "volume uncertain".
* Toll counts miss exempt and local traffic (two-wheelers, tractors, local residents with passes).
  On state highways two-wheelers are often the largest victim group. So I would add a
  **village/settlement indicator** per segment as a proxy for local traffic and pedestrians.

## 3. The safety performance function
* `accidents per year ~ NB( exp(b0 + b1*log(AADT) + b2*log(length) + features) )`.
  `log(AADT)` replaces my proxies. Length becomes a known offset because segments are fixed by
  chainage. Useful features: carriageway type (2-lane / 4-lane divided), median openings per km,
  built-up area, curve, bridge/culvert, speed-limit zone.
* Keep **negative binomial** and test Poisson vs NB exactly as here. Indian data will be even more
  over-dispersed.
* Zero-accident segments now exist, because we have the whole road, not only accident points. That
  removes the truncation problem I had in the US data.

## 4. Empirical Bayes and severity
* Same EB formula. Severity is better in Indian records: **fatal / grievous / minor / damage
  only** is a real injury scale, unlike the US delay scale. I would weight with
  crash-cost ratios (for example the MoRTH or IRC accident cost values) instead of my gentle 1-1-2-4.
* Fatal accidents are rare per segment, so I would apply EB to all injury accidents and
  then weight by the segment's shrunk severity mix (as in this project), not apply EB to fatals alone.

## 5. Checking it and using it
* **Backtest** exactly as here: rank on years 1–3, test on years 4–5. Make sure the reporting
  practice (police stations, FIR format) didn't change between them. If it did, use the same-feed
  check.
* Split the road by **police station jurisdiction** and check that the accident rate per AADT
  doesn't jump at boundaries. Jumps there mean under-reporting, not safety.
* Output for the engineer: a **strip chart** along the chainage (EB excess per 500 m), with
  toll plazas, junctions and villages marked. This is the view road engineers in India already use,
  and it fits with how packages and contracts are defined.
* After a redesign, use the EB before/after method on the treated segments to measure the real
  effect, corrected for regression to the mean.
