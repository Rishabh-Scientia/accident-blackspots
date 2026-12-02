"""
Step 2 - turn single accidents into road LOCATIONS ("sites").

Two kinds of site, as in road-safety practice:
  * intersections: accidents whose record flags a junction, signal, stop,
    crossing, give-way or roundabout. Radius 76 m (250 ft).
  * stretches (segments): all other accidents, grouped per street,
    radius 250 m, so a stretch is at most about 500 m long.

How the grouping works ("leader" clustering, easy to explain):
  1. For every accident, count how many accidents lie within the radius.
  2. Take the busiest accident not yet used. It becomes a site centre,
     and every unused accident within the radius joins that site.
  3. Repeat until every accident belongs to a site.
Unlike DBSCAN this can never "chain" a whole street into one giant
cluster: every site is a circle of fixed size, so all sites of one type
are comparable (this matters later, because we have no road lengths).

Sites are built from 2016-2019 accidents ONLY. Accidents of every year
are then assigned to the nearest existing site with one fixed rule, so
the 2020-2021 test never influences where the sites are.
"""
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

import config

EARTH_RADIUS_M = 6_371_000


def to_radians(df):
    """BallTree's haversine metric wants [lat, lon] in radians."""
    return np.radians(df[["Start_Lat", "Start_Lng"]].to_numpy())


def leader_clusters(coords_rad, radius_m):
    """Return the row positions of the site centres (see module doc)."""
    if len(coords_rad) == 0:
        return np.array([], dtype=int)
    tree = BallTree(coords_rad, metric="haversine")
    r = radius_m / EARTH_RADIUS_M                        # metres -> radians
    neighbours = tree.query_radius(coords_rad, r=r)      # list of index arrays
    density = np.array([len(n) for n in neighbours])
    used = np.zeros(len(coords_rad), dtype=bool)
    centres = []
    for i in np.argsort(-density, kind="stable"):       # busiest first
        if used[i]:
            continue
        centres.append(i)
        used[neighbours[i]] = True                      # claim its neighbours
    return np.array(centres)


# The data feeds name the same freeway differently in different years
# (e.g. 'Schuylkill Expy' until 2019, 'I-76' from 2020). Without this
# table, a stretch would look like it went from 80 accidents to 0.
# Found by inspecting sites whose counts dropped to zero; all are
# well-known Pennsylvania road names.
# Known gaps, NOT fixed (README > Limitations): 'NE Extension Penn Tpke'
# is I-476 (it splits one place into EB ranks 38 and 40), 'The Officers
# O'Hanlon and Lorenzo Memorial Hwy' is I-95 in Philadelphia (EB rank 8),
# and 'Pennsylvania Tpke' is I-76 or I-276 depending on location, so it
# would need a location rule rather than one alias.
ROAD_ALIASES = {
    "SCHUYLKILL EXPY": "I-76",
    "DELAWARE EXPY": "I-95",
    "VINE ST EXPY": "I-676",
    "VINE STREET EXPY": "I-676",
    "POTTSTOWN EXPY": "US-422",
    "FORT WASHINGTON EXPY": "PA-309",
    "HARRISBURG EXPY": "I-83",
    "PENN LINCOLN PKWY": "I-376",
    "PARKWAY EAST": "I-376",
    "PARKWAY WEST": "I-376",
    "BLUE ROUTE": "I-476",
    "US 202 PKWY": "US-202",
}


def normalise_street(s):
    """'I-76 E', ' i-76' and 'Schuylkill Expy W' are the same road."""
    s = s.fillna("UNKNOWN").str.upper().str.strip()
    s = s.str.replace(r"\s+", " ", regex=True)
    s = s.str.replace(r"\s+(N|S|E|W|NB|SB|EB|WB)$", "", regex=True)   # direction
    s = s.str.replace(r"^(US|PA|SR|I) (\d)", r"\1-\2", regex=True)   # 'US 30' -> 'US-30'
    return s.replace(ROAD_ALIASES)


def road_class(street):
    """Rough road hierarchy from the street name - our stand-in for
    traffic volume, which the dataset does not have."""
    s = street.upper()
    if s.startswith("I-") or "INTERSTATE" in s:
        return "interstate"
    if "TPKE" in s or "TURNPIKE" in s:
        return "interstate"            # PA Turnpike is a tolled freeway
    if s.startswith("US-") or s.startswith("US "):
        return "us_route"
    if s.startswith("PA-") or s.startswith("SR-") or "STATE ROUTE" in s:
        return "state_route"
    if any(k in s for k in ["HWY", "HIGHWAY", "PIKE", "EXPY", "PKWY", "BYPASS"]):
        return "major_local"
    return "local"


def build_sites(acc):
    """Create site centres from the training years."""
    train = acc[acc["Year"].isin(config.TRAIN_YEARS)].copy()
    is_int = train[config.INTERSECTION_FLAGS].any(axis=1)

    # --- intersections: one clustering for the whole state
    ints = train[is_int].reset_index(drop=True)
    c = leader_clusters(to_radians(ints), config.INTERSECTION_RADIUS_M)
    int_sites = ints.loc[c, ["Start_Lat", "Start_Lng", "Street", "street_norm"]]
    int_sites["site_type"] = "intersection"

    # --- stretches: cluster separately on each street, so two parallel
    #     roads 100 m apart never merge into one site
    seg_parts = []
    for street, g in train[~is_int].groupby("street_norm"):
        g = g.reset_index(drop=True)
        c = leader_clusters(to_radians(g), config.SEGMENT_RADIUS_M)
        seg_parts.append(g.loc[c, ["Start_Lat", "Start_Lng", "Street", "street_norm"]])
    seg_sites = pd.concat(seg_parts)
    seg_sites["site_type"] = "segment"

    sites = pd.concat([int_sites, seg_sites], ignore_index=True)
    sites = sites.rename(columns={"Start_Lat": "lat", "Start_Lng": "lng"})
    sites.insert(0, "site_id", [f"S{i:06d}" for i in range(len(sites))])
    return sites


def assign_accidents(acc, sites):
    """One fixed rule for every accident of every year:
       1. within 76 m of an intersection centre -> that intersection
          (the 250 ft rule; works even if the record's flags are missing,
          which matters because flag rates differ between data sources)
       2. else within 250 m of a stretch centre on the same street -> it
       3. else unmatched (a location with no accident in 2016-2019)."""
    acc = acc.copy()
    acc["site_id"] = pd.NA
    xy = to_radians(acc)

    # rule 1: nearest intersection centre
    isites = sites[sites["site_type"] == "intersection"].reset_index(drop=True)
    tree = BallTree(np.radians(isites[["lat", "lng"]].to_numpy()), metric="haversine")
    dist, idx = tree.query(xy, k=1)
    near = dist[:, 0] * EARTH_RADIUS_M <= config.INTERSECTION_RADIUS_M
    acc.loc[near, "site_id"] = isites["site_id"].to_numpy()[idx[near, 0]]

    # rule 2: nearest stretch centre on the same street
    ssites = sites[sites["site_type"] == "segment"]
    todo = acc["site_id"].isna()
    for street, g in acc[todo].groupby("street_norm"):
        s = ssites[ssites["street_norm"] == street]
        if s.empty:
            continue
        t = BallTree(np.radians(s[["lat", "lng"]].to_numpy()), metric="haversine")
        d, j = t.query(to_radians(g), k=1)
        ok = d[:, 0] * EARTH_RADIUS_M <= config.SEGMENT_RADIUS_M
        acc.loc[g.index[ok], "site_id"] = s["site_id"].to_numpy()[j[ok, 0]]
    return acc


def site_features(sites, acc):
    """Describe each site using its 2016-2019 accidents only."""
    train = acc[acc["Year"].isin(config.TRAIN_YEARS) & acc["site_id"].notna()]
    g = train.groupby("site_id")
    feats = pd.DataFrame({
        # share of the site's accidents that mention each feature
        "signal": g["Traffic_Signal"].mean(),
        "stop": g["Stop"].mean(),
        "crossing": g["Crossing"].mean(),
        "junction": g["Junction"].mean(),
        "railway": g["Railway"].max().astype(float),
        # most common county / city / road class at the site
        "county": g["County"].agg(lambda s: s.mode().iat[0]),
        "city": g["City"].agg(lambda s: s.mode().iat[0] if s.notna().any() else ""),
        "road_class": g["road_class"].agg(lambda s: s.mode().iat[0]),
    })
    return sites.merge(feats, left_on="site_id", right_index=True, how="left")


def run():
    acc = pd.read_parquet(config.STATE_FILE)
    acc["street_norm"] = normalise_street(acc["Street"])
    acc["road_class"] = acc["street_norm"].map(road_class)

    sites = build_sites(acc)
    acc = assign_accidents(acc, sites)
    sites = site_features(sites, acc)

    # yearly counts per site (one column per year) - used by later steps
    counts = (acc.dropna(subset=["site_id"])
                 .groupby(["site_id", "Year"]).size().unstack(fill_value=0))
    counts.columns = [f"n_{y}" for y in counts.columns]
    sites = sites.merge(counts, left_on="site_id", right_index=True, how="left")
    sites = sites.fillna({c: 0 for c in counts.columns})

    sites.to_parquet(config.SITES_FILE, index=False)
    acc.to_parquet(config.ACC_SITES_FILE, index=False)

    # quick summary for the console / README
    for yrs, name in [(config.TRAIN_YEARS, "train"), (config.TEST_YEARS, "test")]:
        a = acc[acc["Year"].isin(yrs)]
        print(f"{name}: {len(a):,} accidents, "
              f"{a['site_id'].notna().mean():.1%} matched to a site")
    print(sites["site_type"].value_counts().to_string())
    return sites, acc


if __name__ == "__main__":
    run()
