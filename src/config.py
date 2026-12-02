"""
config.py - every tunable number in the project lives here, so you can
explain (and change) each choice in one place.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent      # project folder
DATA_DIR = ROOT / "data"                           # small filtered data
OUT_DIR = ROOT / "outputs"                         # maps, tables, sheets
RAW_ZIP = DATA_DIR / "us-accidents.zip"            # Kaggle download (deleted after filtering)
STATE_FILE = DATA_DIR / "accidents_state.parquet"  # the only data file we keep
SITES_FILE = DATA_DIR / "sites.parquet"            # one row per site
ACC_SITES_FILE = DATA_DIR / "accidents_with_sites.parquet"

# ---------------------------------------------------------------- scope
# ASSUMPTION: the panel had not assigned a state yet, so we use
# Pennsylvania: mid-sized, a mix of big-city grids (Philadelphia,
# Pittsburgh) and long rural interstates, and data in every year.
STATE = "PA"

TRAIN_YEARS = [2016, 2017, 2018, 2019]   # build sites + fit the model
TEST_YEARS = [2020, 2021]                # only used to check the ranking

# Columns we keep from the 46 in the raw file (smaller file, faster code).
KEEP_COLS = [
    "ID", "Source", "Severity", "Start_Time", "Start_Lat", "Start_Lng",
    "Description", "Street", "City", "County", "State",
    "Weather_Condition", "Sunrise_Sunset",
    "Junction", "Traffic_Signal", "Stop", "Crossing", "Give_Way",
    "Railway", "Roundabout", "Station", "Amenity",
]

# ---------------------------------------------------------------- sites
# Intersections: 250 ft (~76 m) is the usual "intersection-related"
# influence area in US crash practice (Highway Safety Manual).
INTERSECTION_RADIUS_M = 76
# Stretches: accidents on the same street within 250 m of a centre,
# so a stretch is at most ~500 m long - short enough that a redesign
# can target it, long enough to collect a few accidents.
SEGMENT_RADIUS_M = 250
# An accident is "intersection-related" if the record has any of these
# road features flagged nearby.
INTERSECTION_FLAGS = ["Junction", "Traffic_Signal", "Stop", "Crossing",
                      "Give_Way", "Roundabout"]

# ---------------------------------------------------------------- ranking
# Severity in this dataset (1-4) measures impact on TRAFFIC (delay),
# not injury. We still weight higher-impact events more, but gently.
SEVERITY_WEIGHTS = {1: 1.0, 2: 1.0, 3: 2.0, 4: 4.0}
# Shrink each site's average severity weight toward the state average
# as if we had this many extra "average" accidents (stops a site with
# one Severity-4 crash jumping to the top).
SEVERITY_PRIOR_N = 5

TOP_N = 50          # the authority can redesign 50 locations
RANDOM_SEED = 42
