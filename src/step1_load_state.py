"""
Step 1 - keep only one state's accidents.

The raw Kaggle file is ~3 GB (7.7 M rows, all states). We read it
straight out of the zip in chunks of 500k rows, keep the rows of our
state and only the columns we need, and save a small parquet file.
Then the big zip is deleted so the project stays small on disk.
"""
import sys
import zipfile

import pandas as pd

import config


def load_state(zip_path=config.RAW_ZIP, state=config.STATE, delete_zip=True):
    if config.STATE_FILE.exists():
        print(f"{config.STATE_FILE.name} already exists - skipping step 1.")
        return pd.read_parquet(config.STATE_FILE)
    if not zip_path.exists():
        sys.exit(f"Missing {zip_path}. Download it first (see README).")

    parts = []
    with zipfile.ZipFile(zip_path) as zf:
        csv_name = zf.namelist()[0]                     # the single CSV inside
        with zf.open(csv_name) as fh:                   # stream, no unzip on disk
            reader = pd.read_csv(fh, usecols=config.KEEP_COLS,
                                 chunksize=500_000, low_memory=False)
            for i, chunk in enumerate(reader):
                parts.append(chunk[chunk["State"] == state])   # filter early
                print(f"  chunk {i + 1}: kept {len(parts[-1]):,} rows", end="\r")

    df = pd.concat(parts, ignore_index=True)

    # Times come in two formats (some have fractional seconds): "mixed"
    # parses both. Rows that still fail become NaT and are dropped.
    df["Start_Time"] = pd.to_datetime(df["Start_Time"], format="mixed",
                                      errors="coerce")
    df = df.dropna(subset=["Start_Time", "Start_Lat", "Start_Lng"])
    df["Year"] = df["Start_Time"].dt.year

    # Road-feature flags arrive as True/False; make sure they are bools.
    for col in ["Junction", "Traffic_Signal", "Stop", "Crossing", "Give_Way",
                "Railway", "Roundabout", "Station", "Amenity"]:
        df[col] = df[col].astype(bool)

    config.DATA_DIR.mkdir(exist_ok=True)
    df.to_parquet(config.STATE_FILE, index=False)
    print(f"\nSaved {len(df):,} {state} accidents to {config.STATE_FILE.name}")

    if delete_zip:
        zip_path.unlink()          # free ~650 MB; we never need it again
        print(f"Deleted {zip_path.name} to save space.")
    return df


if __name__ == "__main__":
    load_state()
