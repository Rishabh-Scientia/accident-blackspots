"""
Run the whole project, step by step. Takes about 5 minutes.

    python run_all.py

Each step can also be run alone, e.g.  python src/step3_expected_model.py
"""
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))   # so "import config" works
warnings.filterwarnings("ignore")                         # keep the console readable

import step1_load_state, step2_sites, step3_expected_model   # noqa: E402
import step4_eb_ranking, step5_validate, step6_outputs        # noqa: E402

STEPS = [
    ("1. Keep one state's accidents", step1_load_state.load_state),
    ("2. Group accidents into sites", step2_sites.run),
    ("3. Expected accidents: Poisson vs negative binomial", step3_expected_model.run),
    ("4. Empirical Bayes ranking", step4_eb_ranking.run),
    ("5. Test the ranking on later years", step5_validate.run),
    ("6. Maps, charts and site sheets", step6_outputs.run),
]

if __name__ == "__main__":
    for name, fn in STEPS:
        t = time.time()
        print(f"\n=== {name} ===")
        fn()
        print(f"--- done in {time.time() - t:.0f}s")
    print("\nAll outputs are in outputs/. Open outputs/map_top50.html in a browser.")
