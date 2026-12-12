
"""
Run a command while tracking energy consumption and estimated CO2 emissions
with CodeCarbon.
"""

import sys
import time
import subprocess
from codecarbon import EmissionsTracker


def main():
    if len(sys.argv) < 2:
        print("Usage: python src/run_with_carbon.py <command> [arguments...]")
        sys.exit(1)

    command = [sys.executable] + sys.argv[1:]

    tracker = EmissionsTracker(
        project_name="biodiversity_extraction",
        output_dir="data/carbon",
        output_file="emissions.csv",
        log_level="info",
    )

    start = time.perf_counter()
    tracker.start()

    try:
        print(f"Executing: {command}")
        result = subprocess.run(command, env=None)
    finally:
        emissions_kg = tracker.stop()
        elapsed = time.perf_counter() - start

        print("\n--- Runtime & Carbon Summary ---")
        print(f"Runtime: {elapsed:.2f} seconds")
        print(f"Runtime: {elapsed / 60:.2f} minutes")
        print(f"Runtime: {elapsed / 3600:.4f} hours")
        print(f"Estimated emissions: {emissions_kg:.6f} kg CO2eq")
        print("--------------------------------")

    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
