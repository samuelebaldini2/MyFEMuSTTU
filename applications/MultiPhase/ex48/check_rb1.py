"""Check the first 100 default RB1 steps against the uncorrected run."""

import csv
import math


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def read_run(mode):
    filename = f"mass_{mode}.csv"
    with open(filename, newline="") as stream:
        rows = [{key: float(value) for key, value in row.items()}
                for row in csv.DictReader(stream)]
    require(len(rows) >= 101, f"{filename} needs the initial state and at least 100 steps")
    for step, row in enumerate(rows[:101]):
        require(all(math.isfinite(x) for x in row.values()), f"Nonfinite value at step {step}")
        require(row["step"] == step and abs(row["time"] - step*.001) < 1e-12,
                f"Unexpected time in {filename} at step {step}")
        require(abs(row["area_target"] - math.pi/16) < 1e-11,
                f"Initial area target changed in {filename} at step {step}")
        if mode == "off":
            require(row["area_predictor"] == row["area_final"], "Disabled run changed Psi")
    require(rows[100]["center_y"] > rows[0]["center_y"], f"Bubble did not rise in {filename}")
    return rows[1:101]


def main():
    corrected, off = read_run("global"), read_run("off")
    for name, run in (("global", corrected), ("off", off)):
        drift = max(abs(row["area_drift"]) for row in run)
        print(f"{name:>6}   peak area drift {drift:.4e}")
        require(all("area_cons" not in row and "substeps" not in row for row in run),
                "Unexpected color transport")
    require(all(abs(row["area_final"] - row["area_initial"]) <= 1e-12 for row in corrected),
            "Global area tolerance exceeded")
    require(any(row["closure_steps"] for row in corrected), "No scalar correction exercised")


if __name__ == "__main__":
    main()
