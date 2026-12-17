"""Check the first 100 default RB1 steps against the uncorrected run."""

import csv
import math
from collections import Counter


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
        require(abs(row["area_cons"] - math.pi/16) < 1e-11,
                f"Conservative area drift in {filename} at step {step}")
        if mode == "off":
            require(row["area_predictor"] == row["area_final"], "Disabled run changed Psi")
    require(rows[100]["center_y"] > rows[0]["center_y"], f"Bubble did not rise in {filename}")
    return rows[1:101]


def main():
    on, off = read_run("on"), read_run("off")
    for name, run in (("on", on), ("off", off)):
        drift = max(abs(row["area_final"] - row["area_initial"]) for row in run)
        residual = max(row["max_after"] for row in run)
        print(f"{name:>3}   peak area drift {drift:.4e}   peak local residual {residual:.4e}")
    counts = Counter(int(row["iterations"]) for row in on)
    print("Newton iterations and step counts", sorted(counts.items()))
    print("Steps using a scalar shift", sum(row["closure_steps"] > 0 for row in on))
    require(all(abs(row["area_final"] - row["area_cons"]) <= 1e-12 for row in on),
            "Global area tolerance exceeded")
    require(all(row["local_converged"] and row["max_after"] <= 1e-8 for row in on),
            "Local fraction tolerance exceeded")


if __name__ == "__main__":
    main()
