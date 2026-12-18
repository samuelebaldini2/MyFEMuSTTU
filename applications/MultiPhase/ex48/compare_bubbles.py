"""Validate complete ex48 benchmark histories and compare each correction against off."""

import argparse
import csv
import math
from statistics import mean

CASES = ("rb1", "rb2")
STEPS = 300
DT = .01


def read_history(name):
    with open(name, newline="") as stream:
        rows = [{key: float(value) for key, value in row.items()}
                for row in csv.DictReader(stream)]
    if len(rows) != STEPS + 1:
        raise ValueError(f"{name} needs step 0 through {STEPS}, got {len(rows)} rows")
    for step, row in enumerate(rows):
        # Pre-simplification CSVs stored the target as area_cons.
        if "area_target" not in row:
            row["area_target"] = row["area_cons"]
        if "area_cons" in row:
            row.setdefault("local_rollback", 0.)
            if (row["local_rollback"] not in (0., 1.)
                    or (row["local_rollback"] and not name.endswith("_guarded.csv"))):
                raise ValueError(f"Unexpected rollback in {name} at step {step}")
            if row["color_min"] < -1e-10 or row["color_max"] > 1.+1e-10:
                raise ValueError(f"Unbounded fraction in {name} at step {step}")
            row["cons_drift"] = row["area_cons"] - row["area_initial"]
        elif row["area_target"] != row["area_initial"]:
            raise ValueError(f"Initial area target changed in {name} at step {step}")
        if not all(math.isfinite(x) for x in row.values()):
            raise ValueError(f"{name} contains nonfinite values at step {step}")
        if (row["step"] != step or abs(row["time"] - step*DT) > 1e-12
                or abs(row["velocity_time"] - max(0, step-.5)*DT) > 1e-12):
            raise ValueError(f"Incorrect time grid in {name} at step {step}")
        if abs(row["area_initial"] - math.pi/16) > 1e-10:
            raise ValueError(f"Incorrect initial bubble in {name}")
        if abs(row["area_final"] - row["area_initial"] - row["area_drift"]) > 1e-14:
            raise ValueError(f"Inconsistent area drift in {name} at step {step}")
        if name.endswith("_off.csv") and row["area_final"] != row["area_predictor"]:
            raise ValueError(f"Correction in disabled run {name} at step {step}")
        if abs(row["total_area"] - 2.) > 1e-12 or abs(row["planar_area"] + row["outer_area"] - 2.) > 1e-12:
            raise ValueError(f"Inconsistent planar areas in {name} at step {step}")
        if row["perimeter"] <= 0. or row["planar_area"] <= 0.:
            raise ValueError(f"Invalid geometry in {name} at step {step}")
        circularity = 2*math.sqrt(math.pi*row["planar_area"])/row["perimeter"]
        if abs(circularity - row["circularity"]) > 1e-12:
            raise ValueError(f"Inconsistent circularity in {name} at step {step}")
        row["area_relative"] = row["area_drift"]/row["area_initial"]
        row["area_defect"] = row["area_final"] - row["area_target"]
        if name.endswith(("_global.csv", "_weighted.csv")) and abs(row["area_defect"]) > 1e-12:
            raise ValueError(f"Global area tolerance exceeded in {name} at step {step}")
        density = 100 if name.startswith("rb1") else 1
        row["mass_bubble"] = density*row["area_final"]
        row["mass_drift"] = density*row["area_drift"]
    return rows


def summarize(rows, enabled):
    steps = rows[1:]
    end = rows[-1]
    result = {}
    for key in ("center_x", "center_y", "mean_u", "mean_v", "perimeter", "circularity",
                "planar_area", "outer_area", "total_area", "area_final", "mass_bubble",
                "area_drift", "area_relative", "area_target", "area_cons", "area_defect", "mass_drift", "l1_after", "max_after"):
        if key in end:
            result["final_" + key] = end[key]
    for key in ("area_drift", "area_relative", "cons_drift", "area_defect", "mass_drift", "mean_u",
                "max_after", "l1_after", "max_before", "l1_before", "max_q", "shift"):
        if key in end:
            result["peak_abs_" + key] = max(abs(r[key]) for r in steps)
    for label, fn in (("loss", min), ("gain", max)):
        extreme = fn(rows, key=lambda r: r["area_drift"])
        result["peak_area_" + label] = abs(extreme["area_drift"])
        result["time_peak_area_" + label] = extreme["time"]
    result["peak_x_offset"] = max(abs(r["center_x"] - .5) for r in steps)
    trough = min(rows, key=lambda r: r["circularity"])
    result["minimum_circularity"] = trough["circularity"]
    result["time_minimum_circularity"] = trough["time"]
    result["maximum_perimeter"] = max(r["perimeter"] for r in rows)
    # Explicit time windows allow a second maximum to be compared in RB2.
    for label, selection in (("peak", steps),
                             ("first_half_max", [r for r in steps if r["velocity_time"] < 1.5]),
                             ("second_half_max", [r for r in steps if r["velocity_time"] >= 1.5])):
        peak = max(selection, key=lambda r: r["mean_v"])
        result[label + "_rise_speed"] = peak["mean_v"]
        result[label + "_velocity_time"] = peak["velocity_time"]
    result["total_closure_trials"] = sum(r["closure_steps"] for r in steps)
    result["steps_with_closure"] = sum(r["closure_steps"] > 0 for r in steps)
    result["steps_meeting_area_tolerance"] = sum(abs(r["area_defect"]) <= 1e-12 for r in steps)
    if "area_cons" in end:
        result["min_color"] = min(r["color_min"] for r in steps)
        result["max_color"] = max(r["color_max"] for r in steps)
        result["max_color_substeps"] = max(r["substeps"] for r in steps)
        result["mean_iterations"] = mean(r["iterations"] for r in steps)
        result["max_iterations"] = max(r["iterations"] for r in steps)
        result["total_backtracks"] = sum(r["backtracks"] for r in steps)
        result["steps_rolled_back"] = sum(r["local_rollback"] for r in steps)
        result["steps_meeting_local_tolerance"] = sum(r["max_after"] <= 1e-8 for r in steps)
        if enabled and any(bool(r["local_converged"]) != (r["max_after"] <= 1e-8) for r in steps):
            raise ValueError("Inconsistent local convergence flag")
    for key in ("step_seconds", "flow_seconds", "seconds"):
        result["sum_" + key] = sum(r[key] for r in steps)
    return result


def write_table(name, rows):
    with open(name, "w", newline="") as stream:
        columns = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def weighted_summary(case, history):
    with open(f"{case}_balance_weighted.csv", newline="") as stream:
        rows = [{k: v if k == "stage" else float(v) for k, v in row.items()}
                for row in csv.DictReader(stream)]
    data = {"advection": [], "reinit": []}
    index = 0
    start = history[0]["area_initial"]
    for step in range(1, STEPS+1):
        for stage in (["reinit", "advection"] if step % 30 == 0 else ["advection"]):
            if index >= len(rows):
                raise ValueError(f"{case} missing {stage} at step {step}")
            r = rows[index]
            index += 1
            if (r["step"] != step or r["stage"] != stage or
                    abs(r["time"] - DT*(step - (stage == "reinit"))) > 1e-12 or
                    not all(math.isfinite(v) for k, v in r.items() if k != "stage")):
                raise ValueError(f"{case} invalid balance record at step {step}")
            if (abs(start-r["area_start"]) > 1e-12 or
                    abs(r["area_transport"]-r["area_start"]) > 1e-12 or
                    abs(r["area_accepted"]-history[0]["area_initial"]) > 1e-12 or
                    (stage == "advection" and
                     (r["area_accepted"] != history[step]["area_final"] or
                      r["area_raw"] != history[step]["area_predictor"]))):
                raise ValueError(f"{case} broken patch balance at step {step}")
            start = r["area_accepted"]
            data[stage].append(r)
    if index != len(rows):
        raise ValueError(f"{case} extra balance rows")
    for stage, group in data.items():
        out = dict(case=case, stage=stage, count=len(group),
                   closure_trials=sum(r["closure_steps"] for r in group),
                   peak_transport_drift=max(abs(r["area_transport"]-r["area_start"]) for r in group),
                   peak_accepted_drift=max(abs(r["area_accepted"]-history[0]["area_initial"]) for r in group),
                   signed_raw_defect_sum=sum(r["area_start"]-r["area_raw"] for r in group),
                   absolute_raw_defect_sum=sum(abs(r["area_start"]-r["area_raw"]) for r in group))
        for key in ("l1_before", "l1_after", "l1_scalar", "two_slab_l1", "outside_capacity"):
            if key in group[0]:
                out["sum_" + key] = sum(r[key] for r in group)
        for key in ("max_before", "max_after", "max_scalar", "max_q", "outside_capacity"):
            if key in group[0]:
                out["peak_" + key] = max(r[key] for r in group)
        if "l1_scalar" in group[0]:
            out["better_than_scalar"] = sum(r["l1_after"] < r["l1_scalar"] for r in group)
        yield out


def differences_for(case, runs, mode, reference):
    for key in runs[reference][0]:
        if key not in runs[mode][0] or key in ("time", "step", "velocity_time", "local_converged"):
            continue
        delta = [a[key]-b[key] for a, b in zip(runs[mode], runs[reference])]
        i = max(range(len(delta)), key=lambda j: abs(delta[j]))
        when = "velocity_time" if key in ("mean_u", "mean_v") else "time"
        yield dict(case=case, correction=mode, metric=key,
                   **{"final_" + reference: runs[reference][-1][key]},
                   final_corrected=runs[mode][-1][key],
                   **{"final_corrected_minus_" + reference: delta[-1]},
                   max_abs_delta=abs(delta[i]), step_max_abs_delta=i,
                   time_max_abs_delta=runs[mode][i][when],
                   rms_delta=math.sqrt(mean(d*d for d in delta[1:])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", choices=("on", "global", "guarded", "weighted"), nargs="+", default=["global"],
                        help="corrected histories to compare with off")
    modes = list(dict.fromkeys(parser.parse_args().modes))
    summary, differences, histories = [], [], []
    balances, against_global = [], []
    for case in CASES:
        runs = {}
        for mode in ["off"] + modes:
            rows = read_history(f"{case}_mass_{mode}.csv")
            runs[mode] = rows
            histories.extend(dict(case=case, correction=mode, **r) for r in rows)
            summary.append(dict(case=case, correction=mode, **summarize(rows, mode != "off")))
        for mode in modes:
            differences.extend(differences_for(case, runs, mode, "off"))
        if "weighted" in modes:
            balances.extend(weighted_summary(case, runs["weighted"]))
            if "global" in modes:
                against_global.extend(differences_for(case, runs, "weighted", "global"))
    if balances:
        write_table("rb_balance_summary.csv", balances)
    if against_global:
        write_table("rb_weighted_vs_global.csv", against_global)
    write_table("rb_summary.csv", summary)
    write_table("rb_differences.csv", differences)
    write_table("rb_timeseries.csv", histories)
    for r in summary:
        print(f"{r['case']} {r['correction']:>3}   peak |area drift| {r['peak_abs_area_drift']:.5e}"
              f"   y(3) {r['final_center_y']:.6f}   max V {r['peak_rise_speed']:.6f}"
              f"   min circularity {r['minimum_circularity']:.6f}"
              f"   area tolerance {r['steps_meeting_area_tolerance']}/{STEPS}")


if __name__ == "__main__":
    main()
