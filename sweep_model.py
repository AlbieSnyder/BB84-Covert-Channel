"""
Sweeps the analytical model of the covert channel over settings too large or too
many to simulate: session-to-session QBER drift and key block size. Every number
here comes from formulas that validate_model.py has checked against SeQUeNCe.

Model (one session = one sifted key block of B bits, honest QBER e)
------------------------------------------------------------------
Trigger rate per announced position:     r = 1 / (2^k + k - 1)
Added QBER:                               delta = r * (1 - 2e) / 4

Session-to-session spread of the honest QBER, with each session's error level
drawn uniformly from e * (1 +/- j) (drift half-width j), plus sampling noise:

    sigma^2 = (e * j)^2 / 3  +  e * (1 - e) / B

Sessions a warden needs (5% significance, 80% power), taking the covert spread
equal to the honest one (the difference is far below a percent of sigma here):

    uninformed (two-sided, two-sample):   n = (z_0.975 + z_0.80)^2 * 2 sigma^2 / delta^2
    informed   (one-sided, known honest): n = (z_0.95  + z_0.80)^2 *   sigma^2 / delta^2

Covert capacity per block depends on which bases are announced:

    "all":      every pulse's basis is announced, so the trigger runs over all pulses
                sent. Pulses per sifted bit = 2 / Q (half the detections survive
                sifting), so  C_all = r * 2B / Q
    "detected": only detected pulses' bases are announced, so  C_detected = r * 2B

Q is the detection probability per pulse (the "gain") for a weak coherent source
over lossy fiber, the standard expression used in decoy-state analyses:

    Q = Y0 + 1 - exp(-mu * eta),   eta = eta_det * 10^(-alpha * L / 10)

Covert bits before the informed warden detects the channel = n_informed * C. Since C
is proportional to delta and n to 1 / delta^2, this grows like sqrt(n): the
square-root law of covert communication.

With the classical channel's delay set from the fiber length (as in sim_sequence.py),
SeQUeNCe's measured pulses per block agree with 2B / Q to within about 1%.

Usage
-----
    python sweep_model.py [--qber=0.033] [--distance=10] [--k=4-12]
        [--drifts=0,0.05,0.1,0.25,0.4] [--blocks=2048,10000,100000,1000000]
        [--ref-drift=0.25] [--ref-block=1000000] [--calibrate=<validation.csv>]

Physical parameters are the GYS benchmark (see sim_sequence.PRESETS). --calibrate
compares the model's spread sigma with the measured honest spread in an existing
validate_model.py run, as a check of the noise model.
"""
import sys
import os
import csv
import math
import datetime
import scipy.stats

# GYS benchmark, as in sim_sequence.PRESETS (repeated here so this script runs
# without SeQUeNCe installed)
GYS = {"attenuation_db_per_km": 0.21, "detector_efficiency": 0.045,
       "dark_count_per_pulse": 1.7e-6, "mean_photon_num": 0.48}

Z_UNINFORMED = scipy.stats.norm.ppf(0.975) + scipy.stats.norm.ppf(0.80)
Z_INFORMED = scipy.stats.norm.ppf(0.95) + scipy.stats.norm.ppf(0.80)


def trigger_rate(k):
    return 1.0 / (2**k + k - 1)


def gain(distance_km, p=GYS):
    eta = p["detector_efficiency"] * 10 ** (-p["attenuation_db_per_km"] * distance_km / 10)
    return p["dark_count_per_pulse"] + 1 - math.exp(-p["mean_photon_num"] * eta)


def sigma(e, drift, block):
    return math.sqrt((e * drift) ** 2 / 3 + e * (1 - e) / block)


def evaluate(k, e, drift, block, q):
    r = trigger_rate(k)
    delta = r * (1 - 2 * e) / 4
    s = sigma(e, drift, block)
    n_un = Z_UNINFORMED**2 * 2 * s**2 / delta**2
    n_inf = Z_INFORMED**2 * s**2 / delta**2
    cap_all = r * 2 * block / q
    cap_det = r * 2 * block
    return {"k": k, "qber": e, "drift": drift, "block": block, "r": r,
            "delta_pct": 100 * delta, "sigma_pct": 100 * s,
            "n_uninformed": n_un, "n_informed": n_inf,
            "capacity_all": cap_all, "capacity_detected": cap_det,
            "bits_before_detection_all": n_inf * cap_all,
            "bits_before_detection_detected": n_inf * cap_det}


def parse_list(text, cast):
    return [cast(x) for x in text.split(",")]


def fmt(x):
    return f"{x:,.0f}" if x >= 10 else f"{x:.1f}"


def fmt_n(x):
    """Sessions to detect: below 1 means a single session already reveals the channel."""
    return "<1" if x < 1 else fmt(x)


def calibrate(path):
    """Compares the model's honest-QBER spread with a validate_model.py run."""
    import json
    with open(os.path.join(os.path.dirname(path), "params.json")) as f:
        settings = json.load(f)["settings"]
    # sequence backend: QBER over the whole key block; legacy: over ~16,384 check bits
    block = settings.get("block", 16384)
    print(f"\nNoise-model check against {path} (block {block:,} bits)")
    print(f"{'k':>3} {'honest QBER %':>14} {'measured sd %':>14} {'model sd %':>11} {'ratio':>6}")
    with open(path) as f:
        for row in csv.DictReader(f):
            if float(row["noise"]) == 0:
                continue
            e = float(row["qber_base_pct"]) / 100
            measured = float(row["qber_base_sd_pct"])
            model = 100 * sigma(e, float(row["jitter"]), block)
            print(f"{row['k']:>3} {100 * e:>14.3f} {measured:>14.3f} {model:>11.3f} {measured / model:>6.2f}")


def main():
    e, distance = 0.033, 10.0
    k_values = list(range(4, 13))
    drifts = [0.0, 0.05, 0.10, 0.25, 0.40]
    blocks = [2048, 10_000, 100_000, 1_000_000]
    ref_drift, ref_block = 0.25, 1_000_000
    calib = None
    for a in sys.argv[1:]:
        key, _, val = a.partition("=")
        if key == "--qber":
            e = float(val)
        elif key == "--distance":
            distance = float(val)
        elif key == "--k":
            lo, hi = val.split("-")
            k_values = list(range(int(lo), int(hi) + 1))
        elif key == "--drifts":
            drifts = parse_list(val, float)
        elif key == "--blocks":
            blocks = parse_list(val, int)
        elif key == "--ref-drift":
            ref_drift = float(val)
        elif key == "--ref-block":
            ref_block = int(val)
        elif key == "--calibrate":
            calib = val
        else:
            sys.exit(f"unknown argument {a}")

    q = gain(distance)
    print(f"GYS at {distance:g} km: detection probability per pulse Q = {q:.5f} "
          f"({2 / q:,.0f} pulses per sifted bit); honest QBER {100 * e:.1f}%")

    rows = []
    for d in drifts:
        for b in blocks:
            for k in k_values:
                rows.append(evaluate(k, e, d, b, q))

    def table(title, filt, col):
        sel = [r for r in rows if filt(r)]
        cols = sorted({r[col] for r in sel})
        print(f"\n{title}")
        head = "drift" if col == "drift" else "block"
        print(f"{'k':>3} " + " ".join(f"{(f'+/-{100 * c:g}%' if col == 'drift' else f'{c:,}'):>12}" for c in cols)
              + f"   ({head})")
        for k in k_values:
            vals = {r[col]: r["n_informed"] for r in sel if r["k"] == k}
            print(f"{k:>3} " + " ".join(f"{fmt_n(vals[c]):>12}" for c in cols))

    table(f"Sessions to detect, informed warden, by drift (block {ref_block:,} bits)",
          lambda r: r["block"] == ref_block, "drift")
    table(f"Sessions to detect, informed warden, by block size (drift +/-{100 * ref_drift:g}%)",
          lambda r: r["drift"] == ref_drift, "block")

    print(f"\nReference case: drift +/-{100 * ref_drift:g}%, block {ref_block:,} bits")
    print(f"{'k':>3} {'dQBER %':>9} {'n uninf.':>10} {'n inf.':>10} {'bits/block (all)':>17} "
          f"{'bits/block (det.)':>18} {'bits before det. (all)':>23} {'(det.)':>12}")
    for r in rows:
        if r["drift"] == ref_drift and r["block"] == ref_block:
            print(f"{r['k']:>3} {r['delta_pct']:>9.4f} {fmt_n(r['n_uninformed']):>10} {fmt_n(r['n_informed']):>10} "
                  f"{fmt(r['capacity_all']):>17} {fmt(r['capacity_detected']):>18} "
                  f"{fmt(r['bits_before_detection_all']):>23} {fmt(r['bits_before_detection_detected']):>12}")

    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = os.path.join("Data", "runs", f"sweep_{stamp}")
    os.makedirs(out_dir, exist_ok=False)
    with open(os.path.join(out_dir, "sweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) + ["distance_km", "gain_Q"])
        w.writeheader()
        for r in rows:
            w.writerow(dict(r, distance_km=distance, gain_Q=q))
    print(f"\nResults written to {out_dir}")

    if calib:
        calibrate(calib)


if __name__ == "__main__":
    main()