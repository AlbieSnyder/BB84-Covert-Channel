"""
Validates the simulator against the analytical model of the covert channel,
and reports detection cost for two wardens, with uncertainty on every estimate.

Model
-----
Trigger rate. A random trigger of length k that resets after each match fires
on average once every 2^k + k - 1 positions:

    r = 1 / (2^k + k - 1)

Capacity. One covert bit per trigger, so per session of s qubits:

    C = s * r

Added QBER. At a trigger the forced basis differs from Alice's real basis w.p.
1/2, the announced basis then matches Bob's w.p. 1/2, and Bob's bit becomes
uniformly random (error w.p. 1/2 instead of e). Sifting keeps half of all
positions, so the added QBER (as a fraction) is

    delta = r * (1 - 2e) / 4

Detection cost (sessions per arm, significance ALPHA, power POWER), where
sd_b and sd_c are the session-to-session QBER spreads of the two arms:

    Uninformed warden: compares a sample of honest sessions with a sample of
    suspect sessions, two-sided two-sample test.
        n = (z_{1-ALPHA/2} + z_{POWER})^2 * (sd_b^2 + sd_c^2) / delta^2

    Informed warden: knows the honest QBER distribution exactly (long-term
    monitoring) and that the channel can only raise QBER. One-sided one-sample
    test on the mean; for a known shift of a normal mean this is the
    likelihood-ratio (Neyman-Pearson optimal) test.
        n = (z_{1-ALPHA} * sd_b + z_{POWER} * sd_c)^2 / delta^2
    (the threshold is set by the honest spread sd_b, the power by the covert
    spread sd_c; with sd_b = sd_c this is (z_{1-ALPHA} + z_{POWER})^2 sd^2 / delta^2)

Uncertainty. Means are reported with 95% confidence intervals (+/- 1.96 standard
errors). Sessions-to-detect is reported three ways: from theory (predicted delta),
from this run's measured delta, and a 95% bootstrap confidence interval around the
measured value (sessions resampled with replacement). An infinite upper bound means
some resamples showed no QBER increase at all, i.e. the run is too small to pin
the value down.

Simulators
----------
Sessions come from a backend (backends.py): "legacy" (the original simulator) or
"sequence" (SeQUeNCe's BB84 over lossy fiber). With SeQUeNCe the trigger runs over
the announced stream set by --convention, so the trigger rate is measured per
announced position, and the QBER prediction uses the measured honest QBER.

Usage
-----
    python validate_model.py [sessions] [--jitter=0.25] [--k=4-11] [--noise=0,0.03]
        [--backend=legacy|sequence] [--block=4096] [--distance=10]
        [--convention=all|detected] [--workers=4]
        [--preset=default|gys] [--efficiency=0.045] [--dark-count=1.7e-6]
        [--mu=0.48] [--attenuation=0.21]

sessions defaults to 500 per arm per (k, noise) setting. --block, --distance and
--convention apply to the sequence backend only. --workers runs sessions in
parallel processes (SeQUeNCe sessions take a few seconds each).

Physical parameters (sequence backend): --preset picks a set from
sim_sequence.PRESETS ("gys" = the Gobby-Yuan-Shields benchmark); --efficiency
(Bob's detection efficiency), --dark-count (dark count probability per pulse),
--mu (signal mean photon number) and --attenuation (dB/km) override single values.
--noise then sets the misalignment error, e.g. --noise=0.033 for GYS.
"""
import sys
import warnings
import os
import json
import csv
import zlib
import datetime
import concurrent.futures
import numpy
import scipy.stats

import backends
ALPHA = 0.05
POWER = 0.80
POWER_DRAWS = 400       # resamples per n when simulating the warden
BOOTSTRAP_DRAWS = 2000  # resamples for confidence intervals
GRID_POINTS = 80        # n values tried when simulating the warden
Z95 = scipy.stats.norm.ppf(0.975)

Z_UNINFORMED = scipy.stats.norm.ppf(1 - ALPHA / 2) + scipy.stats.norm.ppf(POWER)  # 1.96 + 0.84
Z_ALPHA_ONE_SIDED = scipy.stats.norm.ppf(1 - ALPHA)  # 1.645
Z_POWER = scipy.stats.norm.ppf(POWER)                # 0.84


def run_arm(covert, k, noise, sessions, tag, base_seed, settings, pool):
    """
    Runs one arm (covert or honest) and returns per-session arrays: QBERs (as
    fractions), trigger counts, announced stream lengths, and covert bit errors.
    Each session gets its own seed derived from the run seed, the setting and the
    session number, so any single session can be reproduced.
    """
    arm = "c" if covert else "b"
    jobs = []
    for i in range(sessions):
        session_id = f"{tag}{arm}s{i}"
        seed = (base_seed + zlib.crc32(session_id.encode())) % 2**32
        jobs.append(dict(settings, k=k, covert=covert, session_id=session_id, seed=seed, qber=noise))
    results = list(pool.map(backends.run_session, jobs, chunksize=4)) if pool else \
        [backends.run_session(j) for j in jobs]
    return (numpy.array([r["qber"] for r in results]),
            numpy.array([r["triggers"] for r in results]),
            numpy.array([r["stream_length"] for r in results]),
            numpy.array([r["covert_bit_errors"] for r in results]))


def mean_ci(x):
    """Mean, standard deviation, and 95% confidence interval of the mean."""
    m, sd = x.mean(), x.std(ddof=1)
    half = Z95 * sd / numpy.sqrt(len(x))
    return m, sd, m - half, m + half


def n_uninformed(delta, sd_b, sd_c):
    return Z_UNINFORMED**2 * (sd_b**2 + sd_c**2) / delta**2


def n_informed(delta, sd_b, sd_c):
    return (Z_ALPHA_ONE_SIDED * sd_b + Z_POWER * sd_c)**2 / delta**2


def bootstrap_n_ci(base, cov, rng):
    """
    95% bootstrap CI for both wardens' sessions-to-detect, computed from the
    measured gap and spreads. Resamples where the gap is <= 0 give infinity
    (the channel would be undetectable), which shows up as an open upper bound.
    """
    nb, nc = len(base), len(cov)
    b = base[rng.integers(0, nb, (BOOTSTRAP_DRAWS, nb))]
    c = cov[rng.integers(0, nc, (BOOTSTRAP_DRAWS, nc))]
    delta = c.mean(axis=1) - b.mean(axis=1)
    sd_b, sd_c = b.std(axis=1, ddof=1), c.std(axis=1, ddof=1)
    with numpy.errstate(divide="ignore", invalid="ignore"):
        un = numpy.where(delta > 0, Z_UNINFORMED**2 * (sd_b**2 + sd_c**2) / delta**2, numpy.inf)
        inf = numpy.where(delta > 0, (Z_ALPHA_ONE_SIDED * sd_b + Z_POWER * sd_c)**2 / delta**2, numpy.inf)
    def ci(x):
        # 'lower'/'higher' pick actual resampled values, so infinite ones need no interpolation
        return numpy.percentile(x, 2.5, method="lower"), numpy.percentile(x, 97.5, method="higher")
    return ci(un), ci(inf)


def empirical_sessions(base, cov, rng, informed):
    """
    Smallest n (on a grid) at which the warden detects the channel with power
    >= POWER, estimated by drawing n sessions at random from the simulated ones.

    Uninformed: Welch two-sided t-test, n honest vs n suspect sessions.
    Informed:   one-sided z-test of n suspect sessions against the honest mean
                and spread, taken from the full baseline arm as if known exactly.
    Returns None if not reached within the number of sessions simulated.
    """
    max_n = min(len(base), len(cov))
    grid = sorted({int(x) for x in numpy.geomspace(2, max_n, GRID_POINTS).astype(int)})
    mu0, sd0 = base.mean(), base.std(ddof=1)
    for n in grid:
        c = cov[rng.integers(0, len(cov), (POWER_DRAWS, n))]
        if informed:
            z = (c.mean(axis=1) - mu0) / (sd0 / numpy.sqrt(n))
            detected = z > Z_ALPHA_ONE_SIDED
        else:
            b = base[rng.integers(0, len(base), (POWER_DRAWS, n))]
            # at very small n a resample can repeat one session, giving zero variance;
            # scipy warns and returns nan, which simply counts as "not detected"
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                detected = scipy.stats.ttest_ind(c, b, axis=1, equal_var=False).pvalue < ALPHA
        if numpy.mean(detected) >= POWER:
            return n
    return None


def parse_args(argv):
    sessions, jitter = 500, 0.25
    k_values, noise_values = list(range(4, 12)), [0.0, 0.03]
    settings = {"backend": "legacy", "block": 4096, "distance_km": 10.0, "convention": "all",
                "physics": {"preset": "default"}}
    physics_flags = {"--efficiency=": "detector_efficiency", "--dark-count=": "dark_count_per_pulse",
                     "--mu=": "mean_photon_num", "--attenuation=": "attenuation_db_per_km"}
    workers = 1
    for a in argv:
        if a.startswith("--backend="):
            settings["backend"] = a.split("=", 1)[1]
        elif a.startswith("--block="):
            settings["block"] = int(a.split("=", 1)[1])
        elif a.startswith("--distance="):
            settings["distance_km"] = float(a.split("=", 1)[1])
        elif a.startswith("--convention="):
            settings["convention"] = a.split("=", 1)[1]
        elif a.startswith("--preset="):
            settings["physics"]["preset"] = a.split("=", 1)[1]
        elif any(a.startswith(flag) for flag in physics_flags):
            flag = next(f for f in physics_flags if a.startswith(f))
            settings["physics"][physics_flags[flag]] = float(a.split("=", 1)[1])
        elif a.startswith("--workers="):
            workers = int(a.split("=", 1)[1])
        elif a.startswith("--jitter="):
            jitter = float(a.split("=", 1)[1])
        elif a.startswith("--k="):
            lo, hi = a.split("=", 1)[1].split("-")
            k_values = list(range(int(lo), int(hi) + 1))
        elif a.startswith("--noise="):
            noise_values = [float(x) for x in a.split("=", 1)[1].split(",")]
        else:
            sessions = int(a)
    settings["jitter"] = jitter
    if settings["backend"] == "legacy":   # sequence-only settings do not apply
        settings = {"backend": "legacy", "jitter": jitter}
    return sessions, jitter, k_values, noise_values, settings, workers


def fmt_n(x):
    if x is None:
        return "-"
    return "inf" if not numpy.isfinite(x) else f"{x:.0f}"


def main():
    sessions, jitter, k_values, noise_values, settings, workers = parse_args(sys.argv[1:])

    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = os.path.join("Data", "runs", f"validation_{stamp}")
    os.makedirs(run_dir, exist_ok=False)
    seed = int(datetime.datetime.now().timestamp())
    rng = numpy.random.default_rng(seed)
    pool = concurrent.futures.ProcessPoolExecutor(workers) if workers > 1 else None

    with open(os.path.join(run_dir, "params.json"), "w") as f:
        json.dump({"sessions": sessions, "jitter": jitter, "k_values": k_values,
                   "noise_values": noise_values, "settings": settings, "workers": workers, "seed": seed,
                   "alpha": ALPHA, "power": POWER, "power_draws": POWER_DRAWS,
                   "bootstrap_draws": BOOTSTRAP_DRAWS, "grid_points": GRID_POINTS,
                   "argv": sys.argv, **backends.code_version()}, f, indent=2)

    rows = []
    for noise in noise_values:
        for k in k_values:
            tag = f"e{noise}k{k}"
            cov, trig, stream, cov_bit_err = run_arm(True, k, noise, sessions, tag, seed, settings, pool)
            if noise > 0 or settings["backend"] != "legacy":
                base, _, _, _ = run_arm(False, k, noise, sessions, tag, seed, settings, pool)
            else:
                base = numpy.zeros(sessions)   # legacy, no noise: honest QBER is exactly 0

            r_pred = 1.0 / (2**k + k - 1)
            e_honest = base.mean()             # measured honest QBER (equals the noise level in legacy)
            delta_pred = r_pred * (1 - 2 * e_honest) / 4
            cap_m, cap_sd, cap_lo, cap_hi = mean_ci(trig.astype(float))
            qb_m, qb_sd, qb_lo, qb_hi = mean_ci(base)
            qc_m, qc_sd, qc_lo, qc_hi = mean_ci(cov)
            delta_meas = qc_m - qb_m
            delta_se = numpy.sqrt(qc_sd**2 / sessions + qb_sd**2 / sessions)

            r_meas = trig.sum() / stream.sum()
            row = {
                "backend": settings["backend"], "noise": noise, "jitter": jitter, "k": k, "sessions": sessions,
                "r_pred": r_pred, "r_meas": r_meas,
                "stream_length_mean": stream.mean(), "covert_bit_errors": int(cov_bit_err.sum()),
                "capacity_pred": stream.mean() * r_pred, "capacity_meas": cap_m, "capacity_sd": cap_sd,
                "capacity_ci_lo": cap_lo, "capacity_ci_hi": cap_hi,
                "qber_base_pct": 100 * qb_m, "qber_base_sd_pct": 100 * qb_sd,
                "qber_base_ci_lo_pct": 100 * qb_lo, "qber_base_ci_hi_pct": 100 * qb_hi,
                "qber_cov_pct": 100 * qc_m, "qber_cov_sd_pct": 100 * qc_sd,
                "qber_cov_ci_lo_pct": 100 * qc_lo, "qber_cov_ci_hi_pct": 100 * qc_hi,
                "delta_pred_pct": 100 * delta_pred, "delta_meas_pct": 100 * delta_meas,
                "delta_se_pct": 100 * delta_se,
                "delta_ci_lo_pct": 100 * (delta_meas - Z95 * delta_se),
                "delta_ci_hi_pct": 100 * (delta_meas + Z95 * delta_se),
                "z_vs_pred": (delta_meas - delta_pred) / delta_se if delta_se > 0 else float("nan"),
                "n_uninf_pred": None, "n_uninf_meas": None, "n_uninf_ci_lo": None, "n_uninf_ci_hi": None,
                "n_uninf_empirical": None,
                "n_inf_pred": None, "n_inf_meas": None, "n_inf_ci_lo": None, "n_inf_ci_hi": None,
                "n_inf_empirical": None,
            }
            if qb_sd > 0:
                row["n_uninf_pred"] = n_uninformed(delta_pred, qb_sd, qc_sd)
                row["n_inf_pred"] = n_informed(delta_pred, qb_sd, qc_sd)
                if delta_meas > 0:
                    row["n_uninf_meas"] = n_uninformed(delta_meas, qb_sd, qc_sd)
                    row["n_inf_meas"] = n_informed(delta_meas, qb_sd, qc_sd)
                (u_lo, u_hi), (i_lo, i_hi) = bootstrap_n_ci(base, cov, rng)
                row.update({"n_uninf_ci_lo": u_lo, "n_uninf_ci_hi": u_hi,
                            "n_inf_ci_lo": i_lo, "n_inf_ci_hi": i_hi})
                row["n_uninf_empirical"] = empirical_sessions(base, cov, rng, informed=False)
                row["n_inf_empirical"] = empirical_sessions(base, cov, rng, informed=True)
            rows.append(row)
            numpy.save(os.path.join(run_dir, f"covert_qbers_{tag}.npy"), cov)
            numpy.save(os.path.join(run_dir, f"baseline_qbers_{tag}.npy"), base)
            numpy.save(os.path.join(run_dir, f"covert_triggers_{tag}.npy"), trig)
            numpy.save(os.path.join(run_dir, f"covert_stream_lengths_{tag}.npy"), stream)

            line = (f"e={noise:<5} k={k:<3} r {r_meas:.5f} (pred {r_pred:.5f})  "
                    f"cap {cap_m:.1f} [{cap_lo:.1f}, {cap_hi:.1f}] (pred {row['capacity_pred']:.1f})  "
                    f"dQBER {100 * delta_meas:.4f}% [{row['delta_ci_lo_pct']:.4f}, {row['delta_ci_hi_pct']:.4f}] "
                    f"(pred {100 * delta_pred:.4f}%, z={row['z_vs_pred']:+.2f})")
            if row["covert_bit_errors"]:
                line += f"  WARNING: {row['covert_bit_errors']} covert bits decoded wrongly"
            if qb_sd > 0:
                def emp(x):
                    return f">{sessions}" if x is None else str(x)
                line += (f"\n            uninformed warden: theory {fmt_n(row['n_uninf_pred'])}, "
                         f"measured {fmt_n(row['n_uninf_meas'])} [95% CI {fmt_n(u_lo)}-{fmt_n(u_hi)}], "
                         f"simulated {emp(row['n_uninf_empirical'])}"
                         f"\n            informed warden:   theory {fmt_n(row['n_inf_pred'])}, "
                         f"measured {fmt_n(row['n_inf_meas'])} [95% CI {fmt_n(i_lo)}-{fmt_n(i_hi)}], "
                         f"simulated {emp(row['n_inf_empirical'])}")
            print(line, flush=True)

    if pool:
        pool.shutdown()
    with open(os.path.join(run_dir, "validation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nResults written to {run_dir}")


if __name__ == "__main__":
    main()