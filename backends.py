"""
Simulator backends. Every backend simulates one QKD session at a time and returns
the same fields, so the analysis scripts do not depend on which simulator is used.

    qber                fraction of compared key bits in error
    error_locations     positions of those errors within the compared bits
    compared_bits       number of bits the QBER was computed on
    triggers            covert bits Bob received in this session
    stream_length       announced positions the trigger ran over (for the trigger rate)
    covert_bit_errors   covert bits Bob decoded differently from what Alice sent (expect 0)

Backends
--------
legacy:    the original matrix-based simulator (65,536 qubits per session, QBER from
           a quarter of the qubits used as check bits). Kept as a cross-check and to
           reproduce earlier results.
sequence:  SeQUeNCe's BB84 with realistic fiber physics (see sim_sequence.py).
"""
import random
import numpy

LEGACY_S_LENGTH = 65536
TEST_MSG = [1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0]

def code_version():
    """The git commit the code is running from, and whether there are uncommitted changes."""
    import subprocess
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                    capture_output=True, text=True, check=True).stdout.strip())
        return {"git_commit": commit, "uncommitted_changes": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "uncommitted_changes": None}


def legacy_session(k, covert, session_id, seed, qber, jitter):
    import covert_noise_experiment
    numpy.random.seed(seed)
    random.seed(seed)
    exp = covert_noise_experiment.covert_noise_experiment(
        LEGACY_S_LENGTH, TEST_MSG, k, qber, jitter=jitter, session_id=session_id, covert=covert)
    exp.execute()
    triggers = exp.b0.actual_capacity if covert else 0
    decode_ok = (not covert) or exp.b0.truncated or exp.b0.msg == TEST_MSG
    return {
        "qber": exp.calc_perc_error / 100.0,
        "error_locations": list(exp.a0.error_locations),
        "compared_bits": exp.a0.size_of_check_bits,
        "triggers": triggers,
        "stream_length": LEGACY_S_LENGTH,
        "covert_bit_errors": 0 if decode_ok else 1,
    }


def sequence_session(k, covert, session_id, seed, qber, jitter, block, distance_km, convention,
                     physics=None):
    import sim_sequence
    return sim_sequence.run_session(k, covert, session_id, seed, block, qber, jitter, distance_km,
                                    convention=convention, msg=TEST_MSG, **(physics or {}))


def run_session(job):
    """
    Runs one session. `job` is a dict so it can be sent to worker processes:
    {"backend", "k", "covert", "session_id", "seed", "qber", "jitter", plus for
    sequence: "block", "distance_km", "convention", and optionally "physics", a dict of
    keyword arguments for sim_sequence.run_session such as {"preset": "gys"}}.
    """
    if job["backend"] == "legacy":
        return legacy_session(job["k"], job["covert"], job["session_id"], job["seed"],
                              job["qber"], job["jitter"])
    if job["backend"] == "sequence":
        return sequence_session(job["k"], job["covert"], job["session_id"], job["seed"],
                                job["qber"], job["jitter"], job["block"], job["distance_km"],
                                job["convention"], job.get("physics"))
    raise ValueError(f"unknown backend {job['backend']!r}")


def parse_backend_args(argv):
    """
    Reads the simulator options shared by the analysis scripts and returns
    (settings, workers, noise, remaining_args). Options:
        --noise=0.03  --jitter=0.25  --backend=legacy|sequence  --block=4096
        --distance=10  --convention=all|detected  --workers=1
        --preset=default|gys  --efficiency=  --dark-count=  --mu=  --attenuation=
    """
    noise, jitter, workers = 0.03, 0.25, 1
    settings = {"backend": "legacy", "block": 4096, "distance_km": 10.0, "convention": "all",
                "physics": {"preset": "default"}}
    physics_flags = {"--efficiency": "detector_efficiency", "--dark-count": "dark_count_per_pulse",
                     "--mu": "mean_photon_num", "--attenuation": "attenuation_db_per_km"}
    rest = []
    for a in argv:
        key, _, val = a.partition("=")
        if key == "--noise":
            noise = float(val)
        elif key == "--jitter":
            jitter = float(val)
        elif key == "--backend":
            settings["backend"] = val
        elif key == "--block":
            settings["block"] = int(val)
        elif key == "--distance":
            settings["distance_km"] = float(val)
        elif key == "--convention":
            settings["convention"] = val
        elif key == "--workers":
            workers = int(val)
        elif key == "--preset":
            settings["physics"]["preset"] = val
        elif key in physics_flags:
            settings["physics"][physics_flags[key]] = float(val)
        else:
            rest.append(a)
    settings["jitter"] = jitter
    if settings["backend"] == "legacy":   # sequence-only settings do not apply
        settings = {"backend": "legacy", "jitter": jitter}
    return settings, workers, noise, rest