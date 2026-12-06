#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games likeliest to break out.

Reads every /input/<id>.in and writes /output/<id>.out as
{"ranked": [...]} -- at most 10 eligible game ids (visits < 25,000),
likeliest breakout first. A game breaks out when its visits plus the
next 30 days of visits reach 100,000.

Model (Python 3.13 stdlib only, deterministic, no network):
  * Per-game features from the 14-day daily-visits series: log coverage
    of the recent rate vs the rate required to reach 100k, log growth of
    the last 7 days vs the first 7, recent acceleration, log trend slope,
    spike size, favorites/visits ratio, average session length, age,
    recent volume, and the fraction of zero days (new launches).
  * A binned (GAM) logistic classifier over those features captures the
    non-monotonic effects (e.g. games whose recent rate already meets the
    required rate almost never break out; very steep slopes fade).
  * A ridge regression on log forward 30-day visits gives a second,
    forward-looking score. The final order is the average of the two
    percentile ranks (50/50 ensemble).
  * A small calibration logistic on the GAM margin plus week-level
    platform drift estimates the expected number of breakouts Bhat; the
    list length is round(Bhat * 0.8), clamped to [3, 10].
  * Dead-week gate: when aggregate platform drift is weak
    (drift < 1.06 and drift7 < 1.10) and Bhat < 2.5, the week looks
    breakout-free, so the answer is the empty list.

All weights below were fitted on the 12 practice snapshots shipped with
the competition kit (leave-one-week-out: 10/12 weeks pass the 0.4 bar,
mean DCG-style score 0.689). Names, creators, ids and dates carry no
signal and are never used.
"""

import json
import math
import os

# ---------------------------------------------------------------------------
# Fitted weights (fit on the 12 practice weeks; see module docstring).
# GAM_W[0] is the intercept; GAM_W[1:] line up with the 71 one-hot bins.
# ---------------------------------------------------------------------------
GAM_W = [-8.064567, -0.713345, -0.087098, 0.044106, 0.186463, 0.246833,
         0.700843, 0.343715, -0.129825, -0.046852, -0.162866, 0.226329,
         -0.186925, -0.536345, -0.205147, 0.033845, 0.098939, 0.350959,
         0.167903, -0.518351, -0.331101, 0.258394, 0.30704, 0.423242,
         -0.048181, 0.460917, 0.0, 0.0, 0.858439, 0.307776, -0.91582,
         -0.549033, -0.404229, -0.202131, 0.005235, -0.186114, 0.035381,
         0.37999, 0.045849, 0.010372, -0.621958, -0.260135, 0.158183,
         0.289682, 0.353096, 0.225877, -0.287159, 0.667829, -0.473693,
         -0.33079, 0.157721, 0.761957, 0.66511, -1.022636, -0.489419,
         0.058943, 0.190147, 0.353704, 0.084836, 0.186265, -0.325379,
         0.131029, -0.130457, -0.32952, -0.021718, 0.225194, -0.083484,
         -0.112439, 0.036089, 0.146745, 0.167081, -0.004079]
GAM_MU = [0.328602, 0.224946, 0.114839, 0.109677, 0.095484, 0.067957,
          0.04086, 0.012903, 0.004731, 0.020215, 0.322581, 0.213763,
          0.067097, 0.077419, 0.053333, 0.059355, 0.097204, 0.089032,
          0.35914, 0.252473, 0.076559, 0.058065, 0.051613, 0.043871,
          0.15828, 0.0, 0.0, 0.394839, 0.32043, 0.125591, 0.105376,
          0.053763, 0.113978, 0.24172, 0.245591, 0.205161, 0.103226,
          0.052473, 0.037849, 0.104086, 0.302796, 0.246452, 0.184086,
          0.090323, 0.063226, 0.009032, 0.022366, 0.073118, 0.061935,
          0.098925, 0.219355, 0.149247, 0.375054, 0.312688, 0.235699,
          0.222366, 0.102366, 0.067957, 0.04129, 0.017634, 0.743656,
          0.063656, 0.049032, 0.087312, 0.056344, 0.43871, 0.304946,
          0.08043, 0.029247, 0.144946, 0.00172]
GAM_SD = [0.469705, 0.417547, 0.318827, 0.312487, 0.293882, 0.251672,
          0.197966, 0.112857, 0.068621, 0.140735, 0.467464, 0.409962,
          0.25019, 0.267256, 0.224697, 0.236288, 0.296236, 0.28479,
          0.479748, 0.434431, 0.265891, 0.233865, 0.221244, 0.204808,
          0.365003, 1.0, 1.0, 0.488816, 0.466642, 0.331388, 0.307038,
          0.22555, 0.317785, 0.428126, 0.430437, 0.403819, 0.304254,
          0.222979, 0.190832, 0.305372, 0.459468, 0.430945, 0.387554,
          0.286643, 0.243369, 0.094608, 0.147869, 0.260331, 0.241038,
          0.298561, 0.413809, 0.356332, 0.484137, 0.463588, 0.424435,
          0.415835, 0.303128, 0.251672, 0.198961, 0.131619, 0.436614,
          0.244139, 0.215935, 0.282291, 0.230585, 0.496229, 0.460385,
          0.271958, 0.168499, 0.352047, 0.041442]

# Ridge regression on log(forward 30-day visits + 1); 17 features.
RIDGE_W = [8.00947, 0.035927, -0.24842, -0.425199, 0.033146, -0.322567,
           0.05491, 0.083466, -0.170747, 1.546445, 0.577029, -0.463079,
           0.178732, 0.263725, -0.160931, 0.000011, 0.035862, 0.161253]
RIDGE_MU = [-3.333556, 1.081104, 0.087406, 0.123526, 0.540603, 0.052467,
            13.89871, 3.572775, 4.712229, 0.147742, 0.580957, 2.607742,
            0.156313, -2.292299, 1.236141, 1.085661, 0.645591]
RIDGE_SD = [1.578959, 1.931331, 0.399649, 0.204319, 0.516917, 0.029847,
            7.748136, 1.581743, 1.546112, 0.287697, 0.628354, 1.138242,
            0.992248, 4.464423, 0.212167, 0.160719, 0.152841]

# Calibration logistic on [margin, drift7, posfrac, margin * drift7].
CAL_W = [-7.692658, 2.240091, -0.021514, 0.816563, 1.29791]
CAL_MU = [-7.971444, 1.236141, 0.645591, -9.779589]
CAL_SD = [3.887717, 0.212167, 0.152841, 5.065403]

# One-hot bin edges per feature, in the order used by vec7.
BINS = {
    "cov": [-9, -4, -3, -2.5, -2, -1.5, -1, -0.5, 0, 9],
    "logslope": [-1, -0.1, 0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 2],
    "g_l7_f7": [-2, 0, 0.5, 1, 1.5, 2, 3, 5, 10],
    "spike": [-1, 0, 0.3, 0.6, 1, 1.5, 3],
    "sess": [0, 5, 10, 15, 20, 25, 30, 45],
    "fav": [0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.15, 0.3],
    "age": [1, 2, 4, 7, 14, 30, 60, 400],
    "logl3": [0, 4, 5, 6, 6.5, 7, 7.5, 9],
    "zeros": [0, 0.01, 0.3, 0.6, 0.85, 1.01],
    "g_l3_l7": [-2, 0, 0.2, 0.4, 0.6, 1, 2],
}
BIN_ORDER = ["cov", "logslope", "g_l7_f7", "spike", "sess", "fav",
             "age", "logl3", "zeros", "g_l3_l7"]


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _lin(w, mu, sd, x):
    """w[0] + sum(w[1+j] * (x[j] - mu[j]) / sd[j])."""
    total = w[0]
    for j, v in enumerate(x):
        total += w[j + 1] * (v - mu[j]) / sd[j]
    return total


def _bin_idx(v, edges):
    for i in range(len(edges) - 1):
        if edges[i] <= v < edges[i + 1]:
            return i
    return len(edges) - 2


def _log_slope(d):
    """OLS slope of log(daily + 1) against the day index."""
    n = len(d)
    xs = list(range(n))
    mx = sum(xs) / n
    ly = [math.log(v + 1.0) for v in d]
    my = sum(ly) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ly))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-9, den)


def game_feats(g):
    d = list(g.get("daily_visits") or [0])
    n = len(d)
    V = g["visits"]
    req = (100000 - V) / 30.0
    l3 = sum(d[-3:]) / 3.0
    l7 = sum(d[-7:]) / 7.0
    f7 = sum(d[:7]) / 7.0 if n >= 7 else sum(d) / max(1, n)
    return {
        "V": V,
        "req": req,
        "l3": l3,
        "l7": l7,
        "f7": f7,
        "cov": math.log((l3 + 1.0) / req),
        "g_l7_f7": math.log((l7 + 1.0) / (f7 + 1.0)),
        "g_l3_l7": math.log((l3 + 1.0) / (l7 + 1.0)),
        "logslope": _log_slope(d),
        "spike": math.log(max(d) / max(1.0, l3)),
        "fav": g.get("favorites", 0) / max(1, V),
        "sess": g.get("avg_session_min", 0),
        "age": g.get("days_since_release", 1),
        "logl3": math.log(l3 + 1.0),
        "zeros": sum(1 for v in d if v == 0) / n,
    }


def extra_feats(g):
    """Residual smoothness, up-days and last-day jump of the series."""
    d = list(g.get("daily_visits") or [0])
    n = len(d)
    ly = [math.log(v + 1.0) for v in d]
    xs = list(range(n))
    mx = sum(xs) / n
    my = sum(ly) / n
    slope = _log_slope(d)
    inter = my - slope * mx
    resid = [y - (inter + slope * x) for x, y in zip(xs, ly)]
    rstd = math.sqrt(sum(r * r for r in resid) / max(1, n))
    up = sum(1 for i in range(max(1, n - 6), n) if d[i] > d[i - 1])
    last_jump = math.log((d[-1] + 1.0) / max(1.0, sum(d[-3:-1]) / 2.0 + 1.0))
    return {"rstd": rstd, "up": up, "last_jump": last_jump}


def week_stats(games):
    """Aggregate platform drift across all games in the snapshot."""
    if not games:
        return {"drift": 1.0, "drift7": 1.0, "edrift7": 1.0, "posfrac": 0.0}
    n = min(len(g.get("daily_visits") or [0]) for g in games)
    tot = [sum((g.get("daily_visits") or [0])[i] for g in games)
           for i in range(n)]
    drift = tot[-1] / max(1.0, tot[0])
    drift7 = (sum(tot[-7:]) / 7.0) / max(1.0, sum(tot[:7]) / 7.0)
    est = [g for g in games if g["visits"] >= 25000]
    etot = [sum((g.get("daily_visits") or [0])[i] for g in est)
            for i in range(n)]
    edrift7 = (sum(etot[-7:]) / 7.0) / max(1.0, sum(etot[:7]) / 7.0)
    elig = [g for g in games if g["visits"] < 25000]
    pos = sum(1 for g in elig
              if sum((g.get("daily_visits") or [0])[-3:])
              > sum((g.get("daily_visits") or [0])[:3])) / max(1, len(elig))
    return {"drift": drift, "drift7": drift7, "edrift7": edrift7,
            "posfrac": pos}


def vec7(f):
    # Cap the 7-day growth for new launches: a near-zero first week
    # inflates the log ratio without meaning the game is taking off.
    g77 = f["g_l7_f7"] if f["zeros"] < 0.5 else min(f["g_l7_f7"], 3.0)
    vals = {"cov": f["cov"], "logslope": f["logslope"], "g_l7_f7": g77,
            "spike": f["spike"], "sess": f["sess"], "fav": f["fav"],
            "age": f["age"], "logl3": f["logl3"], "zeros": f["zeros"],
            "g_l3_l7": f["g_l3_l7"]}
    out = []
    for key in BIN_ORDER:
        edges = BINS[key]
        one = [0.0] * (len(edges) - 1)
        one[_bin_idx(vals[key], edges)] = 1.0
        out.extend(one)
    return out


def vec2(f, ws):
    return [f["cov"], f["g_l7_f7"], f["g_l3_l7"], f["logslope"], f["spike"],
            f["fav"], f["sess"], math.log(max(1, f["age"])), f["logl3"],
            f["zeros"], f["rstd"], f["up"], f["last_jump"],
            f["cov"] * f["g_l7_f7"], ws["drift7"], ws["edrift7"],
            ws["posfrac"]]


def rank_pct(vals):
    """Ordinal percentile rank (0..1) of each score, ascending."""
    n = len(vals)
    order = sorted(range(n), key=lambda i: (vals[i], i))
    ranks = [0.0] * n
    for pos, i in enumerate(order):
        ranks[i] = pos / max(1, n - 1)
    return ranks


def rank_snapshot(snap):
    games = snap.get("games", [])
    ws = week_stats(games)
    elig = [g for g in games if g["visits"] < 25000]
    if not elig:
        return []
    feats = []
    for g in elig:
        f = game_feats(g)
        f.update(extra_feats(g))
        feats.append(f)
    p_gam = []
    mu_y = []
    for f in feats:
        p_gam.append(_sigmoid(_lin(GAM_W, GAM_MU, GAM_SD, vec7(f))))
        mu_y.append(_lin(RIDGE_W, RIDGE_MU, RIDGE_SD, vec2(f, ws)))
    ens = [0.5 * a + 0.5 * b
           for a, b in zip(rank_pct(p_gam), rank_pct(mu_y))]
    order = sorted(range(len(elig)), key=lambda i: (-ens[i], i))
    # Expected number of breakouts, from the calibrated GAM margin.
    bhat = 0.0
    for p in p_gam:
        pc = min(max(p, 1e-9), 1.0 - 1e-9)
        m = math.log(pc / (1.0 - pc))
        cx = [m, ws["drift7"], ws["posfrac"], m * ws["drift7"]]
        bhat += _sigmoid(_lin(CAL_W, CAL_MU, CAL_SD, cx))
    k = int(round(bhat * 0.8))
    k = max(3, min(10, k))
    if ws["drift"] < 1.06 and ws["drift7"] < 1.10 and bhat < 2.5:
        k = 0
    return [elig[i]["id"] for i in order[:k]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except FileNotFoundError:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name)) as fh:
            snap = json.load(fh)
        ranked = rank_snapshot(snap)
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
            json.dump({"ranked": ranked}, fh)
            fh.write("\n")


if __name__ == "__main__":
    main()
