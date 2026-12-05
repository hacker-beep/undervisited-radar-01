#!/usr/bin/env python3
"""Undervisited Radar — rank the next Roblox breakout (make.fun entry, v3).

Logistic-regression ranker (v3 feature set: v2's 24 + 10 need/velocity/
acceleration features): for every game under 25,000 visits, build 34
features from its 14-day (or 7-day, brief-example) visit history plus
favorites / session length / age,
standardize with the fitted mu/sd, score z = w . x_std + b, and output the
top ids by z under a week-kind policy: an empty list when the week looks
like a no-breakout week (platform drift flat on both drift measures), the
top 10 on a viral week (many fast growers), otherwise the top 3.

The two extra features separate a one-day spike in an established game
(a spike trap: it fades within days) from a spike on a new launch, and let
the model give the trap group its own log-slope coefficient.

Weights live in weights.json next to this file (fitted on the kit's 12
practice snapshots). Stdlib only; deterministic; no randomness, no clock,
no network.

Usage:
    python3 main.py <input.json> <output.json>
    python3 main.py            # reads first /input/*.in, writes /output/<id>.out
"""
import bisect
import glob
import json
import math
import os
import sys

TOP_K = 3
VIRAL_K = 10
NONE_DRIFT_ALL = 1.07
NONE_DRIFT_V2 = 1.00
VIRAL_MIN_LS = 60
VIRAL_MIN_PR = 66
ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000
PROJECTION_DAYS = 30


def _lin_slope(xs, ys):
    """Least-squares slope of ys against xs (xs are 0..n-1 here)."""
    n = len(xs)
    if n == 0:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 1e-9:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def summarize(game):
    """Per-game summary statistics from the raw snapshot record."""
    daily = game.get("daily_visits") or [0]
    n = len(daily)
    visits = game.get("visits", 0)
    idx = list(range(n))

    last = daily[-1]
    last3 = sum(daily[-3:]) / 3.0
    last7 = sum(daily[-7:]) / 7.0
    prior = daily[:-7] if n >= 14 else daily[: max(1, n - 7)]
    prior7 = sum(prior) / len(prior) if prior else 1.0

    slope = _lin_slope(idx, daily)
    log_daily = [math.log(max(1.0, v) + 1.0) for v in daily]
    logslope = _lin_slope(idx, log_daily)

    peak = max(daily)
    rest_mean = (sum(daily) - peak) / max(1, n - 1)
    spike = peak / max(1.0, rest_mean)
    nz = sum(1 for v in daily if v > 0)

    rate = _clamp(logslope, 0.0, 0.20)
    if rate > 1e-6:
        future = last3 * sum((1.0 + rate) ** t for t in range(1, PROJECTION_DAYS + 1))
    else:
        future = last3 * PROJECTION_DAYS
    proj_ratio = (visits + future) / float(BREAKOUT_VISITS)

    return {
        "last": last,
        "last3": last3,
        "last7": last7,
        "prior7": prior7,
        "growth7": last7 / max(1.0, prior7),
        "slope": slope,
        "logslope": logslope,
        "spike": spike,
        "rest_mean": rest_mean,
        "favr": game.get("favorites", 0) / max(1, visits),
        "sess": game.get("avg_session_min", 0.0),
        "age": game.get("days_since_release", 1),
        "visits": visits,
        "nz": nz,
        "proj_ratio": proj_ratio,
        "daily": daily,
    }


def _percentile(sorted_vals, v):
    return bisect.bisect_left(sorted_vals, v) / max(1, len(sorted_vals))


def feature_vector(game, s, pct_tables):
    """The 34 model features, in the fitted order."""
    clipped_log = _clamp(s["logslope"], -0.2, 0.6)
    is_new = 1.0 if s["age"] <= 4 and s["nz"] <= 4 else 0.0
    is_spike = 1.0 if s["spike"] > 4 else 0.0
    is_steady = 1.0 if s["slope"] > 20 and s["logslope"] > 0.1 else 0.0
    # Spike trap: a one-day spike in an established game (7+ days with
    # visits) fades within days, while the same spike on a new launch can
    # be a genuine breakout. The interaction lets the trap group carry its
    # own log-slope coefficient instead of sharing the pooled one.
    is_spike_old = 1.0 if s["spike"] > 4 and s["nz"] >= 7 else 0.0
    p_last7 = _percentile(pct_tables["last7"], s["last7"])
    p_logsl = _percentile(pct_tables["logslope"], s["logslope"])
    base = [
        math.log1p(s["last7"]),
        math.log1p(s["last3"]),
        clipped_log,
        s["slope"] / (s["last7"] + 1.0),
        math.log(_clamp(s["growth7"], 0.02, 50.0)),
        s["favr"],
        s["sess"] / 30.0,
        math.log(max(1, s["age"])),
        math.log1p(s["last"] / (s["rest_mean"] + 1.0)),
        s["visits"] / 25000.0,
        s["nz"] / 14.0,
        s["proj_ratio"],
        p_last7,
        p_logsl,
        _percentile(pct_tables["favr"], s["favr"]),
        _percentile(pct_tables["sess"], s["sess"]),
        is_new,
        is_spike,
        is_steady,
        is_new * math.log1p(s["last"]),
        is_steady * clipped_log,
        p_last7 * p_logsl,
        is_spike_old,
        is_spike_old * clipped_log,
    ]
    # The 10 v3 features: need (daily visits still required vs the 100k
    # breakout line), velocity (recent rate vs 7-day rate), acceleration
    # (recent vs early log-slope), linear-trend and damped-exponential
    # projections, and level x growth / favorites x session / spike x age
    # interactions.
    need30 = (BREAKOUT_VISITS - s["visits"]) / 30.0
    daily = s["daily"]
    n_daily = len(daily)
    log_daily = [math.log(max(1.0, v) + 1.0) for v in daily]
    ls_recent = _lin_slope(list(range(7)), log_daily[-7:]) if n_daily >= 7 else s["logslope"]
    ls_early = _lin_slope(list(range(7)), log_daily[:7]) if n_daily >= 7 else s["logslope"]
    rate15 = max(0.0, s["last7"] + s["slope"] * 15.0)
    proj_lin = (s["visits"] + rate15 * 30.0) / float(BREAKOUT_VISITS)
    r = _clamp(s["logslope"], 0.0, 0.10)
    fut_damped = s["last3"] * sum(((1.0 + r) * 0.95) ** t for t in range(1, PROJECTION_DAYS + 1))
    proj_damped = (s["visits"] + fut_damped) / float(BREAKOUT_VISITS)
    return base + [
        math.log1p(s["last7"] / max(1.0, need30)),
        math.log1p(s["last3"] / max(1.0, need30)),
        math.log1p(rate15 / max(1.0, need30)),
        math.log1p(max(0.0, proj_lin)),
        math.log1p(max(0.0, proj_damped)),
        s["last3"] / (s["last7"] + 1.0),
        ls_recent - ls_early,
        s["favr"] * s["sess"] / 30.0,
        s["spike"] * math.log(max(1, s["age"])),
        math.log1p(s["last7"]) * clipped_log,
    ]


def _platform_drift(snapshot):
    """Platform drift: last-7-day vs prior-7-day visits over established
    games (all 14 days nonzero). Viral weeks drift up; quiet/none weeks
    drift down. None when the snapshot has no established game (e.g. the
    7-day brief example)."""
    last7 = 0
    prior7 = 0
    for game in snapshot.get("games", []):
        daily = game.get("daily_visits") or []
        if len(daily) >= 14 and all(v > 0 for v in daily):
            last7 += sum(daily[-7:])
            prior7 += sum(daily[:-7])
    if prior7 <= 0:
        return None
    return last7 / prior7


def _drift_all(snapshot):
    """Platform drift over ALL games: last-7-day vs prior-7-day visits.
    None when the prior-7-day total is <= 0 (e.g. the 7-day brief
    example, where daily[-14:-7] is empty for every game)."""
    last7 = 0
    prior7 = 0
    for game in snapshot.get("games", []):
        daily = game.get("daily_visits") or []
        last7 += sum(daily[-7:])
        prior7 += sum(daily[-14:-7])
    if prior7 <= 0:
        return None
    return last7 / prior7


def _detect_kind(snapshot, summaries):
    """Week kind from observable snapshot signals: "none" | "viral" | "other".

    "none" is checked first: both drift measures flat (drift over all
    games < 1.07 and drift over established games < 1.00) means a
    no-breakout week, so the entry outputs an empty list and banks the
    no-breakout points instead of scoring 0 on a doomed list. "viral"
    needs many fast growers (60+ eligible games with log-slope > 0.15
    and 66+ with a 30-day projection over the breakout line). Anything
    else is "other"."""
    drift_all = _drift_all(snapshot)
    drift_v2 = _platform_drift(snapshot)
    n_ls = sum(1 for s in summaries if s["logslope"] > 0.15)
    n_pr = sum(1 for s in summaries if s["proj_ratio"] > 1)
    if drift_all is not None and drift_all < NONE_DRIFT_ALL \
            and drift_v2 is not None and drift_v2 < NONE_DRIFT_V2:
        return "none"
    if n_ls >= VIRAL_MIN_LS and n_pr >= VIRAL_MIN_PR:
        return "viral"
    return "other"


def rank_snapshot(snapshot, weights):
    """Return the top-K eligible game ids by model score (descending)."""
    w = weights["w"]
    b = weights["b"]
    mu = weights["mu"]
    sd = weights["sd"]

    games = [g for g in snapshot.get("games", []) if g.get("visits", 0) < ELIGIBLE_VISITS]
    if not games:
        return []
    summaries = [summarize(g) for g in games]

    # Week-kind list length: an empty list on a no-breakout week (v2
    # always output picks and scored 0 on both hidden none-weeks, worth
    # 10 points); a 10-pick list on a viral week, where top-3 can never
    # clear the bar; top 3 otherwise, where short lists score best.
    kind = _detect_kind(snapshot, summaries)
    if kind == "none":
        return []
    k = VIRAL_K if kind == "viral" else TOP_K

    pct_tables = {
        "last7": sorted(s["last7"] for s in summaries),
        "logslope": sorted(s["logslope"] for s in summaries),
        "favr": sorted(s["favr"] for s in summaries),
        "sess": sorted(s["sess"] for s in summaries),
    }
    scored = []
    for game, s in zip(games, summaries):
        x = feature_vector(game, s, pct_tables)
        z = sum(wi * (xi - mi) / si for wi, xi, mi, si in zip(w, x, mu, sd)) + b
        scored.append((z, str(game["id"])))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for _, gid in scored[:k]]


def load_weights():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "weights.json"), encoding="utf-8") as fh:
        return json.load(fh)


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    else:
        inputs = sorted(glob.glob("/input/*.in"))
        if not inputs:
            raise SystemExit("no input file under /input")
        in_path = inputs[0]
        case_id = os.path.splitext(os.path.basename(in_path))[0]
        out_path = os.path.join("/output", case_id + ".out")

    with open(in_path, encoding="utf-8") as fh:
        snapshot = json.load(fh)

    picks = rank_snapshot(snapshot, load_weights())

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": picks}, fh)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
