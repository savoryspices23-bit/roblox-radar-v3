"""Undervisited Radar: rank eligible games likely to pass 100,000 visits in 30 days.

Reads every <id>.in in $MAKEFUN_INPUT_DIR (default /input) and writes
<id>.out as {"ranked": [...]} to $MAKEFUN_OUTPUT_DIR (default /output).
Standard library only, deterministic.
"""
import json
import math
import os
import sys

TARGET = 100000
ELIGIBLE = 25000
HERE = os.path.dirname(os.path.abspath(__file__))

# Kind of week from platform drift, and how many picks each kind gets.
NONE_BELOW = -0.115
QUIET_BELOW = -0.012
VIRAL_ABOVE = 0.09
LIST_LEN = {"none": 0, "quiet": 2, "normal": 4, "viral": 10}


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return float(s[m]) if n % 2 else (s[m - 1] + s[m]) / 2.0


def theil_sen(ys):
    """Median of pairwise slopes of ys against 0..n-1."""
    n = len(ys)
    if n < 2:
        return 0.0
    slopes = [(ys[j] - ys[i]) / (j - i) for i in range(n) for j in range(i + 1, n)]
    return median(slopes)


def num(v, default=0.0):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return default
    if v != v or v in (float("inf"), float("-inf")):
        return default
    return float(v)


def platform_drift(games):
    """Median 7-day over 7-day log change of the established games."""
    vals = []
    for g in games:
        d = g["daily"]
        if g["visits"] >= ELIGIBLE and g["age"] > 60 and len(d) >= 14:
            vals.append(math.log((sum(d[-7:]) + 1.0) / (sum(d[-14:-7]) + 1.0)))
    return median(vals) if vals else 0.0


def week_kind(drift):
    if drift < NONE_BELOW:
        return "none"
    if drift < QUIET_BELOW:
        return "quiet"
    if drift > VIRAL_ABOVE:
        return "viral"
    return "normal"


def projection(level, rate, days=30, damp=0.93):
    """Visits over the next `days` if the daily level grows at a damped log rate."""
    total = 0.0
    lg = 0.0
    r = max(-0.5, min(0.5, rate))
    for _ in range(days):
        r *= damp
        lg += r
        total += level * math.exp(lg)
    return total


def features(g, drift):
    d = g["daily"]
    visits = g["visits"]
    age = g["age"]
    released = d[-min(len(d), max(1, age)):] if d else [0]
    logs = [math.log1p(x) for x in released]
    last3 = released[-3:]
    m3 = sum(last3) / len(last3)
    earlier = released[:-3]
    m_early = sum(earlier) / len(earlier) if earlier else m3
    slope = theil_sen(logs)
    slope7 = theil_sen(logs[-7:])
    peak = max(released)
    peak_i = released.index(peak)
    need = max(1.0, TARGET - visits)
    proj = projection(m3, slope7 if len(logs) >= 4 else slope)
    return [
        math.log1p(visits),
        math.log1p(m3),
        slope,
        slope7,
        (peak + 1.0) / (median(released) + 1.0),
        float(len(released) - 1 - peak_i),
        math.log(max(1, age)),
        1.0 if age <= 5 else 0.0,
        g["favorites"] / max(1.0, visits),
        g["session"],
        math.log(need),
        drift,
        drift * slope,
        math.log1p(proj) - math.log(need),
        (released[-1] + 1.0) / (peak + 1.0),
        math.log((m3 + 1.0) / (m_early + 1.0)),
    ]


def clean_games(snap):
    out = []
    seen = set()
    games = snap.get("games") if isinstance(snap, dict) else None
    if not isinstance(games, list):
        return out
    for g in games:
        if not isinstance(g, dict):
            continue
        gid = g.get("id")
        if not isinstance(gid, str) or gid in seen:
            continue
        raw = g.get("daily_visits")
        daily = [max(0.0, num(x)) for x in raw] if isinstance(raw, list) else []
        visits = num(g.get("visits"), -1.0)
        if visits < 0:
            continue
        seen.add(gid)
        out.append({
            "id": gid,
            "visits": visits,
            "favorites": max(0.0, num(g.get("favorites"))),
            "session": num(g.get("avg_session_min")),
            "age": int(max(1.0, num(g.get("days_since_release"), 1.0))),
            "daily": daily or [0.0],
        })
    return out


def tree_value(t, x):
    while isinstance(t, list):
        t = t[2] if x[t[0]] <= t[1] else t[3]
    return t


def predict(model, x):
    return model["base"] + model["lr"] * sum(tree_value(t, x) for t in model["trees"])


def load_model():
    with open(os.path.join(HERE, "weights.json"), encoding="utf-8") as f:
        return json.load(f)


def rank(snap, model):
    games = clean_games(snap)
    drift = platform_drift(games)
    k = LIST_LEN[week_kind(drift)]
    scored = []
    for g in games:
        if g["visits"] >= ELIGIBLE:
            continue
        x = features(g, drift)
        if not model:
            s = x[13]
        elif model.get("minus_need", True):
            s = predict(model, x) - x[10]
        else:
            s = predict(model, x)
        scored.append((-s, g["id"]))
    scored.sort()
    return [gid for _, gid in scored[:k]]


def solve(path, model):
    with open(path, "rb") as f:
        snap = json.loads(f.read().decode("utf-8-sig"))
    return rank(snap, model)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        model = load_model()
    except Exception:
        model = None
    try:
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    except OSError:
        names = []
    for name in names:
        ranked = []
        try:
            ranked = solve(os.path.join(in_dir, name), model)
        except Exception:
            ranked = []
        try:
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, name[:-3] + ".out"), "w", encoding="utf-8") as f:
                f.write(json.dumps({"ranked": ranked}) + "\n")
        except OSError as e:
            sys.stderr.write("cannot write %s: %s\n" % (name, e))


if __name__ == "__main__":
    main()
