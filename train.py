"""Fit weights.json (gradient-boosted regression trees) from the practice snapshots.

  python train.py [--kit DIR]            fit on all 12 snapshots, write weights.json
  python train.py --loso [--kit DIR]     leave-one-snapshot-out evaluation
"""
import argparse
import bisect
import json
import math
import os

import main as radar

DEFAULT_KIT = os.path.join(os.path.dirname(radar.HERE),
                           "u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-kit")
SNAPSHOTS = ["p%02d" % i for i in range(1, 13)]


def load_snapshot(kit, sid):
    with open(os.path.join(kit, "examples", "input", sid + ".in"), encoding="utf-8") as f:
        snap = json.load(f)
    with open(os.path.join(kit, "examples", "reference", sid + ".out"), encoding="utf-8") as f:
        ref = json.load(f)
    return snap, ref


def rows_of(snap, ref):
    games = radar.clean_games(snap)
    drift = radar.platform_drift(games)
    rows = []
    for g in games:
        if g["visits"] >= radar.ELIGIBLE:
            continue
        gain = max(0.0, ref["outcomes"][g["id"]] - g["visits"])
        rows.append((radar.features(g, drift), math.log1p(gain)))
    return rows


# ---------------------------------------------------------------- boosting

def quantile_thresholds(values, bins):
    s = sorted(set(values))
    if len(s) <= 1:
        return []
    if len(s) <= bins:
        cuts = [(s[i] + s[i + 1]) / 2.0 for i in range(len(s) - 1)]
    else:
        srt = sorted(values)
        n = len(srt)
        cuts = sorted(set(srt[min(n - 1, (n * q) // bins)] for q in range(1, bins)))
        cuts = [c for c in cuts if c < s[-1]]
    return [float("%.6g" % c) for c in cuts]


def best_split(idx, grad, binned, thresholds, lam, min_leaf):
    """Best (gain, feature, bin) over histogram bins for the rows idx."""
    g_tot = sum(grad[i] for i in idx)
    n_tot = len(idx)
    parent = g_tot * g_tot / (n_tot + lam)
    best = (0.0, None, None)
    for f, thr in enumerate(thresholds):
        nb = len(thr) + 1
        if nb < 2:
            continue
        hg = [0.0] * nb
        hn = [0] * nb
        col = binned[f]
        for i in idx:
            b = col[i]
            hg[b] += grad[i]
            hn[b] += 1
        gl = 0.0
        nl = 0
        for b in range(nb - 1):
            gl += hg[b]
            nl += hn[b]
            nr = n_tot - nl
            if nl < min_leaf or nr < min_leaf:
                continue
            gr = g_tot - gl
            gain = gl * gl / (nl + lam) + gr * gr / (nr + lam) - parent
            if gain > best[0] + 1e-12:
                best = (gain, f, b)
    return best


def build_tree(idx, grad, binned, thresholds, depth, lam, min_leaf):
    if depth > 0 and len(idx) >= 2 * min_leaf:
        gain, f, b = best_split(idx, grad, binned, thresholds, lam, min_leaf)
        if f is not None:
            col = binned[f]
            left = [i for i in idx if col[i] <= b]
            right = [i for i in idx if col[i] > b]
            return [f, thresholds[f][b],
                    build_tree(left, grad, binned, thresholds, depth - 1, lam, min_leaf),
                    build_tree(right, grad, binned, thresholds, depth - 1, lam, min_leaf)]
    return round(sum(grad[i] for i in idx) / (len(idx) + lam), 6)


def fit(rows, n_trees=300, depth=2, lr=0.05, lam=5.0, min_leaf=10, bins=32):
    xs = [r[0] for r in rows]
    ys = [r[1] for r in rows]
    n = len(rows)
    nf = len(xs[0])
    thresholds = [quantile_thresholds([x[f] for x in xs], bins) for f in range(nf)]
    binned = [[bisect.bisect_left(thresholds[f], x[f]) for x in xs] for f in range(nf)]
    base = round(sum(ys) / n, 6)
    pred = [base] * n
    trees = []
    idx = list(range(n))
    for _ in range(n_trees):
        grad = [ys[i] - pred[i] for i in range(n)]
        t = build_tree(idx, grad, binned, thresholds, depth, lam, min_leaf)
        trees.append(t)
        for i in range(n):
            pred[i] += lr * radar.tree_value(t, xs[i])
    return {"base": base, "lr": lr, "trees": trees}


# ---------------------------------------------------------------- scoring

def score(picks, breakouts):
    """The rules' score: discounted hits over the ideal for max(len picks, breakouts<=10)."""
    truth = set(breakouts)
    if not truth:
        return 1.0 if not picks else 0.0
    got = sum(1.0 / math.log2(i + 2) for i, p in enumerate(picks) if p in truth)
    denom_n = max(len(picks), min(10, len(truth)))
    return got / sum(1.0 / math.log2(i + 2) for i in range(denom_n))


def loso(kit, params):
    data = {sid: load_snapshot(kit, sid) for sid in SNAPSHOTS}
    rows = {sid: rows_of(*data[sid]) for sid in SNAPSHOTS}
    results = []
    for sid in SNAPSHOTS:
        train_rows = [r for s in SNAPSHOTS if s != sid for r in rows[s]]
        model = fit(train_rows, **params)
        snap, ref = data[sid]
        picks = radar.rank(snap, model)
        sc = score(picks, ref["breakouts"])
        kind = radar.week_kind(radar.platform_drift(radar.clean_games(snap)))
        results.append((sid, kind, len(ref["breakouts"]), sc))
        print("%s %-6s breakouts=%2d picks=%2d score=%.3f" % (sid, kind, len(ref["breakouts"]), len(picks), sc),
              flush=True)
    passed = sum(1 for r in results if r[3] >= 0.4 - 1e-9)
    bw = [r for r in results if r[2] > 0]
    print("all 12 pass@0.4: %d/12" % passed)
    for bar in (0.2, 0.4, 0.6):
        print("breakout weeks pass@%.1f: %d/%d" % (bar, sum(1 for r in bw if r[3] >= bar - 1e-9), len(bw)))
    print("mean score over breakout weeks: %.3f" % (sum(r[3] for r in bw) / len(bw)))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", default=DEFAULT_KIT)
    ap.add_argument("--loso", action="store_true")
    ap.add_argument("--trees", type=int, default=300)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--lam", type=float, default=5.0)
    ap.add_argument("--min-leaf", type=int, default=10)
    ap.add_argument("--bins", type=int, default=32)
    a = ap.parse_args()
    params = dict(n_trees=a.trees, depth=a.depth, lr=a.lr, lam=a.lam, min_leaf=a.min_leaf, bins=a.bins)
    if a.loso:
        loso(a.kit, params)
        return
    rows = [r for sid in SNAPSHOTS for r in rows_of(*load_snapshot(a.kit, sid))]
    model = fit(rows, **params)
    with open(os.path.join(radar.HERE, "weights.json"), "w", encoding="utf-8") as f:
        f.write(json.dumps(model, separators=(",", ":")))
    print("wrote weights.json: %d rows, %d trees" % (len(rows), len(model["trees"])))


if __name__ == "__main__":
    main()
