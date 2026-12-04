#!/usr/bin/env python3
"""Undervisited Radar: rank games likely to break out (reach 100k visits in 30 days).

Ensemble of a logistic model and a ridge model on log(final visits), fitted on the
12 public practice snapshots. Platform drift gates none-weeks to an empty list;
a seeded Monte Carlo picks the list length that maximises expected points under
the competition's scoring formula. Standard library only, deterministic.
"""
import json
import math
import os
import random

WL = 0.65
LOG_W = [-0.029124, 0.213353, 0.196476, 0.230598, -0.186335, -0.125441, -0.208266, -0.018955, -0.178686, 0.059887, -0.008837, -0.128599, 0.140966, 0.312193, 0.208598, 0.178639, -0.011604, 0.55419, -0.105023, 0.245388, -0.5586, -0.062619, -0.277023, 0.233621, 0.180647, 0.256095, 0.069983, 0.013193, 0.102108, 0.175048, -0.119407, -0.146056, -0.015053, -0.074125, -0.382899, 0.412914, -0.058938, -0.084835, -0.012661, -0.106179, 0.216321, 0.010307]
LOG_B = -4.772687
LOG_MU = [8.060291, 4.712229, 4.624823, 4.445359, 0.123526, 0.179148, 0.120367, 0.085605, 0.099921, 0.07643, 0.086619, 0.333829, -2.166498, 0.052467, 4.968955, 13.89871, 2.800747, 0.626185, 0.420215, 0.430046, 3.572775, 0.256344, 0.852258, 0.003159, 0.009165, -0.006006, 0.231825, 0.196323, 80.088611, 0.014585, 0.106128, 0.354713, 0.867821, 0.021513, 48.803478, 0.072258, 0.248624, 1.149605, 0.109277, 0.019602, 0.180841, 0.186553]
LOG_SD = [1.31499, 1.546112, 1.50224, 1.429476, 0.204319, 0.414739, 0.203491, 0.127134, 0.167301, 0.102326, 0.123032, 0.70814, 1.479573, 0.029847, 1.41451, 7.748136, 2.470431, 0.212581, 0.362476, 0.179721, 1.581743, 0.436614, 0.287697, 0.018441, 0.013157, 0.007542, 0.453834, 0.414922, 272.535199, 0.089068, 0.191629, 0.789715, 0.8429, 0.054908, 19.12559, 0.258915, 0.525848, 0.490516, 0.23241, 0.102529, 0.246348, 0.988997]
RID_W = [-0.122218, 0.272255, -0.400126, 0.133476, -0.525986, -0.308898, -0.524665, -0.059197, -0.028072, 0.153564, -0.231496, -0.176493, 1.559827, 0.072714, 0.05848, 0.087454, 0.059749, 0.264676, -0.07514, 0.069896, -0.065761, 0.039783, -0.538474, -0.038214, -0.044523, -0.015768, 0.100235, -0.032945, 0.0354, 0.044868, -0.021765, -0.032178, -0.101014, 0.269428, -0.204679, -0.05346, -0.010998, -0.270485, 0.048579, -0.034746, 0.079111, 0.144456]
RID_B = 9.04955
RID_MU = LOG_MU
RID_SD = LOG_SD
RID_SIGMA = 0.494343

W = [1.0 / math.log2(i + 1) for i in range(1, 11)]
CUM = [0.0]
for _w in W:
    CUM.append(CUM[-1] + _w)


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def median(xs):
    if not xs:
        return 0.0
    s = sorted(xs)
    m = len(s) // 2
    if len(s) % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def log_slope(d):
    n = len(d)
    if n < 2:
        return 0.0
    xm = (n - 1) / 2.0
    ys = [math.log(x + 1.0) for x in d]
    ym = mean(ys)
    den = 0.0
    num = 0.0
    for i in range(n):
        den += (i - xm) ** 2
        num += (i - xm) * (ys[i] - ym)
    return num / den if den > 0 else 0.0


def daily_of(g):
    d = g.get("daily_visits") or []
    out = []
    for x in d:
        try:
            out.append(float(x))
        except (TypeError, ValueError):
            out.append(0.0)
    return out


def platform_drift(games):
    slopes = []
    for g in games:
        d = daily_of(g)
        if len(d) >= 7 and (g.get("days_since_release") or 0) >= 30 and mean(d) >= 15:
            slopes.append(log_slope(d))
    if not slopes:
        for g in games:
            d = daily_of(g)
            if len(d) >= 7:
                slopes.append(log_slope(d))
    return median(slopes)


def project(v, r3, slope, drift, half_life):
    base = max(r3, 0.5)
    proj = 0.0
    for t in range(1, 31):
        gt = drift + (slope - drift) * (0.5 ** (t / half_life))
        gt = min(max(gt, -0.5), 0.5)
        proj += base * math.exp(gt * t)
    return (v + proj) / 100000.0


def features(g, drift):
    d = daily_of(g)
    v = float(g.get("visits") or 0)
    fav = float(g.get("favorites") or 0)
    sess = float(g.get("avg_session_min") or 0)
    age = float(g.get("days_since_release") or 1)
    if not d:
        d = [0.0]
    n = len(d)
    last7 = d[-7:]
    last3 = d[-3:]
    first7 = d[:7]
    r7 = mean(last7)
    r3 = mean(last3)
    r14 = mean(d)
    r_first = mean(first7)
    sl = log_slope(d)
    sl7 = log_slope(last7)
    need = max((100000.0 - v) / 30.0, 1.0)
    proj_ratio = project(v, r3, sl, drift, 7.0)
    fav_share = fav / max(v, 1.0)
    mx = max(d)
    spike = mx / (r14 + 1.0)
    fade = r3 / (mx + 1.0)
    argmax_recency = (n - 1 - d.index(mx)) / max(n - 1, 1)
    ups = sum(1 for i in range(max(1, n - 7), n) if d[i] > d[i - 1]) / max(min(7, n - 1), 1)
    stay = fav_share * 10.0 + sess / 10.0
    nz = [x for x in d if x > 0]
    sl_nz = log_slope(nz) if len(nz) >= 2 else sl
    t_need = 60.0
    if r3 > 0 and sl_nz > 0.005:
        t_need = 0.0 if need <= r3 else min(math.log(need / r3) / sl_nz, 60.0)
    proj14 = project(v, r3, sl_nz, drift, 14.0)
    return [
        math.log1p(v), math.log1p(r3), math.log1p(r7), math.log1p(r14),
        sl, sl7, sl - drift,
        r7 / need, r3 / need, math.log1p(r7 / need), math.log1p(r3 / need),
        proj_ratio, math.log(max(proj_ratio, 1e-6)),
        fav_share, math.log1p(fav), sess,
        spike, fade, argmax_recency, ups,
        math.log(age), 1.0 if age < 14 else 0.0, min(age, 14) / 14.0,
        drift, max(drift, 0.0), min(drift, 0.0),
        sl * stay, (r3 / need) * stay,
        r3 / (r_first + 1.0),
        sl * drift * 20.0, (r3 / need) * (1.0 + drift * 20.0),
        proj_ratio * (1.0 + drift * 10.0), fav_share * sess,
        math.log1p(max(r3 / need, 0.0)) * sl,
        t_need, 1.0 if t_need < 10 else 0.0, proj14,
        r3 / (r7 + 1.0), d[-1] / need, sl_nz,
        math.log1p(max(proj14, 0.0)), min(sl_nz, 0.3) * 10.0,
    ]


def breakout_prob(x):
    z = LOG_B
    for i in range(len(LOG_W)):
        z += LOG_W[i] * (x[i] - LOG_MU[i]) / LOG_SD[i]
    z = min(max(z, -30.0), 30.0)
    p_log = 1.0 / (1.0 + math.exp(-z))
    mu = RID_B
    for i in range(len(RID_W)):
        mu += RID_W[i] * (x[i] - RID_MU[i]) / RID_SD[i]
    zz = (mu - math.log(100000.0)) / RID_SIGMA
    p_rid = 0.5 * (1.0 + math.erf(zz / math.sqrt(2.0)))
    return WL * p_log + (1.0 - WL) * p_rid


def q_none_of(drift):
    return 1.0 / (1.0 + math.exp((drift + 0.012) * 260.0))


def choose_L(probs, drift):
    # Seeded Monte Carlo over the exact points formula. Breakout-week draws are
    # conditioned on at least one breakout (the simulation keeps a week only
    # when its breakout count falls in its kind's range). Sims are drawn once
    # and reused for every candidate list length via prefix earnings.
    rng = random.Random(777)
    sims = 1500
    q = q_none_of(drift)
    max_l = min(10, len(probs))
    tail = [p for p in probs if p >= 0.0002]
    if len(tail) < max_l:
        tail = probs[:max_l]
    sim_data = []
    for _ in range(sims):
        if rng.random() < q:
            sim_data.append(None)
            continue
        hits = None
        nt = 0
        for _try in range(6):
            hits = [1 if rng.random() < p else 0 for p in tail]
            nt = sum(hits)
            if nt >= 1:
                break
        if nt < 1:
            sim_data.append(None)
            continue
        pref = [0.0]
        for i in range(max_l):
            pref.append(pref[-1] + (W[i] if i < len(hits) and hits[i] else 0.0))
        sim_data.append((nt, pref))
    best_l, best_val = 0, -1.0
    for L in range(max_l + 1):
        total = 0.0
        for entry in sim_data:
            if entry is None:
                total += 5.0 if L == 0 else 0.0
                continue
            if L == 0:
                continue
            nt, pref = entry
            sc = pref[L] / CUM[max(L, min(nt, 10))]
            total += 2 * (sc >= 0.2) + 2 * (sc >= 0.4) + 2 * (sc >= 0.6)
        val = total / sims
        if val > best_val:
            best_val, best_l = val, L
    return best_l


def solve_snapshot(snap):
    games = snap.get("games") or []
    if not isinstance(games, list) or not games:
        return []
    drift = platform_drift(games)
    scored = []
    for g in games:
        if not isinstance(g, dict):
            continue
        gid = g.get("id")
        if not isinstance(gid, str):
            continue
        try:
            v = float(g.get("visits") or 0)
        except (TypeError, ValueError):
            continue
        if v >= 25000:
            continue
        scored.append((gid, breakout_prob(features(g, drift))))
    if not scored:
        return []
    scored.sort(key=lambda t: (-t[1], t[0]))
    if drift <= -0.012:
        return []
    probs = [p for _, p in scored]
    L = choose_L(probs, drift)
    return [gid for gid, _ in scored[:L]]


def main():
    indir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    outdir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        names = sorted(os.listdir(indir))
    except OSError:
        names = []
    cases = [n for n in names if n.endswith(".in")]
    if not cases:
        cases = [n for n in names if os.path.isfile(os.path.join(indir, n))]
    try:
        os.makedirs(outdir, exist_ok=True)
    except OSError:
        pass
    for name in cases:
        stem = name[:-3] if name.endswith(".in") else name
        ranked = []
        try:
            with open(os.path.join(indir, name), encoding="utf-8-sig") as f:
                snap = json.load(f)
            ranked = solve_snapshot(snap)
        except Exception:
            ranked = []
        try:
            with open(os.path.join(outdir, stem + ".out"), "w", encoding="utf-8") as f:
                f.write(json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")
        except OSError:
            pass


if __name__ == "__main__":
    main()
