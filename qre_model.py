#!/usr/bin/env python3
"""
qre_model.py - executable feasibility model for quantum attacks (RSA, ECC).

Surface-code resource model with CCZ/magic-state factories and optional dense
("yoked") cold storage. One engine, several published designs as parameter sets.

    python qre_model.py            # runs everything, writes outputs to ./out

Provenance of every design parameter is in the DESIGNS section. Parameters marked
FIT were tuned to a published headline number, so they are NOT validations.
"""
import json, math, os, sys
from dataclasses import dataclass, replace
import numpy as np
from scipy.stats import binom

# ----------------------------------------------------------------- constants
P_TH = 1e-2          # surface-code threshold (Fowler et al.)
A_PRE = 0.1          # logical error prefactor: p_L = A (p/p_th)^((d+1)/2) per round
HOUR, DAY = 3600.0, 86400.0
D_GRID = np.arange(3, 101, 2)
NF_GRID = np.unique(np.round(np.geomspace(1, 3000, 70)).astype(int))


@dataclass(frozen=True)
class Hardware:
    p: float = 1e-3          # physical error rate
    t_cycle: float = 1e-6    # surface-code cycle time (s)
    t_react: float = 10e-6   # classical reaction time (s)


@dataclass(frozen=True)
class Design:
    name: str
    toffolis: float          # Toffoli count per shot
    ccz_states: float        # CCZ states consumed per shot
    depth: float             # reaction-limited depth per shot
    hot_tiles: float         # data + routing patches (tiles of 2(d+1)^2 qubits)
    cold_logical: float = 0.0   # logical qubits in dense storage
    cold_cost: float = 0.318    # qubits per cold logical / qubits per hot tile
    cold_err: float = 0.1       # cold per-round error relative to a hot patch
    fac_tiles: float = 120.0    # tiles per factory
    fac_cycles: float = 93.5    # code cycles per CCZ per factory
    fac_d: int = None           # fixed factory distance (None -> same d as compute)
    fac_err_ref: float = 2.13e-11   # distilled CCZ error at p = 1e-3
    fac_err_exp: float = 3.0        # ASSUMED scaling of CCZ error with p
    shots_needed: float = 1.0   # successful shots required
    other_phys: float = 0.0


# ------------------------------------------------------------------- engine
def evaluate(des, hw, D=D_GRID, NF=NF_GRID):
    """Vectorised over distance d (rows) and factory count (columns)."""
    d = np.asarray(D, float)[:, None]
    nf = np.asarray(NF, float)[None, :]
    t_run = np.maximum(des.depth * hw.t_react,
                       des.ccz_states * des.fac_cycles * hw.t_cycle / nf)
    tile = 2.0 * (d + 1) ** 2
    ftile = tile if des.fac_d is None else 2.0 * (des.fac_d + 1) ** 2
    q = (des.hot_tiles * tile + des.cold_logical * des.cold_cost * tile
         + nf * des.fac_tiles * ftile + des.other_phys)
    pl = A_PRE * (hw.p / P_TH) ** ((d + 1) / 2)
    rounds = t_run / hw.t_cycle
    rate_topo = rounds * pl * (des.hot_tiles + nf * des.fac_tiles
                               + des.cold_logical * des.cold_err)
    eps = des.fac_err_ref * (hw.p / 1e-3) ** des.fac_err_exp
    rate_dist = des.ccz_states * eps
    s = np.exp(-(rate_topo + rate_dist))
    shape = s.shape
    return dict(q=np.broadcast_to(q, shape), t_run=np.broadcast_to(t_run, shape), s=s,
                topo=1 - np.exp(-rate_topo),
                dist=np.broadcast_to(1 - np.exp(-rate_dist), shape),
                D=np.asarray(D), NF=np.asarray(NF))


def point(des, hw, d, nf):
    ev = evaluate(des, hw, [d], [nf])
    g = {k: float(v[0, 0]) for k, v in ev.items() if k in ("q", "t_run", "s", "topo", "dist")}
    g["exp_runtime"] = des.shots_needed * g["t_run"] / g["s"]
    return g


def search(designs, hw, t_max, p_min, q_avail=np.inf):
    """Cheapest config (fewest qubits) that finishes within t_max with prob >= p_min
    using repeated shots; None if nothing fits within q_avail."""
    best = None
    for des in designs:
        ev = evaluate(des, hw)
        k = np.floor(t_max / ev["t_run"]).astype(np.int64)
        m = int(math.ceil(des.shots_needed - 1e-9))
        prob = binom.sf(m - 1, k, ev["s"])
        ok = (prob >= p_min) & (ev["q"] <= q_avail)
        if not ok.any():
            continue
        qq = np.where(ok, ev["q"], np.inf)
        i, j = np.unravel_index(np.argmin(qq), qq.shape)
        cand = dict(design=des.name, d=int(ev["D"][i]), n_fac=int(ev["NF"][j]),
                    qubits=float(qq[i, j]), t_run=float(ev["t_run"][i, j]),
                    shot_success=float(ev["s"][i, j]), prob=float(prob[i, j]),
                    exp_runtime=des.shots_needed * float(ev["t_run"][i, j]) / float(ev["s"][i, j]))
        if best is None or cand["qubits"] < best["qubits"]:
            best = cand
    return best


def feasible(designs, hw, q_avail, t_max, p_min):
    """THE yes/no function. Returns (bool, config-or-None)."""
    cfg = search(designs, hw, t_max, p_min, q_avail)
    return cfg is not None, cfg


def min_qubits(designs, hw, t_max, p_min):
    cfg = search(designs, hw, t_max, p_min)
    return None if cfg is None else cfg["qubits"]


def max_p(designs, hw, q_avail, t_max, p_min):
    lo, hi = 1e-6, 9.9e-3
    if not feasible(designs, replace(hw, p=lo), q_avail, t_max, p_min)[0]:
        return float("nan")
    if feasible(designs, replace(hw, p=hi), q_avail, t_max, p_min)[0]:
        return hi
    for _ in range(28):
        mid = math.sqrt(lo * hi)
        if feasible(designs, replace(hw, p=mid), q_avail, t_max, p_min)[0]:
            lo = mid
        else:
            hi = mid
    return lo


def volume_optimal(designs, hw):
    """Design minimising qubits x expected total runtime (spacetime volume)."""
    best = None
    for des in designs:
        ev = evaluate(des, hw)
        vol = ev["q"] * des.shots_needed * ev["t_run"] / np.maximum(ev["s"], 1e-12)
        i, j = np.unravel_index(np.argmin(vol), vol.shape)
        c = point(des, hw, int(ev["D"][i]), int(ev["NF"][j]))
        c.update(design=des.name, d=int(ev["D"][i]), n_fac=int(ev["NF"][j]), vol=float(vol[i, j]))
        if best is None or c["vol"] < best["vol"]:
            best = c
    return best


# ------------------------------------------------------------------ designs
N = 2048
# GE21: Gidney & Ekera 2021. All inputs are published (Table 1/2/3, Sec 2).
GE21 = Design(
    name="GE21", toffolis=2.7e9, ccz_states=3.0e9,
    depth=500 * N**2 + N**2 * math.log2(N),      # measurement depth formula
    hot_tiles=226 * 63 - 28 * 120,               # published 226x63 grid minus 28 factories
    fac_tiles=120, fac_cycles=5.5 * 17, fac_d=17, fac_err_ref=6.4e-2 / 3.0e9,
    shots_needed=1.0)

# Gidney 2025. Published: 897,864 qubits, 1,399 logical (1,280 cold yoked),
# d=25, 6 cultivation factories (3x4 tiles), 6.5e9 Toffoli, 12.07 h/shot, 9.2 shots.
# FIT: hot_tiles (single residual so qubits = 897,864); depth (inferred from 12.07 h/shot,
# assuming reaction-limited). Success probability is the only unfitted check.
G25 = Design(
    name="G25", toffolis=6.5e9, ccz_states=6.5e9,
    depth=12.07 * HOUR / 10e-6,
    hot_tiles=185, cold_logical=1280, cold_cost=430 / 1352, cold_err=0.1,
    fac_tiles=12, fac_cycles=14.7, fac_d=None, fac_err_ref=1e-12, shots_needed=9.2)

RSA_DESIGNS = [GE21, G25]


def ecc_design(logical, toffolis, f_cold):
    """ROUGH. Babbush et al 2026 counts on a Gidney-2025-style layout. f_cold, the
    fraction of logical qubits held in dense storage, is ASSUMED (script is RSA-specific)."""
    return Design(
        name=f"ECC-256 ({logical:.0f}q/{toffolis/1e6:.0f}M, cold={f_cold:.0%})",
        toffolis=toffolis, ccz_states=toffolis, depth=0.67 * toffolis,
        hot_tiles=(1 - f_cold) * logical * 1.41, cold_logical=f_cold * logical,
        cold_cost=430 / 1352, fac_tiles=12, fac_cycles=14.7, fac_d=None,
        fac_err_ref=1e-12, shots_needed=1.0)


# ---------------------------------------------------------------- validation
PUBLISHED = {
    "GE21": dict(qubits=20e6, exp_runtime=0.31 * DAY, title_runtime=8 * HOUR, success=0.69, d=27, nf=28),
    "G25": dict(qubits=897_864, exp_runtime=4.96 * DAY, success=0.933, d=25, nf=6),
}


def validation():
    rows = []
    for des in RSA_DESIGNS:
        pub = PUBLISHED[des.name]
        m = point(des, Hardware(), pub["d"], pub["nf"])
        rows.append(dict(
            design=des.name, d=pub["d"], n_fac=pub["nf"],
            qubits_model=m["q"], qubits_pub=pub["qubits"],
            runtime_model_h=m["exp_runtime"] / HOUR, runtime_pub_h=pub["exp_runtime"] / HOUR,
            success_model=m["s"], success_pub=pub["success"],
            topo_fail_model=m["topo"], distill_fail_model=m["dist"],
            qubits_err=m["q"] / pub["qubits"] - 1,
            runtime_err=m["exp_runtime"] / pub["exp_runtime"] - 1,
            success_err_pts=100 * (m["s"] - pub["success"]),
            fit_note={"GE21": "inputs published; nothing fitted",
                      "G25": "qubits and runtime calibrated; success independently checked"}[des.name]))
    return rows


SCHEMA = [  # same columns for every study; None = not extracted from the paper
    dict(study="Gidney-Ekera 2021", p=1e-3, code="surface (CCZ distillation)", t_cycle_us=1, t_react_us=10,
         connectivity="2D nearest-neighbour grid", qubits=20e6, runtime="~8 h (0.31 d expected)",
         logical=6189, toffoli=2.7e9, d=27),
    dict(study="Gidney 2025", p=1e-3, code="surface + yoked cold storage + cultivation", t_cycle_us=1, t_react_us=10,
         connectivity="2D nearest-neighbour grid", qubits=897_864, runtime="~4.96 d (<1 week)",
         logical=1399, toffoli=6.5e9, d=25),
    dict(study="Webster et al 2026 (Pinnacle)", p=1e-3, code="generalised-bicycle qLDPC", t_cycle_us=1, t_react_us=10,
         connectivity="quasi-local, block-scale interactions", qubits="<100,000 (~1e5)", runtime="~1 month",
         logical=None, toffoli=None, d=None),
]


# ------------------------------------------------------------------ analysis
def frontiers(outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})
    cols = ["#2a6fbb", "#d9822b", "#2f9e6e", "#8a5cc2"]
    hw0, PMIN = Hardware(), 0.9
    res = {}

    # A: min qubits vs p
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ps = np.geomspace(1e-4, 8e-3, 36)
    for c, (lab, T) in zip(cols, [("1 day", DAY), ("1 week", 7 * DAY), ("30 days", 30 * DAY)]):
        y = [min_qubits(RSA_DESIGNS, replace(hw0, p=p), T, PMIN) or np.nan for p in ps]
        ax.plot(ps, y, color=c, lw=2, label=f"runtime <= {lab}")
        res[f"A_{lab}"] = [[float(a), None if np.isnan(b) else float(b)] for a, b in zip(ps, y)]
    ax.set(xscale="log", yscale="log", xlabel="physical error rate p", ylabel="minimum physical qubits",
           title="RSA-2048: minimum qubits vs error rate (success >= 90%)")
    ax.axvline(P_TH, color="grey", ls=":"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{outdir}/frontier_qubits_vs_p.png", dpi=160); plt.close(fig)

    # B: min qubits vs runtime, with published points
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    Ts = np.geomspace(HOUR, 365 * DAY, 44)
    for c, p in zip(cols, [1e-3, 3e-4]):
        y = [min_qubits(RSA_DESIGNS, replace(hw0, p=p), T, PMIN) or np.nan for T in Ts]
        ax.plot(Ts / DAY, y, color=c, lw=2, label=f"model envelope, p={p:g}")
        res[f"B_p{p:g}"] = [[float(a / DAY), None if np.isnan(b) else float(b)] for a, b in zip(Ts, y)]
    for des, c in zip(RSA_DESIGNS, ["#999999", "#555555"]):
        y = [min_qubits([des], hw0, T, PMIN) or np.nan for T in Ts]
        ax.plot(Ts / DAY, y, color=c, lw=1, ls="--", label=f"{des.name} design alone, p=1e-3")
    pubs = [("GE21", 0.31, 20e6), ("Gidney25", 4.96, 897_864), ("Webster26 (qLDPC)", 30, 1e5)]
    ax.scatter([a for _, a, _ in pubs], [b for _, _, b in pubs], color="black", zorder=5, s=28)
    for n, a, b in pubs:
        ax.annotate(n, (a, b), textcoords="offset points", xytext=(6, 5), fontsize=8)
    ax.set(xscale="log", yscale="log", xlabel="allowed runtime (days)", ylabel="minimum physical qubits",
           title="RSA-2048: qubits vs runtime (points = published)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(f"{outdir}/frontier_qubits_vs_runtime.png", dpi=160); plt.close(fig)

    # C: max tolerable p vs available qubits
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    Qs = np.geomspace(1e5, 5e7, 30)
    for c, (lab, T) in zip(cols, [("1 day", DAY), ("1 week", 7 * DAY), ("30 days", 30 * DAY)]):
        y = [max_p(RSA_DESIGNS, hw0, Q, T, PMIN) for Q in Qs]
        ax.plot(Qs, y, color=c, lw=2, label=f"runtime <= {lab}")
        res[f"C_{lab}"] = [[float(a), None if np.isnan(b) else float(b)] for a, b in zip(Qs, y)]
    ax.set(xscale="log", yscale="log", xlabel="available physical qubits", ylabel="maximum tolerable p",
           title="RSA-2048: max error rate vs qubit budget (success >= 90%)")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{outdir}/frontier_maxp_vs_qubits.png", dpi=160); plt.close(fig)
    return res


def sensitivity_oat(designs=RSA_DESIGNS, factor=2.0, base=None):
    """One-at-a-time log-elasticities d ln(out)/d ln(in) at the volume-optimal design."""
    base = base or Hardware()
    out = {}
    for name, key in [("p", "p"), ("cycle time", "t_cycle"), ("reaction time", "t_react")]:
        lo = volume_optimal(designs, replace(base, **{key: getattr(base, key) / factor}))
        hi = volume_optimal(designs, replace(base, **{key: getattr(base, key) * factor}))
        span = math.log(factor * factor)
        out[name] = dict(
            qubits=math.log(hi["q"] / lo["q"]) / span,
            exp_runtime=math.log(hi["exp_runtime"] / lo["exp_runtime"]) / span,
            failure=math.log(max(1 - hi["s"], 1e-12) / max(1 - lo["s"], 1e-12)) / span,
            design_lo=lo["design"], design_hi=hi["design"])
    # available qubits: fastest expected runtime that fits in Q
    Q0 = 2e6
    def fastest(Q):
        best = None
        for des in designs:
            ev = evaluate(des, base)
            e = des.shots_needed * ev["t_run"] / np.maximum(ev["s"], 1e-300)
            e = np.where((ev["q"] <= Q) & (ev["s"] > 0.05), e, np.inf)
            v = e.min()
            best = v if best is None else min(best, v)
        return best
    a, b = fastest(Q0 / factor), fastest(Q0 * factor)
    out["available qubits (2M)"] = dict(
        qubits=float("nan"),
        exp_runtime=(math.log(b / a) / math.log(factor * factor)) if np.isfinite(a) and np.isfinite(b) else float("nan"),
        failure=float("nan"), design_lo="-", design_hi="-")
    return out


def sensitivity_morris(designs=RSA_DESIGNS, N=40, cap=1e9):
    from SALib.sample import morris as ms
    from SALib.analyze import morris as ma
    problem = dict(num_vars=4, names=["p", "cycle time", "reaction time", "allowed runtime"],
                   bounds=[[-3.7, -2.7], [-6.5, -5.5], [-5.5, -4.5], [math.log10(DAY), math.log10(30 * DAY)]])
    X = ms.sample(problem, N=N, num_levels=4, seed=1)
    Y, infeasible = [], 0
    for x in X:
        hw = Hardware(p=10 ** x[0], t_cycle=10 ** x[1], t_react=10 ** x[2])
        q = min_qubits(designs, hw, 10 ** x[3], 0.9)
        infeasible += q is None
        Y.append(math.log10(q if q else cap))
    Si = ma.analyze(problem, X, np.array(Y), num_levels=4, seed=1)
    return dict(names=problem["names"], mu_star=[float(v) for v in Si["mu_star"]],
                sigma=[float(v) for v in Si["sigma"]], n_samples=len(X), infeasible=int(infeasible),
                note=f"output = log10(min qubits, 90% success); infeasible capped at {cap:.0e}")


def ecc_check():
    hw = Hardware()
    rows = []
    for logical, tof in [(1200, 90e6), (1450, 70e6)]:
        for f in [0.0, 0.5, 0.8, 0.9]:
            des = ecc_design(logical, tof, f)
            cfg = search([des], hw, 6 * HOUR, 0.9)
            rows.append(dict(logical=logical, toffoli=tof, cold_fraction=f,
                             qubits=None if cfg is None else cfg["qubits"],
                             d=None if cfg is None else cfg["d"],
                             n_fac=None if cfg is None else cfg["n_fac"],
                             runtime_min=None if cfg is None else cfg["exp_runtime"] / 60))
    return rows


def fmt_q(x):
    return "infeasible" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x/1e6:.2f}M" if x >= 1e6 else f"{x/1e3:.0f}k"


def main(outdir="out"):
    os.makedirs(outdir, exist_ok=True)
    R = {}
    R["validation"] = validation()
    R["schema"] = SCHEMA
    # published-number attribution GE21 -> G25
    R["attribution_ge21_to_g25"] = dict(
        qubit_reduction=20e6 / 897_864, logical_ratio=6189 / 1399,
        density_ratio=(20e6 / 6189) / (897_864 / 1399),
        toffoli_ratio=6.5e9 / 2.7e9, runtime_ratio=4.96 * DAY / (0.31 * DAY))
    # feasibility example
    ok, cfg = feasible(RSA_DESIGNS, Hardware(), 1e6, 7 * DAY, 0.9)
    R["feasible_example_1M_1week_90pct"] = dict(feasible=ok, config=cfg)
    ok2, cfg2 = feasible(RSA_DESIGNS, Hardware(), 5e5, 7 * DAY, 0.9)
    R["feasible_example_500k_1week_90pct"] = dict(feasible=ok2, config=cfg2)
    R["frontiers"] = frontiers(outdir)
    R["sensitivity_oat"] = sensitivity_oat()
    try:
        R["sensitivity_morris"] = sensitivity_morris()
    except ImportError:
        R["sensitivity_morris"] = "SALib not installed (pip install SALib)"
    R["ecc"] = ecc_check()
    with open(f"{outdir}/results.json", "w") as f:
        json.dump(R, f, indent=1, default=float)

    # ---- plain-text report
    L = ["VALIDATION (model vs published, Hardware p=1e-3, 1us, 10us)"]
    for v in R["validation"]:
        L.append(f"  {v['design']:5s} d={v['d']} fac={v['n_fac']:2d} | qubits {fmt_q(v['qubits_model'])} vs {fmt_q(v['qubits_pub'])} ({v['qubits_err']:+.0%})"
                 f" | exp runtime {v['runtime_model_h']:.1f}h vs {v['runtime_pub_h']:.1f}h ({v['runtime_err']:+.0%})"
                 f" | shot success {v['success_model']:.3f} vs {v['success_pub']:.3f} ({v['success_err_pts']:+.1f} pts) | {v['fit_note']}")
    a = R["attribution_ge21_to_g25"]
    L += ["", "GE21 -> G25 from published numbers: "
          f"{a['qubit_reduction']:.1f}x fewer qubits = {a['logical_ratio']:.1f}x fewer logical qubits (algorithm) "
          f"x {a['density_ratio']:.1f}x denser per logical (code/storage/factories); "
          f"runtime x{a['runtime_ratio']:.0f}, Toffolis x{a['toffoli_ratio']:.1f}"]
    L += ["", "FEASIBILITY  (RSA-2048, p=1e-3, 1us, 10us, <=1 week, >=90%)",
          f"  1M qubits : {R['feasible_example_1M_1week_90pct']['feasible']}  {R['feasible_example_1M_1week_90pct']['config']}",
          f"  500k      : {R['feasible_example_500k_1week_90pct']['feasible']}"]
    L += ["", "OAT ELASTICITY at volume-optimal design (x2 / x0.5 on each input)"]
    for k, v in R["sensitivity_oat"].items():
        L.append(f"  {k:24s} qubits {v['qubits']:+.2f}  runtime {v['exp_runtime']:+.2f}  failure {v['failure']:+.2f}  [{v['design_lo']}->{v['design_hi']}]")
    L += ["", "MORRIS", f"  {R['sensitivity_morris']}"]
    L += ["", "ECC-256 rough check (<=6 h, >=90%, p=1e-3). Babbush target: <500k"]
    for r in R["ecc"]:
        L.append(f"  {r['logical']}q/{r['toffoli']/1e6:.0f}M cold={r['cold_fraction']:.0%}: {fmt_q(r['qubits'])}"
                 + ("" if r["qubits"] is None else f" (d={r['d']}, fac={r['n_fac']}, ~{r['runtime_min']:.0f} min)"))
    txt = "\n".join(L)
    open(f"{outdir}/report.txt", "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "out")

