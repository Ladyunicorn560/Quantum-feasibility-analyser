"""
Quantum Attack Feasibility Analyser  (Streamlit front-end)

    pip install -r requirements.txt
    streamlit run app.py

Engines (both taken unchanged from the project notebooks):
  qre_model.py  RSA-2048, GE21 + G25 designs, repeated shots (Quantum_consolidated)
  eh_model.py   Ekera-Hastad parameter search, any modulus size (Quantum_graph)
"""
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import eh_model as eh
import qre_model as qm

st.set_page_config(page_title="Quantum Attack Feasibility Analyser", layout="wide")

DAY, HOUR = qm.DAY, qm.HOUR
C = dict(GE21="#2a6fbb", G25="#d9822b", Webster="#2f9e6e", you="#c0392b", grey="#7f8c8d")
LINES = ["#2a6fbb", "#d9822b", "#8a5cc2", "#2f9e6e"]

# ------------------------------------------------------------ saved experiment data
# Copied from the saved notebook outputs (step5_azure.json, step5_qiskit.json).
AZURE = pd.DataFrame([
    ("GE21 RSA-2048", "Azure default surface code", 18.81, 76.8, 27, 13),
    ("GE21 RSA-2048", "Model formulas (A=0.1, 2(d+1)^2)", 20.37, 76.8, 27, 14),
    ("G25 RSA-2048", "Azure default surface code", 4.70, 178.9, 27, 14),
    ("G25 RSA-2048", "Model formulas (A=0.1, 2(d+1)^2)", 5.58, 178.9, 27, 15),
], columns=["Workload", "QEC scheme", "Physical qubits (M)", "Runtime (h)", "Code distance", "T-factories"])
QISKIT = pd.DataFrame({
    "n": [4, 6, 8, 10, 12, 16, 20],
    "cx_per_mult": [1784, 4404, 8688, 15020, 23784, 50144, 90840],
    "cx_full_run": [14272, 52848, 139008, 300400, 570816, 1604608, 3633600]})
QISKIT_EXP = dict(mult=2.45, full=3.45)
SHOR15 = dict(qubits=8, peaks={0: .25, 4: .25, 8: .25, 12: .25}, r=4, factors=[3, 5], cx=828, total=1921, depth=1362)


# --------------------------------------------------------------------- helpers
def fq(x):
    if x is None or not np.isfinite(x):
        return "n/a"
    return f"{x/1e6:.2f}M" if x >= 1e6 else f"{x/1e3:,.0f}k"


def ft(s):
    if s is None or not np.isfinite(s):
        return "n/a"
    return f"{s/DAY:.2f} d" if s >= DAY else f"{s/HOUR:.2f} h"


def us(v):
    """eh_model uses datetime.timedelta, so it only resolves whole microseconds."""
    return max(1, int(round(v)))


def hw_of(p, tc, tr):
    return qm.Hardware(p=p, t_cycle=tc * 1e-6, t_react=tr * 1e-6)


def fig_base(title, xt, yt, xlog=True, ylog=True, h=380):
    f = go.Figure()
    f.update_layout(title=dict(text=title, font=dict(size=14)), height=h, template="plotly_white",
                    margin=dict(l=10, r=10, t=45, b=10),
                    legend=dict(font=dict(size=11), orientation="h", y=-0.28, x=0),
                    xaxis=dict(title=xt, type="log" if xlog else None),
                    yaxis=dict(title=yt, type="log" if ylog else None))
    return f


def you_marker(f, x, y, name="Your configuration"):
    f.add_trace(go.Scatter(x=[x], y=[y], mode="markers", name=name,
                           marker=dict(symbol="star", size=15, color=C["you"], line=dict(width=1, color="white"))))


# ------------------------------------------------- engine wrappers (RSA-2048 vs other n)
@st.cache_data(show_spinner=False)
def solve(n, p, tc, tr, Q, T_days, smin):
    """Feasibility question for one hardware scenario. Same dict for both engines."""
    if n == 2048:
        ok, cfg = qm.feasible(qm.RSA_DESIGNS, hw_of(p, tc, tr), Q, T_days * DAY, smin)
        if not ok:
            return dict(feasible=False)
        return dict(feasible=True, design=cfg["design"], qubits=cfg["qubits"], d=cfg["d"], n_fac=cfg["n_fac"],
                    t_shot=cfg["t_run"], shot_success=cfg["shot_success"], p_within=cfg["prob"],
                    exp_runtime=cfg["exp_runtime"])
    ok, best = eh.eh_feasible(n, p, Q, T_days * 24, smin, us(tc), us(tr))
    if not ok:
        return dict(feasible=False)
    q, hours, err, prm = best
    return dict(feasible=True, design="Ekerå–Håstad single run", qubits=q, d=prm.code_distance, n_fac=None,
                t_shot=hours * HOUR, shot_success=1 - err, p_within=1 - err, exp_runtime=hours * HOUR / (1 - err))


@st.cache_data(show_spinner=False)
def minq(n, p, tc, tr, T_days, smin):
    if n == 2048:
        v = qm.min_qubits(qm.RSA_DESIGNS, hw_of(p, tc, tr), T_days * DAY, smin)
        return float("nan") if v is None else float(v)
    return float(eh.eh_min_qubits(n, p, T_days * 24, smin, us(tc), us(tr)))


@st.cache_data(show_spinner=False)
def maxp(n, tc, tr, Q, T_days, smin):
    if n == 2048:
        return float(qm.max_p(qm.RSA_DESIGNS, hw_of(1e-3, tc, tr), Q, T_days * DAY, smin))
    return float(eh.eh_max_p(n, Q, T_days * 24, smin, np.geomspace(1e-4, 3e-3, 14), t_cyc_us=us(tc), t_rea_us=us(tr)))


@st.cache_data(show_spinner=False)
def min_runtime_days(n, p, tc, tr, Q, smin):
    for T in np.geomspace(0.02, 3650, 60):
        if solve(n, p, tc, tr, Q, float(T), smin)["feasible"]:
            return float(T)
    return float("nan")


def p_grid(n):
    return np.geomspace(1e-4, 8e-3, 34) if n == 2048 else np.geomspace(1e-4, 3e-3, 12)


@st.cache_data(show_spinner=False)
def elasticity(n, p, tc, tr, T, smin, f=2.0):
    """d ln(min qubits) / d ln(input), x0.5 .. x2 around the user's point."""
    out = {}
    for name, key, x in [("Physical error rate", "p", p), ("Cycle time", "tc", tc),
                         ("Reaction time", "tr", tr), ("Allowed runtime", "T", T)]:
        def q(v):
            a = dict(p=p, tc=tc, tr=tr, T=T)
            a[key] = min(v, 9.9e-3) if key == "p" else v
            return minq(n, a["p"], a["tc"], a["tr"], a["T"], smin)
        def eff(v):
            if key == "p":
                return min(v, 9.9e-3)
            return us(v) if (n != 2048 and key in ("tc", "tr")) else v
        lo, hi = q(x / f), q(x * f)
        span = math.log(eff(x * f) / eff(x / f))
        out[name] = math.log(hi / lo) / span if span > 0 and np.isfinite(lo) and np.isfinite(hi) else float("nan")
    return out


@st.cache_data(show_spinner=False)
def eh_best(n, p, tc, tr):
    """Best single-run Ekerå–Håstad config (same ranking rule as the notebook's estimate_best_problem_cost)."""
    ok = [c for c in eh.candidates(n, eh.rsa_ne(n), p, us(tc), us(tr)) if c[2] < 0.8]
    if not ok:
        return None
    q, h, e, prm = min(ok, key=lambda c: (c[0] / 1e6) ** 1.2 * c[1] / (1 - c[2]))
    return dict(qubits=q, hours=h, err=e, exp_hours=h / (1 - e), d=prm.code_distance)


@st.cache_data(show_spinner=False)
def morris():
    return qm.sensitivity_morris()


# ------------------------------------------------------------------------ sidebar
DEF = dict(k_n=2048, k_Q=1_000_000, k_p=0.001, k_tc=1.0, k_tr=10.0, k_T=7.0, k_s=90)
for k, v in DEF.items():
    st.session_state.setdefault(k, v)


def preset(**kw):
    st.session_state.update(kw)


with st.sidebar:
    st.header("Input parameters")
    n = st.selectbox("RSA key size (bits)", [1024, 2048, 3072, 4096], key="k_n")
    Q = st.number_input("Physical qubit budget", 10_000, 200_000_000, step=50_000, key="k_Q")
    p = st.number_input("Physical error rate", 1e-5, 9.9e-3, step=1e-4, format="%.5f", key="k_p",
                        help="Surface-code threshold in the model is 1e-2.")
    tc = st.number_input("Surface-code cycle time (µs)", 0.05, 10_000.0, step=0.5, key="k_tc")
    tr = st.number_input("Reaction time (µs)", 0.5, 100_000.0, step=1.0, key="k_tr")
    T = st.number_input("Maximum execution time (days)", 0.05, 3650.0, step=1.0, key="k_T")
    smin = st.slider("Required success probability (%)", 1, 99, key="k_s") / 100
    st.caption("Presets")
    st.button("1M qubits, 7 days, 90%", on_click=preset, kwargs=DEF, width="stretch")
    st.button("500k qubits (infeasible case)", on_click=preset, kwargs={**DEF, "k_Q": 500_000}, width="stretch")
    st.button("GE21-era: 20M qubits, 10 h, 65%", on_click=preset, kwargs={**DEF, "k_Q": 20_000_000, "k_T": 0.42, "k_s": 65},
              width="stretch")
    st.divider()
    if n == 2048:
        st.info("Engine: GE21 + G25 designs, repeated shots (`qre_model`).")
    else:
        st.info("Engine: Ekerå–Håstad single-run search (`eh_model`). One run must meet the time and "
                "success limits; no repeated shots. Cycle and reaction times are rounded to whole µs.")

st.title("Quantum Attack Feasibility Analyser")
st.caption("Can RSA be factored under a given quantum-hardware budget?  Resource estimation → error-correction model → "
           "runtime → feasibility verdict, with trade-off and sensitivity analysis.")

t1, t2, t3, t4, t5 = st.tabs(["Feasibility", "Architecture comparison", "Trade-offs & sensitivity",
                              "Key-size scaling", "Supporting experiments"])

# ------------------------------------------------------------------ 1. Feasibility
with t1:
    sol = solve(n, p, tc, tr, Q, T, smin)
    if sol["feasible"]:
        st.success(f"FEASIBLE: RSA-{n} can be factored within these limits "
                   f"({sol['design']}, code distance {sol['d']}"
                   + (f", {sol['n_fac']} factories" if sol["n_fac"] else "") + ").")
        m = st.columns(5)
        m[0].metric("Physical qubits", fq(sol["qubits"]), f"{sol['qubits']/Q:.0%} of budget", delta_color="off", delta_arrow="off")
        m[1].metric("Expected runtime", ft(sol["exp_runtime"]))
        m[2].metric("Runtime per shot", ft(sol["t_shot"]))
        m[3].metric("Single-shot success", f"{sol['shot_success']:.2%}")
        m[4].metric(f"P(success within {T:g} d)", f"{sol['p_within']:.2%}")
        score = pd.DataFrame([
            ("Physical qubits", f"≤ {fq(Q)}", fq(sol["qubits"]), sol["qubits"] <= Q),
            ("Time per shot", f"≤ {T:g} d", ft(sol["t_shot"]), sol["t_shot"] <= T * DAY),
            ("Success probability", f"≥ {smin:.0%}", f"{sol['p_within']:.2%}", sol["p_within"] >= smin)],
            columns=["Constraint", "Required", "Achieved", "Met"])
        score["Met"] = score["Met"].map({True: "✓", False: "✗"})
        st.dataframe(score, hide_index=True, width="stretch")
    else:
        st.error(f"INFEASIBLE: no RSA-{n} configuration meets all four limits on this hardware.")
        st.markdown("**What would change the verdict** (one lever at a time):")
        mq = minq(n, p, tc, tr, T, smin)
        mp = maxp(n, tc, tr, Q, T, smin)
        mt = min_runtime_days(n, p, tc, tr, Q, smin)
        g = st.columns(3)
        g[0].metric("More qubits", fq(mq) if np.isfinite(mq) else "not enough at any budget",
                    f"{mq/Q:.1f}× your budget" if np.isfinite(mq) else None, delta_color="off", delta_arrow="off")
        g[1].metric("Lower error rate", f"{mp:.2e}" if np.isfinite(mp) else "not reachable",
                    f"currently {p:.1e}" if np.isfinite(mp) else None, delta_color="off", delta_arrow="off")
        g[2].metric("More time", f"{mt:.1f} days" if np.isfinite(mt) else "no runtime is enough",
                    f"limit is {T:g} d" if np.isfinite(mt) else "budget below the design's minimum", delta_color="off", delta_arrow="off")
        st.caption("Qubits: minimum budget at your error rate, time limit and success target. "
                   "Error rate: highest p that works at your budget (RSA-2048 engine: with your cycle/reaction times). "
                   "Time: shortest runtime limit that works at your budget.")
    if n == 2048:
        same_hw = (p == 1e-3 and tc == 1.0 and tr == 10.0)
        w_q, w_d = 1e5, 30.0
        st.markdown(
            f"**Published reference, not modelled:** Webster et al. 2026 (Pinnacle, qLDPC) reports ≈{fq(w_q)} qubits "
            f"and ≈1 month (1 processing unit) at p=1e-3, 1 µs cycle, 10 µs reaction. "
            f"Fits your budget: **{'yes' if w_q <= Q else 'no'}**; fits your runtime limit: **{'yes' if w_d <= T else 'no'}**. "
            + ("" if same_hw else "_Your hardware differs from those assumptions, so treat this as a rough guide only._")
            + " Success probability was not extracted from the paper.")
    st.download_button("Download this result (JSON)", pd.Series(
        dict(inputs=dict(key_bits=n, qubit_budget=Q, p=p, cycle_us=tc, reaction_us=tr, max_days=T, min_success=smin),
             result=sol)).to_json(), file_name="feasibility_result.json")

# ---------------------------------------------------------- 2. Architecture comparison
with t2:
    if n != 2048:
        st.info("The three published architectures (GE21, G25, Webster 2026) are all RSA-2048 designs. "
                "Set the key size to 2048 to compare them.")
    else:
        hw = hw_of(p, tc, tr)
        S = {s["study"]: s for s in qm.SCHEMA}
        keys = [("GE21", "Gidney-Ekera 2021", qm.GE21), ("G25", "Gidney 2025", qm.G25),
                ("Webster 2026", "Webster et al 2026 (Pinnacle)", None)]
        mod = {k: (qm.search([d], hw, T * DAY, smin) if d else None) for k, _, d in keys}
        pubvol = {"GE21": 20e6 * 0.31, "G25": 897_864 * 4.96, "Webster 2026": 1e5 * 30}

        def cell(k, f):
            c = mod[k]
            return "not modelled" if k == "Webster 2026" else ("infeasible in limits" if c is None else f(c))

        rows = {
            "Error-correction architecture": [S[s]["code"] for _, s, _ in keys],
            "Connectivity assumed": [S[s]["connectivity"] for _, s, _ in keys],
            "Hardware assumed (published)": [f"p={S[s]['p']:g}, {S[s]['t_cycle_us']} µs cycle, {S[s]['t_react_us']} µs reaction"
                                             for _, s, _ in keys],
            "Logical qubits": [f"{S[s]['logical']:,}" if S[s]["logical"] else "n/a" for _, s, _ in keys],
            "Toffoli / CCZ count": [f"{S[s]['toffoli']:.1e}" if S[s]["toffoli"] else "n/a" for _, s, _ in keys],
            "Code distance (published)": [str(S[s]["d"]) if S[s]["d"] else "not extracted" for _, s, _ in keys],
            "Physical qubits (published)": [fq(S[s]["qubits"]) if not isinstance(S[s]["qubits"], str) else S[s]["qubits"]
                                            for _, s, _ in keys],
            "Runtime (published)": [S[s]["runtime"] for _, s, _ in keys],
            "Physical qubits per logical (published)": [
                f"{S[s]['qubits']/S[s]['logical']:,.0f}" if S[s]["logical"] and not isinstance(S[s]["qubits"], str) else "n/a"
                for _, s, _ in keys],
            "Volume, published (qubit-days)": [f"{pubvol[k]:.2e}" + (" (≈, upper bound)" if k == "Webster 2026" else "")
                                                          for k, _, _ in keys],
            "— MODEL at your hardware —": ["", "", ""],
            "Model: physical qubits": [cell(k, lambda c: fq(c["qubits"])) for k, _, _ in keys],
            "Model: code distance": [cell(k, lambda c: str(c["d"])) for k, _, _ in keys],
            "Model: T-factories": [cell(k, lambda c: str(c["n_fac"])) for k, _, _ in keys],
            "Model: expected runtime": [cell(k, lambda c: ft(c["exp_runtime"])) for k, _, _ in keys],
            "Model: P(success within limit)": [cell(k, lambda c: f"{c['prob']:.2%}") for k, _, _ in keys],
            "Model: volume (qubit-days)": [cell(k, lambda c: f"{c['qubits']*c['exp_runtime']/DAY:.2e}")
                                                      for k, _, _ in keys],
            f"Model: fits your {fq(Q)} budget?": [cell(k, lambda c: "yes" if c["qubits"] <= Q else "no") for k, _, _ in keys],
        }
        st.dataframe(pd.DataFrame(rows, index=[k for k, _, _ in keys]).T, width="stretch", height=670)
        st.caption(f"Model rows: cheapest configuration (fewest qubits) finishing within {T:g} d with ≥{smin:.0%} success. "
                   "Webster 2026 is shown from the paper only: no engine parameters were extracted, so it is not run "
                   "through the model. The spacetime volume for Webster uses 1e5 qubits × 30 days.")

        a, b = st.columns(2)
        f = fig_base("Qubits vs runtime", "expected runtime (days)", "physical qubits")
        f.add_shape(type="rect", x0=1e-2, x1=T, y0=1e4, y1=Q, fillcolor="rgba(47,158,110,.10)", line=dict(width=0))
        pubs = [("GE21", 0.31, 20e6), ("G25", 4.96, 897_864), ("Webster 2026", 30, 1e5)]
        f.add_trace(go.Scatter(x=[x for _, x, _ in pubs], y=[y for _, _, y in pubs], mode="markers+text",
                               text=[k for k, _, _ in pubs], textposition="top center", name="Published",
                               marker=dict(symbol="diamond", size=11, color="black")))
        for k, _, d in keys[:2]:
            c = mod[k]
            if c:
                f.add_trace(go.Scatter(x=[c["exp_runtime"] / DAY], y=[c["qubits"]], mode="markers", name=f"{k} model, your hw",
                                       marker=dict(size=12, color=C[k])))
        you_marker(f, T, Q, "Your limits (shaded = allowed)")
        with a:
            st.plotly_chart(f, width="stretch")
        f = fig_base("Spacetime volume (qubit-days)", "", "qubit-days", xlog=False)
        f.add_trace(go.Bar(x=["GE21", "G25", "Webster 2026"], y=[pubvol[k] for k in pubvol], name="Published",
                           marker_color=C["grey"]))
        f.add_trace(go.Bar(x=["GE21", "G25"], y=[mod[k]["qubits"] * mod[k]["exp_runtime"] / DAY if mod[k] else None
                                                  for k in ("GE21", "G25")], name="Model, your hardware",
                           marker_color=[C["GE21"], C["G25"]]))
        f.update_layout(barmode="group")
        with b:
            st.plotly_chart(f, width="stretch")

        st.subheader("Model validation against the published numbers (p=1e-3, 1 µs, 10 µs)")
        v = pd.DataFrame(qm.validation())
        v = pd.DataFrame({"Design": v.design, "d": v.d, "Factories": v.n_fac,
                          "Qubits model / published": [f"{fq(a)} / {fq(b)} ({e:+.0%})" for a, b, e in
                                                       zip(v.qubits_model, v.qubits_pub, v.qubits_err)],
                          "Runtime model / published (h)": [f"{a:.1f} / {b:.1f} ({e:+.0%})" for a, b, e in
                                                            zip(v.runtime_model_h, v.runtime_pub_h, v.runtime_err)],
                          "Shot success model / published": [f"{a:.3f} / {b:.3f} ({e:+.1f} pts)" for a, b, e in
                                                             zip(v.success_model, v.success_pub, v.success_err_pts)],
                          "What was fitted": v.fit_note})
        st.dataframe(v, hide_index=True, width="stretch")
        st.caption("G25 qubits and runtime were calibrated to the published headline, so they are not validations; "
                   "its success probability is the independent check.")

# ------------------------------------------------ 3. Trade-offs and sensitivity
with t3:
    Ts = sorted({1.0, 7.0, 30.0, float(T)})
    pg = p_grid(n)
    with st.spinner("Computing frontiers..."):
        A = {t: [minq(n, float(x), tc, tr, t, smin) for x in pg] for t in Ts}
        Qs = np.geomspace(1e5, 5e7, 24)
        Cc = {t: [maxp(n, tc, tr, float(q), t, smin) for q in Qs] for t in Ts}
        Tg = np.geomspace(0.05, 365, 34)
        Bp = [p, p / 3]
        B = {pp: [minq(n, float(pp), tc, tr, float(t), smin) for t in Tg] for pp in Bp}

    def style(t):
        return dict(color=C["you"] if t == T else LINES[Ts.index(t) % 4], width=3.5 if t == T else 2,
                    dash="solid" if t in (1.0, 7.0, 30.0) or t == T else "dot")

    a, b = st.columns(2)
    f = fig_base(f"A. Qubits needed vs error rate (≥{smin:.0%} success)", "physical error rate p", "minimum physical qubits")
    f.update_xaxes(tickformat=".0e")
    for t in Ts:
        f.add_trace(go.Scatter(x=pg, y=A[t], mode="lines", name=f"≤ {t:g} d" + (" (yours)" if t == T else ""), line=style(t)))
    f.add_trace(go.Scatter(x=pg, y=[1e9] * len(pg), mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    f.add_trace(go.Scatter(x=pg, y=A[T], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip",
                           fill="tonexty", fillcolor="rgba(47,158,110,.12)"))
    you_marker(f, p, Q)
    f.update_yaxes(range=[4.5, 8.3])
    with a:
        st.plotly_chart(f, width="stretch")
        st.caption("Region above your curve is feasible at that error rate.")

    f = fig_base(f"B. Qubits needed vs allowed runtime (≥{smin:.0%} success)", "allowed runtime (days)", "minimum physical qubits")
    for pp, col in zip(Bp, LINES):
        f.add_trace(go.Scatter(x=Tg, y=B[pp], mode="lines", name=f"model, p={pp:.1e}", line=dict(color=col, width=2)))
    if n == 2048:
        pubs = [("GE21", 0.31, 20e6), ("G25", 4.96, 897_864), ("Webster 2026", 30, 1e5)]
        f.add_trace(go.Scatter(x=[x for _, x, _ in pubs], y=[y for _, _, y in pubs], mode="markers+text",
                               text=[k for k, _, _ in pubs], textposition="top right", name="published (p=1e-3)",
                               marker=dict(symbol="diamond", size=10, color="black")))
    you_marker(f, T, Q)
    f.update_xaxes(tickvals=[0.1, 1, 10, 100], ticktext=["0.1", "1", "10", "100"])
    with b:
        st.plotly_chart(f, width="stretch")

    a, b = st.columns(2)
    f = fig_base(f"C. Maximum tolerable error rate vs qubit budget (≥{smin:.0%})", "available physical qubits", "maximum tolerable p")
    for t in Ts:
        f.add_trace(go.Scatter(x=Qs, y=Cc[t], mode="lines", name=f"≤ {t:g} d" + (" (yours)" if t == T else ""), line=style(t)))
    you_marker(f, Q, p)
    f.update_yaxes(tickformat=".0e")
    f.update_xaxes(tickvals=[1e5, 1e6, 1e7], ticktext=["100k", "1M", "10M"])
    with a:
        st.plotly_chart(f, width="stretch")

    el = elasticity(n, p, tc, tr, T, smin)
    ser = pd.Series(el).dropna().sort_values(key=abs)
    f = fig_base("D. What moves the qubit requirement most", "elasticity d ln(qubits) / d ln(input)", "", xlog=False, ylog=False)
    f.add_trace(go.Bar(x=ser.values, y=ser.index, orientation="h", marker_color=[C["you"] if v > 0 else C["GE21"] for v in ser.values],
                       text=[f"{v:+.2f}" for v in ser.values], textposition="outside", cliponaxis=False))
    f.update_xaxes(range=[min(ser.min(), 0) - 0.8, max(ser.max(), 0) + 0.8] if len(ser) else None)
    with b:
        st.plotly_chart(f, width="stretch")
    if len(ser):
        top = ser.index[-1]
        st.markdown(f"**Most influential at your point:** {top} (elasticity {ser.iloc[-1]:+.2f}, i.e. doubling it changes the "
                    f"qubit requirement by a factor of ≈{2 ** abs(ser.iloc[-1]):.2f}). "
                    "Computed as the log-slope of minimum qubits between ×0.5 and ×2 of each input, others held fixed; "
                    "values are large where the cheapest design switches (e.g. GE21 to G25 near a few days).")
    else:
        st.warning("No finite elasticities: the scenario is infeasible at ×0.5 or ×2 of the inputs.")

    if n == 2048:
        st.subheader("One-at-a-time sensitivity at the volume-optimal design (slide 18)")
        try:
            oat = qm.sensitivity_oat(base=hw_of(p, tc, tr))
            st.dataframe(pd.DataFrame(oat).T[["qubits", "exp_runtime", "failure"]].rename(columns={
                "qubits": "d ln(qubits)", "exp_runtime": "d ln(expected runtime)", "failure": "d ln(failure prob)"}).astype(float).round(2),
                width="stretch")
            st.caption("×0.5 / ×2 on each input around your hardware. The 'available qubits' row is evaluated at a fixed 2M budget.")
        except ZeroDivisionError:
            st.warning("Too close to the error-correction threshold: doubling the error rate makes every shot fail, "
                       "so the one-at-a-time table is undefined here. Lower the physical error rate.")
        if st.checkbox("Run global (Morris) sensitivity: p 2e-4–2e-3, cycle 0.3–3 µs, reaction 3–30 µs, runtime 1–30 d"):
            try:
                M = morris()
                f = fig_base("Morris screening of log10(min qubits)", "μ* (mean |effect|)", "", xlog=False, ylog=False, h=300)
                f.add_trace(go.Bar(x=M["mu_star"], y=M["names"], orientation="h", marker_color=C["G25"], name="μ*"))
                st.plotly_chart(f, width="stretch")
                st.caption(f"{M['n_samples']} samples, {M['infeasible']} infeasible (capped). Large σ relative to μ* "
                           f"indicates interactions or non-linearity: σ = "
                           + ", ".join(f"{nm} {s:.2f}" for nm, s in zip(M["names"], M["sigma"])))
            except ImportError:
                st.warning("Install SALib (`pip install SALib`) to enable global sensitivity.")

# ------------------------------------------------------------ 4. Key-size scaling
with t4:
    st.markdown("Ekerå–Håstad resource search (single run) for growing modulus sizes, using your cycle and reaction times "
                "(slide 13).")
    ns = [1024, 2048, 3072, 4096, 6144, 8192, 12288, 16384]
    ps = sorted({1e-3, 1e-4, float(p)}, reverse=True)
    f = make_subplots(rows=1, cols=2, subplot_titles=("Physical qubits (millions)", "Expected runtime (hours)"))
    tab = []
    with st.spinner("Searching configurations..."):
        for pp, col in zip(ps, LINES):
            R = [eh_best(k, pp, tc, tr) for k in ns]
            ok = [(k, r) for k, r in zip(ns, R) if r]
            lab = f"p={pp:.0e}" + (" (yours)" if pp == p else "")
            f.add_trace(go.Scatter(x=[k for k, _ in ok], y=[r["qubits"] / 1e6 for _, r in ok], mode="lines+markers",
                                   name=lab, line=dict(color=col), legendgroup=lab), 1, 1)
            f.add_trace(go.Scatter(x=[k for k, _ in ok], y=[r["exp_hours"] for _, r in ok], mode="lines+markers",
                                   name=lab, line=dict(color=col), legendgroup=lab, showlegend=False), 1, 2)
            tab += [dict(p=f"{pp:.0e}", bits=k, Mqubits=round(r["qubits"] / 1e6, 2), expected_hours=round(r["exp_hours"], 1),
                         code_distance=r["d"]) for k, r in ok]
    f.update_xaxes(type="log", title="modulus size (bits)", tickvals=[1024, 2048, 4096, 8192, 16384])
    f.update_yaxes(type="log")
    f.update_layout(height=400, template="plotly_white", margin=dict(l=10, r=10, t=45, b=10))
    st.plotly_chart(f, width="stretch")
    st.dataframe(pd.DataFrame(tab), hide_index=True, width="stretch")

# ------------------------------------------------------ 5. Supporting experiments
with t5:
    st.subheader("Experiment 10: Azure Quantum Resource Estimator (p=1e-3, 1 µs cycle)")
    st.dataframe(AZURE, hide_index=True, width="stretch")
    st.caption("Saved outputs of the notebook. Azure and the Python model use the same logical counts; "
               "the difference comes from the QEC scheme and factory assumptions.")
    a, b = st.columns(2)
    with a:
        st.subheader("Experiments 8 and 9: Shor circuits (Qiskit)")
        f = fig_base("Gate-count scaling", "register size n (bits)", "CX gates")
        f.add_trace(go.Scatter(x=QISKIT.n, y=QISKIT.cx_per_mult, mode="markers", name="per multiplier", marker=dict(color=C["GE21"])))
        f.add_trace(go.Scatter(x=QISKIT.n, y=QISKIT.cx_full_run, mode="markers", name="full Shor run", marker=dict(color=C["you"])))
        for col, key, lab in [("cx_per_mult", "mult", "per multiplier"), ("cx_full_run", "full", "full run")]:
            xs = np.linspace(4, 20, 40)
            k = QISKIT_EXP[key]
            f.add_trace(go.Scatter(x=xs, y=QISKIT[col][0] * (xs / 4) ** k, mode="lines", line=dict(dash="dash", width=1.5),
                                   name=f"fit ~ n^{k:.2f}"))
        st.plotly_chart(f, width="stretch")
    with b:
        st.subheader("Shor's algorithm for N = 15")
        f = fig_base("Counting-register distribution", "measured value", "probability", xlog=False, ylog=False)
        f.add_trace(go.Bar(x=[str(k) for k in SHOR15["peaks"]], y=list(SHOR15["peaks"].values()), marker_color=C["Webster"]))
        st.plotly_chart(f, width="stretch")
        st.caption(f"{SHOR15['qubits']} qubits · period r = {SHOR15['r']} · factors {SHOR15['factors']} · "
                   f"{SHOR15['cx']} CX, {SHOR15['total']} gates, depth {SHOR15['depth']} after transpilation.")
    st.subheader("GE21 → G25 attribution (published numbers)")
    st.markdown("22.3× fewer physical qubits = **4.4×** fewer logical qubits (algorithm) × **5.0×** denser per logical qubit "
                "(code, storage, factories). Runtime ×16, Toffoli count ×2.4.")

with st.expander("Model notes and limitations"):
    st.markdown("""
- **RSA-2048 engine** (`qre_model`): surface-code model, threshold 1e-2, prefactor 0.1, CCZ factories, optional yoked cold storage.
  GE21 uses published inputs only. For G25, hot-tile count and depth were fitted to its headline qubits and runtime.
- **Other key sizes** (`eh_model`): Ekerå–Håstad cost model from the Gidney–Ekerå code. A single run must satisfy time and success.
- **Webster 2026** is shown from the paper (qLDPC). It is not modelled.
- Error rates must stay below the 1e-2 threshold. The key-size engine's maximum-tolerable-p search stops at 3e-3.
- Estimates are model outputs for research comparison, not a statement about any real device.
""")
