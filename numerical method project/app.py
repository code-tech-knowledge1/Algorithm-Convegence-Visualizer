from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Callable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import sympy as sp


st.set_page_config(
    page_title="Numerical Method Convergence Visualizer",
    page_icon="fx",
    layout="wide",
    initial_sidebar_state="expanded",
)


METHOD_COLORS = {
    "Newton-Raphson": "#2dd4bf",
    "Bisection": "#60a5fa",
    "Secant": "#f59e0b",
    "Gradient Descent": "#f472b6",
}

EXAMPLE_FUNCTIONS = {
    "x^3 - x - 2": "x**3 - x - 2",
    "cos(x) - x": "cos(x) - x",
    "x^2 - 2": "x**2 - 2",
    "sin(x) - 0.5": "sin(x) - 0.5",
    "exp(-x) - x": "exp(-x) - x",
}


@dataclass
class IterationPoint:
    k: int
    x_prev: float
    x_new: float
    fx_new: float
    error: float


@dataclass
class MethodResult:
    method: str
    points: list[IterationPoint]
    converged: bool
    note: str
    elapsed_ms: float

    @property
    def iterations(self) -> int:
        return len(self.points)

    @property
    def final_x(self) -> float:
        if not self.points:
            return float("nan")
        return self.points[-1].x_new

    @property
    def final_fx(self) -> float:
        if not self.points:
            return float("nan")
        return self.points[-1].fx_new


def inject_css() -> None:
    st.markdown(
        """
        <style>
                    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=Sora:wght@500;700;800&display=swap');

                    :root {
                        --edge: rgba(110, 194, 255, 0.32);
                        --text: #eef6ff;
                        --muted: #bfd2ea;
                    }

                    .stApp {
                        background: radial-gradient(circle at 10% 20%, #0f172a, #020617);
                        color: var(--text);
                        font-family: 'Inter', sans-serif;
                        line-height: 1.45;
                    }

                    header[data-testid="stHeader"] {
                        background: linear-gradient(180deg, rgba(7, 12, 24, 0.98), rgba(9, 16, 32, 0.96));
                        border-bottom: 1px solid rgba(110, 194, 255, 0.22);
                    }

                    [data-testid="stToolbar"] {
                        background: transparent !important;
                    }

                    [data-testid="stToolbar"] * {
                        color: #eaf2ff !important;
                    }

                    [data-testid="stToolbar"] button,
                    [data-testid="stToolbar"] a {
                        color: #eaf2ff !important;
                        opacity: 1 !important;
                    }

                    section[data-testid="stSidebar"] {
                        border-right: 1px solid var(--edge);
                        background: linear-gradient(180deg, rgba(7, 12, 24, 0.98), rgba(9, 16, 32, 0.96));
                    }

                    section[data-testid="stSidebar"] h1,
                    section[data-testid="stSidebar"] h2,
                    section[data-testid="stSidebar"] h3,
                    section[data-testid="stSidebar"] [data-testid="stHeader"],
                    section[data-testid="stSidebar"] [data-testid="stSubheader"] {
                        color: #ffffff !important;
                        font-weight: 800 !important;
                        letter-spacing: 0.01em;
                        text-shadow: 0 1px 4px rgba(0, 0, 0, 0.35);
                    }

                    .block-container {
                        padding-top: 1rem;
                        padding-bottom: 1.2rem;
                    }

                    .hero {
                        border-radius: 20px;
                        padding: 1.5rem;
                        background: linear-gradient(135deg, rgba(30, 41, 59, 0.9), rgba(2, 6, 23, 0.9));
                        border: 1px solid rgba(148, 163, 184, 0.25);
                        box-shadow: 0 0 40px rgba(56, 189, 248, 0.2);
                        margin-bottom: 1rem;
                        animation: rise 0.55s ease-out;
                    }

                    .hero h1 {
                        margin: 0;
                        font-family: 'Sora', sans-serif;
                        font-weight: 800;
                        letter-spacing: 0.02em;
                        color: #f8fbff;
                    }

                    .hero p {
                        margin: 0.45rem 0 0;
                        color: var(--muted);
                        font-size: 1rem;
                    }

                    h1, h2, h3, h4, h5, h6 {
                        color: #f1f7ff;
                        letter-spacing: 0.01em;
                    }

                    .stApp p,
                    .stApp li,
                    .stApp label,
                    .stApp span {
                        color: var(--text);
                    }

                    .stCaption {
                        color: #c8d8ee !important;
                    }

                    .stButton > button {
                        border-radius: 10px;
                        background: linear-gradient(90deg, #3b82f6, #22c55e);
                        color: #ffffff;
                        font-weight: 700;
                        border: none;
                    }

                    div[data-testid="stDownloadButton"] > button {
                        border-radius: 12px;
                        background: linear-gradient(90deg, #38bdf8, #10b981) !important;
                        color: #ffffff !important;
                        font-weight: 800 !important;
                        border: 1px solid rgba(125, 211, 252, 0.45) !important;
                        text-shadow: 0 1px 2px rgba(0, 0, 0, 0.35);
                    }

                    div[data-testid="stDownloadButton"] > button:hover {
                        filter: brightness(1.06);
                        transform: translateY(-1px);
                    }

                    div[data-testid="stDownloadButton"] > button:disabled {
                        opacity: 0.95 !important;
                        color: #ecfeff !important;
                    }

                    .stTextInput label,
                    .stNumberInput label,
                    .stSelectbox label,
                    .stMultiSelect label,
                    .stSlider label,
                    .stCheckbox label,
                    .stRadio label {
                        color: #d8e8ff !important;
                        font-weight: 600;
                    }

                    .stTextInput input,
                    .stNumberInput input,
                    .stSelectbox div[data-baseweb="select"] > div,
                    .stMultiSelect div[data-baseweb="select"] > div {
                        color: #f8fbff !important;
                        background-color: rgba(10, 18, 35, 0.88) !important;
                        border-color: rgba(96, 165, 250, 0.35) !important;
                    }

                    .stMultiSelect [data-baseweb="tag"] {
                        background: rgba(30, 64, 175, 0.28) !important;
                        color: #eaf3ff !important;
                        border: 1px solid rgba(96, 165, 250, 0.45) !important;
                    }

                    div[data-baseweb="popover"] {
                        z-index: 9999 !important;
                        background: transparent !important;
                    }

                    div[data-baseweb="popover"] > div {
                        background: #0b1220 !important;
                        border: 1px solid rgba(96, 165, 250, 0.35) !important;
                        border-radius: 10px !important;
                    }

                    div[data-baseweb="popover"] [data-baseweb="menu"],
                    div[data-baseweb="popover"] [data-baseweb="select-dropdown"],
                    div[data-baseweb="popover"] [role="listbox"] {
                        background: #0b1220 !important;
                        border: 1px solid rgba(96, 165, 250, 0.35) !important;
                        border-radius: 10px !important;
                    }

                    div[data-baseweb="popover"] ul,
                    div[data-baseweb="popover"] li {
                        background: #0b1220 !important;
                    }

                    div[data-baseweb="popover"] [role="option"] {
                        color: #eaf2ff !important;
                        background: transparent !important;
                        font-weight: 600 !important;
                    }

                    div[data-baseweb="popover"] [role="option"] * {
                        color: #eaf2ff !important;
                    }

                    div[data-baseweb="popover"] [role="option"][aria-selected="true"] {
                        background: rgba(59, 130, 246, 0.28) !important;
                        color: #ffffff !important;
                    }

                    div[data-baseweb="popover"] [role="option"]:hover {
                        background: rgba(59, 130, 246, 0.18) !important;
                        color: #ffffff !important;
                    }

                    .stTabs [data-baseweb="tab-list"] {
                        gap: 0.35rem;
                    }

                    .stTabs [data-baseweb="tab"] {
                        color: #d3e6ff;
                        font-weight: 600;
                        background: rgba(15, 23, 42, 0.6);
                        border-radius: 10px 10px 0 0;
                        padding: 0.45rem 0.85rem;
                    }

                    .stTabs [aria-selected="true"] {
                        color: #ffffff !important;
                        background: rgba(59, 130, 246, 0.25) !important;
                    }

                    [data-testid="stMetricLabel"] {
                        color: #dbeafe !important;
                        font-size: 0.9rem !important;
                        font-weight: 700 !important;
                    }

                    [data-testid="stMetricValue"] {
                        color: #ffffff !important;
                        font-size: 1.6rem !important;
                        font-weight: 800 !important;
                    }

                    [data-testid="stMetricDelta"] {
                        color: #93c5fd !important;
                    }

                    /* Force high-contrast text in Plotly charts on dark backgrounds. */
                    .js-plotly-plot .plotly text {
                        fill: #f8fbff !important;
                        color: #f8fbff !important;
                    }

                    .js-plotly-plot .plotly .legendtext {
                        fill: #eaf2ff !important;
                    }

                    [data-testid="stDataFrame"] * {
                        color: #eaf2ff !important;
                    }

                    .mini-loader-wrap {
                        display: flex;
                        align-items: center;
                        gap: 10px;
                        padding: 0.65rem 0.8rem;
                        border-radius: 12px;
                        border: 1px solid rgba(96, 165, 250, 0.3);
                        background: rgba(15, 23, 42, 0.55);
                        margin: 0.4rem 0 0.8rem;
                    }

                    .mini-loader-ring {
                        width: 18px;
                        height: 18px;
                        border-radius: 50%;
                        border: 2px solid rgba(148, 163, 184, 0.25);
                        border-top-color: #38bdf8;
                        animation: spin 0.8s linear infinite;
                    }

                    .mini-loader-text {
                        color: #dbeafe;
                        font-size: 0.92rem;
                        letter-spacing: 0.02em;
                    }

                    .method-badge {
                        display: inline-block;
                        padding: 0.18rem 0.55rem;
                        border-radius: 999px;
                        font-size: 0.73rem;
                        font-weight: 700;
                        letter-spacing: 0.03em;
                        margin-bottom: 0.3rem;
                        color: #ecfeff;
                    }

                    .badge-newton {
                        background: linear-gradient(90deg, #0f766e, #2dd4bf);
                        border: 1px solid rgba(45, 212, 191, 0.45);
                    }

                    .badge-bisection {
                        background: linear-gradient(90deg, #1d4ed8, #60a5fa);
                        border: 1px solid rgba(96, 165, 250, 0.45);
                    }

                    .badge-secant {
                        background: linear-gradient(90deg, #b45309, #f59e0b);
                        border: 1px solid rgba(245, 158, 11, 0.45);
                    }

                    .badge-gd {
                        background: linear-gradient(90deg, #be185d, #f472b6);
                        border: 1px solid rgba(244, 114, 182, 0.45);
                    }

                    @keyframes rise {
                        from { opacity: 0; transform: translateY(9px); }
                        to { opacity: 1; transform: translateY(0); }
                    }

                    @keyframes spin {
                        from { transform: rotate(0deg); }
                        to { transform: rotate(360deg); }
                    }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def safe_sympy_function(expr_text: str) -> tuple[Callable[[float], float], Callable[[float], float], str | None]:
    x = sp.symbols("x")
    safe_locals = {
        "x": x,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "exp": sp.exp,
        "log": sp.log,
        "sqrt": sp.sqrt,
        "abs": sp.Abs,
        "pi": sp.pi,
        "E": sp.E,
    }
    try:
        expr = sp.sympify(expr_text, locals=safe_locals)
        f = sp.lambdify(x, expr, modules=["numpy"])
        d = sp.lambdify(x, sp.diff(expr, x), modules=["numpy"])
        return f, d, None
    except Exception as exc:  # noqa: BLE001
        return lambda _: np.nan, lambda _: np.nan, f"Invalid function: {exc}"


def eval_scalar(fn: Callable[[float], float], value: float) -> float:
    result = fn(value)
    scalar = float(np.asarray(result, dtype=float))
    if not np.isfinite(scalar):
        raise ValueError("Function returned non-finite value.")
    return scalar


def run_newton(
    f: Callable[[float], float],
    df: Callable[[float], float],
    x0: float,
    tol: float,
    max_iter: int,
) -> MethodResult:
    points: list[IterationPoint] = []
    start = perf_counter()
    x = x0
    converged = False
    note = "Reached max iterations"

    for k in range(1, max_iter + 1):
        try:
            fx = eval_scalar(f, x)
            dfx = eval_scalar(df, x)
        except Exception as exc:  # noqa: BLE001
            note = f"Stopped: {exc}"
            break

        if abs(dfx) < 1e-12:
            note = "Stopped: derivative too small"
            break

        x_new = x - fx / dfx
        fx_new = eval_scalar(f, x_new)
        err = abs(x_new - x)
        points.append(IterationPoint(k, x, x_new, fx_new, err))

        if err < tol or abs(fx_new) < tol:
            converged = True
            note = "Converged"
            break
        x = x_new

    elapsed_ms = (perf_counter() - start) * 1000
    return MethodResult("Newton-Raphson", points, converged, note, elapsed_ms)


def run_bisection(
    f: Callable[[float], float],
    a: float,
    b: float,
    tol: float,
    max_iter: int,
) -> MethodResult:
    points: list[IterationPoint] = []
    start = perf_counter()
    converged = False
    note = "Reached max iterations"

    try:
        fa = eval_scalar(f, a)
        fb = eval_scalar(f, b)
    except Exception as exc:  # noqa: BLE001
        elapsed_ms = (perf_counter() - start) * 1000
        return MethodResult("Bisection", points, False, f"Stopped: {exc}", elapsed_ms)

    if fa * fb > 0:
        elapsed_ms = (perf_counter() - start) * 1000
        return MethodResult(
            "Bisection",
            points,
            False,
            "Invalid interval: f(a) and f(b) must have opposite signs",
            elapsed_ms,
        )

    prev_mid = a
    for k in range(1, max_iter + 1):
        mid = (a + b) / 2.0
        fmid = eval_scalar(f, mid)
        err = abs(mid - prev_mid)
        points.append(IterationPoint(k, prev_mid, mid, fmid, err))

        if abs(fmid) < tol or abs(b - a) / 2.0 < tol:
            converged = True
            note = "Converged"
            break

        if fa * fmid < 0:
            b = mid
            fb = fmid
        else:
            a = mid
            fa = fmid
        prev_mid = mid

    elapsed_ms = (perf_counter() - start) * 1000
    return MethodResult("Bisection", points, converged, note, elapsed_ms)


def run_secant(
    f: Callable[[float], float],
    x0: float,
    x1: float,
    tol: float,
    max_iter: int,
) -> MethodResult:
    points: list[IterationPoint] = []
    start = perf_counter()
    converged = False
    note = "Reached max iterations"

    prev = x0
    curr = x1

    for k in range(1, max_iter + 1):
        try:
            fprev = eval_scalar(f, prev)
            fcurr = eval_scalar(f, curr)
        except Exception as exc:  # noqa: BLE001
            note = f"Stopped: {exc}"
            break

        denom = fcurr - fprev
        if abs(denom) < 1e-12:
            note = "Stopped: denominator too small"
            break

        nxt = curr - fcurr * (curr - prev) / denom
        fnxt = eval_scalar(f, nxt)
        err = abs(nxt - curr)
        points.append(IterationPoint(k, curr, nxt, fnxt, err))

        if err < tol or abs(fnxt) < tol:
            converged = True
            note = "Converged"
            break

        prev, curr = curr, nxt

    elapsed_ms = (perf_counter() - start) * 1000
    return MethodResult("Secant", points, converged, note, elapsed_ms)


def run_gradient_descent(
    f: Callable[[float], float],
    df: Callable[[float], float],
    x0: float,
    learning_rate: float,
    tol: float,
    max_iter: int,
) -> MethodResult:
    points: list[IterationPoint] = []
    start = perf_counter()
    x = x0
    converged = False
    note = "Reached max iterations"

    for k in range(1, max_iter + 1):
        try:
            fx = eval_scalar(f, x)
            dfx = eval_scalar(df, x)
        except Exception as exc:  # noqa: BLE001
            note = f"Stopped: {exc}"
            break

        grad = 2.0 * fx * dfx
        x_new = x - learning_rate * grad
        fx_new = eval_scalar(f, x_new)
        err = abs(x_new - x)
        points.append(IterationPoint(k, x, x_new, fx_new, err))

        if err < tol or abs(fx_new) < tol:
            converged = True
            note = "Converged"
            break
        x = x_new

    elapsed_ms = (perf_counter() - start) * 1000
    return MethodResult("Gradient Descent", points, converged, note, elapsed_ms)


@st.cache_data
def compute_results(
    function_text: str,
    selected_methods: tuple[str, ...],
    x0: float,
    x1: float,
    a: float,
    b: float,
    tol: float,
    max_iter: int,
    learning_rate: float,
) -> list[MethodResult]:
    f, df, _ = safe_sympy_function(function_text)
    results: list[MethodResult] = []

    if "Newton-Raphson" in selected_methods:
        results.append(run_newton(f, df, x0, tol, max_iter))
    if "Bisection" in selected_methods:
        results.append(run_bisection(f, a, b, tol, max_iter))
    if "Secant" in selected_methods:
        results.append(run_secant(f, x0, x1, tol, max_iter))
    if "Gradient Descent" in selected_methods:
        results.append(run_gradient_descent(f, df, x0, learning_rate, tol, max_iter))

    return results


def convergence_ratio(points: list[IterationPoint]) -> float:
    if len(points) < 2:
        return float("nan")
    errors = [max(p.error, 1e-16) for p in points]
    ratios = [errors[i] / errors[i - 1] for i in range(1, len(errors))]
    return float(np.mean(ratios)) if ratios else float("nan")


def convergence_speed_label(points: list[IterationPoint]) -> str:
    ratio = convergence_ratio(points)
    if np.isnan(ratio):
        return "n/a"
    if ratio < 0.3:
        return "Very fast"
    if ratio < 0.7:
        return "Fast"
    if ratio < 0.95:
        return "Moderate"
    return "Slow"


def suggest_method(expr: str) -> str:
    lowered = expr.lower()
    if "sin" in lowered or "cos" in lowered:
        return "Bisection"
    if "**" in lowered:
        return "Newton-Raphson"
    return "Secant"


def make_function_plot(
    f: Callable[[float], float],
    x_min: float,
    x_max: float,
    results: list[MethodResult],
    frame_index: int,
    use_plotly_animation: bool,
) -> go.Figure:
    x_values = np.linspace(x_min, x_max, 700)
    y_values = f(x_values)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_values,
            y=y_values,
            mode="lines",
            name="f(x)",
            line={"color": "#f8fbff", "width": 3},
        )
    )
    fig.add_hline(y=0.0, line_dash="dot", line_color="#86a4c9")

    if use_plotly_animation:
        max_len = max((len(r.points) for r in results), default=0)
        frames = []
        for idx in range(0, max_len + 1):
            frame_traces = [
                go.Scatter(
                    x=x_values,
                    y=y_values,
                    mode="lines",
                    name="f(x)",
                    line={"color": "#f8fbff", "width": 3},
                )
            ]
            for res in results:
                selected = res.points[:idx]
                x_pts = [p.x_new for p in selected]
                y_pts = [p.fx_new for p in selected]
                frame_traces.append(
                    go.Scatter(
                        x=x_pts,
                        y=y_pts,
                        mode="lines+markers",
                        marker={"size": 10, "color": METHOD_COLORS[res.method]},
                        line={"width": 2.5, "color": METHOD_COLORS[res.method]},
                        name=res.method,
                    )
                )
            frames.append(go.Frame(data=frame_traces, name=str(idx)))

        for res in results:
            selected = res.points[:frame_index]
            x_pts = [p.x_new for p in selected]
            y_pts = [p.fx_new for p in selected]
            fig.add_trace(
                go.Scatter(
                    x=x_pts,
                    y=y_pts,
                    mode="lines+markers",
                    marker={"size": 10, "color": METHOD_COLORS[res.method]},
                    line={"width": 2.5, "color": METHOD_COLORS[res.method]},
                    name=res.method,
                )
            )

        fig.frames = frames
        fig.update_layout(
            updatemenus=[
                {
                    "type": "buttons",
                    "showactive": False,
                    "x": 1.0,
                    "y": 1.18,
                    "xanchor": "right",
                    "buttons": [
                        {
                            "label": "Play",
                            "method": "animate",
                            "args": [
                                None,
                                {
                                    "frame": {"duration": 250, "redraw": True},
                                    "transition": {"duration": 140},
                                    "fromcurrent": True,
                                },
                            ],
                        },
                        {
                            "label": "Pause",
                            "method": "animate",
                            "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}],
                        },
                    ],
                }
            ]
        )
    else:
        for res in results:
            selected = res.points[:frame_index]
            x_pts = [p.x_new for p in selected]
            y_pts = [p.fx_new for p in selected]
            fig.add_trace(
                go.Scatter(
                    x=x_pts,
                    y=y_pts,
                    mode="lines+markers",
                    marker={"size": 10, "color": METHOD_COLORS[res.method]},
                    line={"width": 2.5, "color": METHOD_COLORS[res.method]},
                    name=res.method,
                )
            )

    fig.update_layout(
        title="Function Graph and Convergence Path",
        template="plotly_dark",
        font={"color": "#f8fbff", "size": 15},
        title_font={"size": 30, "color": "#ffffff"},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.01,
            "x": 0.0,
            "font": {"size": 21, "color": "#f8fbff"},
            "bgcolor": "rgba(6, 12, 24, 0.65)",
            "bordercolor": "rgba(110, 194, 255, 0.30)",
            "borderwidth": 1,
        },
        margin={"l": 10, "r": 10, "t": 60, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title="x",
        yaxis_title="f(x)",
        xaxis={
            "title": {"font": {"size": 19, "color": "#ffffff"}},
            "tickfont": {"size": 15, "color": "#eaf2ff"},
            "gridcolor": "rgba(147, 197, 253, 0.18)",
            "zerolinecolor": "rgba(147, 197, 253, 0.24)",
        },
        yaxis={
            "title": {"font": {"size": 19, "color": "#ffffff"}},
            "tickfont": {"size": 15, "color": "#eaf2ff"},
            "gridcolor": "rgba(147, 197, 253, 0.18)",
            "zerolinecolor": "rgba(147, 197, 253, 0.24)",
        },
    )
    return fig


def make_error_plot(results: list[MethodResult]) -> go.Figure:
    fig = go.Figure()
    for res in results:
        if not res.points:
            continue
        fig.add_trace(
            go.Scatter(
                x=[p.k for p in res.points],
                y=[max(abs(p.fx_new), 1e-16) for p in res.points],
                mode="lines+markers",
                name=res.method,
                line={"color": METHOD_COLORS[res.method], "width": 2.4},
                marker={"size": 8},
            )
        )

    fig.update_layout(
        title="Error vs Iteration",
        template="plotly_dark",
        font={"color": "#f8fbff", "size": 15},
        title_font={"size": 26, "color": "#ffffff"},
        legend={
            "font": {"size": 18, "color": "#f8fbff"},
            "bgcolor": "rgba(6, 12, 24, 0.65)",
            "bordercolor": "rgba(110, 194, 255, 0.30)",
            "borderwidth": 1,
        },
        yaxis_type="log",
        xaxis_title="Iteration",
        yaxis_title="|f(x_k)| (log scale)",
        margin={"l": 10, "r": 10, "t": 60, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis={
            "title": {"font": {"size": 18, "color": "#ffffff"}},
            "tickfont": {"size": 14, "color": "#eaf2ff"},
            "gridcolor": "rgba(147, 197, 253, 0.18)",
            "zerolinecolor": "rgba(147, 197, 253, 0.24)",
        },
        yaxis={
            "title": {"font": {"size": 18, "color": "#ffffff"}},
            "tickfont": {"size": 14, "color": "#eaf2ff"},
            "gridcolor": "rgba(147, 197, 253, 0.18)",
            "zerolinecolor": "rgba(147, 197, 253, 0.24)",
        },
    )
    return fig


def points_to_dataframe(results: list[MethodResult]) -> pd.DataFrame:
    rows = []
    for res in results:
        for p in res.points:
            rows.append(
                {
                    "method": res.method,
                    "iteration": p.k,
                    "x_prev": p.x_prev,
                    "x_new": p.x_new,
                    "f_x_new": p.fx_new,
                    "error": p.error,
                }
            )
    return pd.DataFrame(rows)


def style_performance_table(comparison_df: pd.DataFrame) -> pd.io.formats.style.Styler:
    best_idx = comparison_df.index.min()
    converged_df = comparison_df[comparison_df["Converged"] == True]  # noqa: E712
    if not converged_df.empty:
        best_idx = (
            converged_df.sort_values(by=["Iterations", "|f(root)|", "Time (ms)"], ascending=[True, True, True]).index[0]
        )

    def highlight_best(row: pd.Series) -> list[str]:
        if row.name == best_idx:
            return [
                "background: linear-gradient(90deg, rgba(34,197,94,0.30), rgba(16,185,129,0.14)); "
                "color: #102a1d; font-weight: 800; text-shadow: none;"
            ] * len(row)
        return [""] * len(row)

    return comparison_df.style.apply(highlight_best, axis=1)


def render_result_cards(results: list[MethodResult]) -> None:
    badge_class = {
        "Newton-Raphson": "badge-newton",
        "Bisection": "badge-bisection",
        "Secant": "badge-secant",
        "Gradient Descent": "badge-gd",
    }
    cols = st.columns(max(1, len(results)))
    for idx, res in enumerate(results):
        with cols[idx]:
            st.markdown(
                f"<span class='method-badge {badge_class.get(res.method, 'badge-bisection')}'>{res.method}</span>",
                unsafe_allow_html=True,
            )
            status = "ok" if res.converged else "not converged"
            st.metric(
                label="Final Root",
                value=f"{res.final_x:.6f}",
                delta=f"{res.iterations} iterations | {status}",
            )


def render_method_explanations() -> None:
    st.markdown("### Explain Method")
    with st.expander("Newton-Raphson"):
        st.latex(r"x_{k+1} = x_k - \frac{f(x_k)}{f'(x_k)}")
        st.write("Fast local convergence near a simple root when derivative is non-zero.")

    with st.expander("Bisection"):
        st.latex(r"x_k = \frac{a_k + b_k}{2}")
        st.write("Guaranteed convergence if the interval brackets a sign change.")

    with st.expander("Secant"):
        st.latex(r"x_{k+1}=x_k- f(x_k)\frac{x_k-x_{k-1}}{f(x_k)-f(x_{k-1})}")
        st.write("Derivative-free method that is often faster than bisection but less robust.")

    with st.expander("Gradient Descent on f(x)^2"):
        st.latex(r"x_{k+1}=x_k-\alpha \nabla(f(x_k)^2)=x_k-2\alpha f(x_k)f'(x_k)")
        st.write("Converts root-finding into minimization of f(x)^2 with learning-rate control.")


def main() -> None:
    inject_css()

    st.markdown(
        """
        <div class='hero'>
          <h1>Numerical Method Convergence Visualizer</h1>
          <p>Interactive dashboard for root-finding, convergence animation, and side-by-side method performance comparison.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "results" not in st.session_state:
        st.session_state.results = []
    if "function_text" not in st.session_state:
        st.session_state.function_text = EXAMPLE_FUNCTIONS["x^3 - x - 2"]

    with st.sidebar:
        st.header("Input and Controls")
        selected_example = st.selectbox("Example Function", list(EXAMPLE_FUNCTIONS.keys()))
        function_text = st.text_input("f(x)", value=st.session_state.function_text)
        if st.button("Use Selected Example"):
            function_text = EXAMPLE_FUNCTIONS[selected_example]
            st.session_state.function_text = function_text

        st.info(f"Suggested Method: {suggest_method(function_text)}")

        selected_methods = st.multiselect(
            "Methods",
            ["Newton-Raphson", "Bisection", "Secant", "Gradient Descent"],
            default=["Newton-Raphson", "Bisection", "Secant"],
        )

        st.subheader("Parameters")
        x_min = st.number_input("Plot x min", value=-5.0)
        x_max = st.number_input("Plot x max", value=5.0)
        tol = st.number_input("Tolerance", min_value=1e-12, max_value=1e-1, value=1e-6, format="%.1e")
        max_iter = st.slider("Max Iterations", min_value=5, max_value=200, value=45)

        st.markdown("---")
        x0 = st.number_input("Initial guess x0", value=1.0)
        x1 = st.number_input("Initial guess x1", value=2.0)
        a = st.number_input("Bisection a", value=1.0)
        b = st.number_input("Bisection b", value=2.0)
        learning_rate = st.number_input(
            "Gradient Descent learning rate",
            min_value=1e-6,
            max_value=1.0,
            value=0.05,
            format="%.6f",
        )

        run_btn = st.button("Run Visualization", use_container_width=True)

    f, df, parse_error = safe_sympy_function(function_text)

    if parse_error:
        st.error(parse_error)
        return

    if run_btn:
        if not selected_methods:
            st.warning("Select at least one numerical method.")
            return

        loader_placeholder = st.empty()
        loader_placeholder.markdown(
            """
            <div class='mini-loader-wrap'>
              <div class='mini-loader-ring'></div>
              <div class='mini-loader-text'>Running numerical methods...</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.spinner("Running numerical methods..."):
            computed_results = compute_results(
                function_text,
                tuple(selected_methods),
                x0,
                x1,
                a,
                b,
                tol,
                max_iter,
                learning_rate,
            )

        loader_placeholder.empty()

        st.session_state.results = computed_results
        st.session_state.function_text = function_text
        st.success("Computation Complete 🚀")

    results: list[MethodResult] = st.session_state.results

    if not results:
        st.info("Configure inputs in the sidebar and click Run Visualization.")
        render_method_explanations()
        return

    st.markdown("### Result Cards")
    render_result_cards(results)

    max_len = max((len(r.points) for r in results), default=0)
    controls_col1, controls_col2 = st.columns([2, 1])
    with controls_col1:
        frame_idx = st.slider("Iteration frame", 0, max_len, max_len)
    with controls_col2:
        animate_in_plot = st.checkbox("Enable animation controls", value=True)

    fig = make_function_plot(
        f=f,
        x_min=x_min,
        x_max=x_max,
        results=results,
        frame_index=frame_idx,
        use_plotly_animation=animate_in_plot,
    )
    error_fig = make_error_plot(results)

    comparison_rows = []
    for res in results:
        comparison_rows.append(
            {
                "Method": res.method,
                "Converged": res.converged,
                "Iterations": res.iterations,
                "Final Root": res.final_x,
                "|f(root)|": abs(res.final_fx),
                "Convergence Ratio": convergence_ratio(res.points),
                "Convergence Speed": convergence_speed_label(res.points),
                "Time (ms)": res.elapsed_ms,
                "Status": res.note,
            }
        )

    comparison_df = pd.DataFrame(comparison_rows)

    detailed_df = points_to_dataframe(results)
    tab1, tab2, tab3 = st.tabs(["📊 Graph", "📉 Error", "📋 Data"])

    with tab1:
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.plotly_chart(error_fig, use_container_width=True)

    with tab3:
        st.markdown("### Iteration Details")
        st.dataframe(detailed_df, use_container_width=True, hide_index=True)
        st.markdown("### Performance Comparison")
        st.caption("Best Method row is highlighted with a green glow effect.")
        styled_comparison_df = style_performance_table(comparison_df)
        st.dataframe(
            styled_comparison_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Final Root": st.column_config.NumberColumn(format="%.8f"),
                "|f(root)|": st.column_config.NumberColumn(format="%.2e"),
                "Convergence Ratio": st.column_config.NumberColumn(format="%.4f"),
                "Time (ms)": st.column_config.NumberColumn(format="%.2f"),
            },
        )

    st.download_button(
        "Download Iteration Results (CSV)",
        data=detailed_df.to_csv(index=False).encode("utf-8"),
        file_name="convergence_results.csv",
        mime="text/csv",
        use_container_width=True,
    )

    render_method_explanations()


if __name__ == "__main__":
    main()
