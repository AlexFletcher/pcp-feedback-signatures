"""Generate the computational figures of the planar polarity feedback paper.

Alwani, Monk, Strutt and Fletcher, "Mechanism-dependent signatures of
amplifying feedback in planar cell polarity".

Usage::

    python planar_polarity_figures.py               # all figures
    python planar_polarity_figures.py fig_range     # selected figures

Figures are written to ``figures/`` as PDF and PNG files.
"""

import logging
import os
import sys

import matplotlib

matplotlib.use("Agg")
# Silence harmless font-subsetting messages when embedding fonts in PDFs.
logging.getLogger("fontTools").setLevel(logging.ERROR)
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402
from scipy.optimize import brentq, fsolve  # noqa: E402

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
N_RING = 30  # cells in the periodic ring
EPS = 0.01  # initial bias
CLONE = list(range(13, 18))  # clone cells
THRESH = 0.01  # a cell is reversed if c^R - c^L < -THRESH
CLONE_STRENGTH = 30.0  # feedback strength in figures 3 and 4
T_END = 2.0e3  # integration time for figures 2-5
T_SWEEP = 5.0e4  # integration time for the sweeps of figure S5
OMEGA_OVER = 0.36  # production rate in overexpression clones

OUTDIR = "figures"
BLUE, RED = "#1f77b4", "#d62728"
ORANGE, GREEN = "tab:orange", "tab:green"
READOUT_COLOURS = ("#0072B2", "#D55E00", "#009E73")

# Computer Modern text and maths, TrueType fonts in PDFs.
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["cmr10", "CMU Serif", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.unicode_minus": False,
        "axes.formatter.use_mathtext": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

# Each figure is drawn larger than it is printed. Font sizes in the code are
# printed sizes in points, which fs() converts using the current scale.
TEXTWIDTH_IN = 6.27
_scale = 1.0


def set_text_scale(fig_width_in, frac=1.0, base=9.0):
    """Set the font scale for a figure included at ``frac`` x textwidth."""
    global _scale
    _scale = fig_width_in / (TEXTWIDTH_IN * frac)
    plt.rcParams.update(
        {
            "font.size": base * _scale,
            "xtick.major.pad": 3.5 * _scale,
            "ytick.major.pad": 3.5 * _scale,
            "axes.labelpad": 4.0 * _scale,
            "axes.titlepad": 6.0 * _scale,
        }
    )


def fs(pt):
    """Convert a printed font size in points to a matplotlib size."""
    return pt * _scale


# ---------------------------------------------------------------------------
# Feedback functions and model equations (ESM, section S1)
# ---------------------------------------------------------------------------
def hill(c, start, end, half, steep):
    """Hill function rising or falling from ``start`` to ``end``."""
    return start + (end - start) * c**steep / (half**steep + c**steep)


def hill_deriv(c, start, end, half, steep):
    """Derivative of :func:`hill` with respect to ``c``."""
    return (
        (end - start)
        * steep
        * c ** (steep - 1)
        * half**steep
        / (half**steep + c**steep) ** 2
    )


def unpack(y):
    """Split a state vector into (aL, aR, bL, bR, cL, cR)."""
    return tuple(np.asarray(y).reshape(6, -1))


def neighbours(b_l, b_r, c_l, c_r):
    """Return b^R_{i-1}, b^L_{i+1}, c^R_{i-1} and c^L_{i+1}."""
    return np.roll(b_r, 1), np.roll(b_l, -1), np.roll(c_r, 1), np.roll(c_l, -1)


def rhs_binding(t, y, par):
    """Binding feedback, main-text equations (2)-(7)."""
    a_l, a_r, b_l, b_r, c_l, c_r = unpack(y)
    b_rm, b_lp, c_rm, c_lp = neighbours(b_l, b_r, c_l, c_r)
    g, nu, d, s = par["gamma"], par["nu"], par["delta"], par["sigma"]

    def stab(c):
        return hill(c, 1, par["mu"], par["rho"], par["m"])

    def destab(c):
        return hill(c, 1, par["eta"], par["kappa"], par["n"])

    f_l = g * stab(c_l) * a_l * b_rm - nu * destab(c_rm) * c_l
    f_r = g * stab(c_r) * a_r * b_lp - nu * destab(c_lp) * c_r
    return np.concatenate(
        [
            -f_l + d * (a_r - a_l),
            -f_r + d * (a_l - a_r),
            -np.roll(f_r, 1) / g + s * d * (b_r - b_l),
            -np.roll(f_l, -1) / g + s * d * (b_l - b_r),
            f_l,
            f_r,
        ]
    )


def _rhs_traffic(y, par, mod, stabilising):
    """Trafficking feedback with modulation function ``mod``."""
    a_l, a_r, b_l, b_r, c_l, c_r = unpack(y)
    b_rm, b_lp, c_rm, c_lp = neighbours(b_l, b_r, c_l, c_r)
    g, nu, al, s = par["gamma"], par["nu"], par["alpha"], par["sigma"]
    # Escape rates: destabilising feedback is set by the opposite complex at
    # a junction, stabilising feedback by the molecule's own complex.
    if stabilising:
        ea_l, ea_r, eb_l, eb_r = mod(c_l), mod(c_r), mod(c_rm), mod(c_lp)
    else:
        ea_l, ea_r, eb_l, eb_r = mod(c_rm), mod(c_lp), mod(c_l), mod(c_r)
    f_l = g * a_l * b_rm - nu * c_l
    f_r = g * a_r * b_lp - nu * c_r
    return np.concatenate(
        [
            -f_l + al * (ea_r * a_r - ea_l * a_l),
            -f_r + al * (ea_l * a_l - ea_r * a_r),
            -np.roll(f_r, 1) / g + al * s * (eb_r * b_r - eb_l * b_l),
            -np.roll(f_l, -1) / g + al * s * (eb_l * b_l - eb_r * b_r),
            f_l,
            f_r,
        ]
    )


def rhs_traffic_destab(t, y, par):
    """Destabilising trafficking feedback, ESM equations (S3)-(S8)."""
    return _rhs_traffic(
        y,
        par,
        lambda c: hill(c, 1, par["etaD"], par["kappaD"], par["nD"]),
        stabilising=False,
    )


def rhs_traffic_stab(t, y, par):
    """Stabilising trafficking feedback, ESM equations (S9)-(S14)."""
    return _rhs_traffic(
        y,
        par,
        lambda c: hill(c, par["muD"], 1, par["rhoD"], par["mD"]),
        stabilising=True,
    )


def rhs_degradation(t, y, par):
    """Degradation feedback, ESM equations (S17)-(S22).

    Production rates may be per-cell arrays. The optional first-order
    turnover ``lam`` of unbound protein is used only in figure S5(n),(o).
    """
    a_l, a_r, b_l, b_r, c_l, c_r = unpack(y)
    b_rm, b_lp, c_rm, c_lp = neighbours(b_l, b_r, c_l, c_r)
    be, ze, lam = par["beta"], par["zeta"], par.get("lam", 0.0)
    tha, thb = par["theta_a"], par["theta_b"]
    wa, wb = par["omega_a"], par["omega_b"]

    def deg(c):
        return hill(c, 1, par["Pi"], par["tau"], par["p"])

    f_l = a_l * b_rm - be * c_l
    f_r = a_r * b_lp - be * c_r
    return np.concatenate(
        [
            -f_l + tha * (a_r - a_l) + wa - lam * a_l,
            -f_r + tha * (a_l - a_r) + wa - lam * a_r,
            -np.roll(f_r, 1) + thb * (b_r - b_l) + wb - lam * b_l,
            -np.roll(f_l, -1) + thb * (b_l - b_r) + wb - lam * b_r,
            f_l - ze * deg(c_rm) * c_l,
            f_r - ze * deg(c_lp) * c_r,
        ]
    )


# ---------------------------------------------------------------------------
# Parameters (main text, table 1)
# ---------------------------------------------------------------------------
P_BIND_DESTAB = dict(
    gamma=1.0, nu=0.1, delta=0.14, sigma=1.0,
    eta=30.0, kappa=0.3, n=2.0, mu=1.0, rho=1.0, m=2.0,
)
P_BIND_STAB = dict(P_BIND_DESTAB, eta=1.0, mu=30.0)
P_TRAF_DESTAB = dict(
    gamma=1.0, nu=0.5, sigma=1.0, alpha=0.006,
    etaD=30.0, kappaD=0.3, nD=2.0,
)
P_TRAF_STAB = dict(
    gamma=1.0, nu=0.5, sigma=1.0, alpha=0.006,
    muD=30.0, rhoD=0.1, mD=2.0,
)
P_DEGRAD = dict(
    beta=0.006, zeta=0.06, theta_a=0.1, theta_b=0.1,
    omega_a=0.036, omega_b=0.036, Pi=30.0, tau=0.3, p=2.0,
)

# Mechanism and feedback sign: (label, rhs, parameters, single, double clone).
VARIANTS = {
    "binding_destab": (
        "Binding (destab.)", rhs_binding, P_BIND_DESTAB, "a", "ab"
    ),
    "binding_stab": ("Binding (stab.)", rhs_binding, P_BIND_STAB, "a", "ab"),
    "traffic_destab": (
        "Trafficking (destab.)", rhs_traffic_destab, P_TRAF_DESTAB, "a", "ab"
    ),
    "traffic_stab": (
        "Trafficking (stab.)", rhs_traffic_stab, P_TRAF_STAB, "a", "ab"
    ),
    "degradation_under": (
        "Degradation (underexp.)", rhs_degradation, P_DEGRAD,
        "a_under", "ab_under",
    ),
    "degradation_over": (
        "Degradation (overexp.)", rhs_degradation, P_DEGRAD,
        "a_over", "ab_over",
    ),
}
CLONE_LABEL = {
    "a": "$a^-$",
    "ab": "$a^-b^-$",
    "a_under": "$a^-$",
    "ab_under": "$a^-b^-$",
    "a_over": "$a^+$",
    "ab_over": "$a^+b^+$",
}


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
def ic_uniform(n=None, eps=EPS):
    """Initial state with every cell biased to the right in ``a``."""
    n = N_RING if n is None else n
    return np.concatenate(
        [
            np.full(n, 0.5) - eps,
            np.full(n, 0.5) + eps,
            np.full(n, 0.5),
            np.full(n, 0.5),
            np.zeros(n),
            np.zeros(n),
        ]
    )


def clone_problem(base, clone, omega_ratio=1.0, retained=0.1, **override):
    """Return the initial state and parameters for a simulated clone.

    In the conservative models ('a', 'ab') clone cells keep a fraction
    ``retained`` of their protein. In the degradation model production is
    altered in the clone, and ``omega_ratio`` scales b production.
    """
    y = ic_uniform().reshape(6, N_RING)
    par = dict(base, **override)
    deg = "_" in clone
    level = 0.1 if deg else retained
    y[0, CLONE] = level / 2 - EPS
    y[1, CLONE] = level / 2 + EPS
    if clone.startswith("ab"):
        y[2:4, CLONE] = level / 2
    if deg:
        wa = np.full(N_RING, par["omega_a"])
        wb = wa.copy()
        new = 0.0 if clone.endswith("under") else OMEGA_OVER
        wa[CLONE] = new
        if clone.startswith("ab"):
            wb[CLONE] = new
        par.update(omega_a=wa, omega_b=wb * omega_ratio)
    return y.reshape(-1), par


def solve(rhs, y0, t_end, par, rtol=1e-8, atol=1e-10, **kwargs):
    """Integrate ``rhs`` with LSODA."""
    sol = solve_ivp(
        rhs, (0.0, t_end), y0, args=(par,), method="LSODA",
        rtol=rtol, atol=atol, **kwargs,
    )
    if not sol.success:
        print(f"  warning: {rhs.__name__}: {sol.message}")
    return sol


def clone_state(rhs, base, clone, t_end=T_END, **kwargs):
    """Final ring state of a clone simulation."""
    y0, par = clone_problem(base, clone, **kwargs)
    return solve(rhs, y0, t_end, par).y[:, -1]


# ---------------------------------------------------------------------------
# Read-outs (main text, section 2.3)
# ---------------------------------------------------------------------------
# Wild-type cells in ring order, so that neighbouring entries are neighbours.
WILD_TYPE = [
    (max(CLONE) + 1 + k) % N_RING for k in range(N_RING - len(CLONE))
]


def count_reversed(c_l, c_r):
    """Number of reversed wild-type cells."""
    return int(np.sum((np.asarray(c_r) - c_l)[WILD_TYPE] < -THRESH))


def antiphase_fraction(p, rel_tol=0.05, abs_floor=1e-6):
    """Antiphase fraction S of a within-cell asymmetry ``p``."""
    v = np.asarray(p, dtype=float)[WILD_TYPE]
    scale = np.abs(v).max()
    if scale <= abs_floor:
        return 0.0
    big = np.abs(v) >= rel_tol * scale
    keep = big[:-1] & big[1:]
    flips = (v[:-1] * v[1:] < 0) & keep
    return float(flips.sum() / keep.sum()) if keep.any() else 0.0


def unbound_asymmetry(x_l, x_r):
    """Unbound asymmetry U, main-text equation (11)."""
    left, right = np.asarray(x_l)[WILD_TYPE], np.asarray(x_r)[WILD_TYPE]
    return float(np.abs(right - left).sum() / (left + right).sum())


def clone_metrics(state):
    """Reversed cells, S_c, S_a and U_a for a ring state."""
    a_l, a_r, b_l, b_r, c_l, c_r = unpack(state)
    return dict(
        n_rev=count_reversed(c_l, c_r),
        S_c=antiphase_fraction(c_r - c_l),
        S_a=antiphase_fraction(a_r - a_l),
        U_a=unbound_asymmetry(a_l, a_r),
    )


# ---------------------------------------------------------------------------
# Binding-model steady states (ESM, section S2.1)
# ---------------------------------------------------------------------------
def binding_l(x, y, par):
    """L_x(x, y) of ESM equation (S24); L_y(x, y) is binding_l(y, x)."""
    k = hill(x, 1, par["mu"], par["rho"], par["m"])
    v = hill(y, 1, par["eta"], par["kappa"], par["n"])
    return k * (1 - x - y) * (par["gamma"] - x - y) - 4 * par["nu"] * v * x


def binding_suss(par):
    """Complex level of the binding-model unpolarised steady state."""
    top = 0.5 * min(1, par["gamma"]) - 1e-9
    return brentq(lambda c: binding_l(c, c, par), 1e-9, top)


def binding_equilibria(par, xmax=0.65):
    """Intersections of L_x = 0 and L_y = 0 from a grid of guesses."""
    eqs, cap = [], min(1, par["gamma"])

    def resid(v):
        return [binding_l(v[0], v[1], par), binding_l(v[1], v[0], par)]

    grid = np.linspace(0.01, xmax - 0.01, 25)
    for x0 in grid:
        for y0 in grid:
            if x0 + y0 > 0.95 * cap:
                continue
            xy = fsolve(resid, [x0, y0])
            ok = np.max(np.abs(resid(xy))) < 1e-8 and min(xy) > 0
            new = not any(np.max(np.abs(e - xy)) < 1e-4 for e in eqs)
            if ok and sum(xy) < cap and new:
                eqs.append(xy)
    return np.array(eqs).reshape(-1, 2)


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------
def save(fig, stem):
    """Write ``fig`` as PDF and PNG."""
    os.makedirs(OUTDIR, exist_ok=True)
    for ext, kwargs in (("pdf", {}), ("png", {"dpi": 180})):
        path = os.path.join(OUTDIR, f"{stem}.{ext}")
        fig.savefig(path, bbox_inches="tight", **kwargs)
    plt.close(fig)


def plabel(ax, letter, text="", size=10):
    """Panel label such as '(a) Binding'."""
    ax.set_title(f"({letter}) {text}".rstrip(), loc="left", fontsize=fs(size))


def stacked(label):
    """Put a parenthesised qualifier on its own line."""
    return label.replace(" (", "\n(")


def shade_clone(ax):
    ax.axvspan(min(CLONE), max(CLONE) + 1, alpha=0.10, color="red")


def _strip_width(fig, text, size):
    """Width (figure fraction) of a rotated row label."""
    lines = text.count("\n") + 1
    return lines * fs(size) * 1.4 / (fig.get_figwidth() * 72)


def finalise_layout(fig, rows=(), size=10, wspace=0.05, hspace=0.03):
    """Fix a constrained layout and add rotated row labels on the left."""
    fig.get_layout_engine().set(wspace=wspace, hspace=hspace)
    fig.draw_without_rendering()
    fig.set_layout_engine("none")
    if rows:
        left = max(_strip_width(fig, text, size) for _, text in rows) + 0.016
        for ax in fig.axes:
            p = ax.get_position()
            ax.set_position(
                [left + p.x0 * (1 - left), p.y0, p.width * (1 - left),
                 p.height]
            )
        fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    inverse = fig.transFigure.inverted()
    for ax, text in rows:
        bb = ax.get_tightbbox(renderer).transformed(inverse)
        half = 0.5 * _strip_width(fig, text, size)
        fig.text(
            max(bb.x0 - 0.008 - half, half), 0.5 * (bb.y0 + bb.y1), text,
            rotation=90, ha="center", va="center", fontsize=fs(size),
        )


def _profile_xy(c_l, c_r):
    """Outline of a profile in which cell i spans [i, i + 1]."""
    n = len(c_l)
    xs = np.repeat(np.arange(n), 4) + np.tile([0, 0, 1, 1], n)
    ys = np.column_stack([np.zeros(n), c_l, c_r, np.zeros(n)]).ravel()
    return xs, ys


def draw_cells(ax, c_l, c_r, colour, alpha=0.85):
    """One filled trapezoid per cell, from c^L on the left to c^R."""
    for i in range(len(c_l)):
        ax.fill(
            [i, i + 1, i + 1, i], [0, 0, c_r[i], c_l[i]],
            facecolor=colour, edgecolor="none", alpha=alpha, zorder=1,
        )
    ax.plot(*_profile_xy(c_l, c_r), color="k", lw=0.6, zorder=3)


def add_polarity_arrows(ax, c_l, c_r, ymax, thresh=1e-3):
    """Arrow above each wild-type cell, red where polarity is reversed."""
    ay = ymax * 1.09
    ax.set_ylim(0, ymax * 1.22)
    for i in WILD_TYPE:
        p = c_r[i] - c_l[i]
        if abs(p) < thresh:
            continue
        if p > 0:
            x0, x1, col = i + 0.16, i + 0.84, "#333333"
        else:
            x0, x1, col = i + 0.84, i + 0.16, RED
        ax.annotate(
            "", xy=(x1, ay), xytext=(x0, ay),
            arrowprops=dict(
                arrowstyle="-|>", color=col, lw=fs(1.0), mutation_scale=fs(9)
            ),
        )


class LowerBoundLocator(mticker.Locator):
    """Round-number ticks that also label the lower end of the axis."""

    def __init__(self, nbins=4):
        self.nbins = nbins

    def __call__(self):
        return self.tick_values(*self.axis.get_view_interval())

    def tick_values(self, vmin, vmax):
        span = vmax - vmin
        raw = span / self.nbins
        mag = 10.0 ** np.floor(np.log10(raw))
        step = next(k * mag for k in (1, 2, 2.5, 5, 10) if k * mag >= raw)
        start = np.ceil(vmin / step) * step
        ticks = [
            t
            for t in np.arange(start, vmax + 0.5 * step, step)
            if vmin < t <= vmax + 1e-9
        ]
        if ticks and ticks[0] - vmin < 0.10 * span:
            ticks = ticks[1:]
        return np.array([vmin] + ticks)


# ---------------------------------------------------------------------------
# Figure 2: onset of polarity
# ---------------------------------------------------------------------------
def _bifurcation_axis(ax, rhs, base, key, values, xlabel, hysteresis, ylab):
    """Single-cell steady states against one parameter.

    Solid lines start from the initial bias. With ``hysteresis``, dashed
    lines show the state reached from a polarised cell where it differs.
    """

    def sweep(y0):
        out = np.array(
            [
                solve(
                    rhs, y0, 1e5, dict(base, **{key: float(v)}),
                    rtol=1e-10, atol=1e-12,
                ).y[4:6, -1]
                for v in values
            ]
        )
        return out[:, 0], out[:, 1]

    c_l, c_r = sweep(ic_uniform(1))
    ax.plot(values, c_l, "-", color=BLUE, lw=1.4, label=r"$c^L$")
    ax.plot(values, c_r, "-", color=RED, lw=1.4, label=r"$c^R$")
    if hysteresis:
        polarised = np.array([0.05, 0.95, 0.95, 0.05, 0.0, 0.0])
        c_l2, c_r2 = sweep(polarised)
        differ = np.abs((c_r2 - c_l2) - (c_r - c_l)) > 1e-3
        ax.plot(
            values, np.where(differ, c_l2, np.nan), "--", color=BLUE, lw=1.4
        )
        ax.plot(
            values, np.where(differ, c_r2, np.nan), "--", color=RED, lw=1.4
        )
    ax.set_xlabel(xlabel, fontsize=fs(9))
    if ylab:
        ax.set_ylabel(r"Steady-state $c^{L,R}$", fontsize=fs(9))
    ax.set_xlim(values[0], values[-1])
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(LowerBoundLocator())
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:g}"))
    ax.tick_params(labelsize=fs(8))


def fig_onset():
    """Figure 2: polarisation in the three models and its onset."""
    models = [
        ("Binding", rhs_binding, P_BIND_DESTAB, BLUE, "-"),
        ("Trafficking", rhs_traffic_destab, P_TRAF_DESTAB, GREEN, "--"),
        ("Degradation", rhs_degradation, P_DEGRAD, ORANGE, ":"),
    ]
    set_text_scale(13.5)
    legend_kw = dict(
        frameon=False, fontsize=fs(6.5), ncol=3, loc="upper center",
        columnspacing=1.0, handlelength=1.6, handletextpad=0.5,
        borderaxespad=0.15,
    )
    fig = plt.figure(figsize=(13.5, 13.0), layout="constrained")
    gs = fig.add_gridspec(4, 4, height_ratios=[1.05, 1, 1, 1])
    ax_a = fig.add_subplot(gs[0, 0:2])
    ax_b = fig.add_subplot(gs[0, 2:4])

    # (a) time courses (heavy c^R, light c^L), (b) steady-state profiles
    t = np.linspace(0, 150, 600)
    finals = {}
    for name, rhs, par, col, ls in models:
        sol = solve(rhs, ic_uniform(), T_END, par, dense_output=True)
        traj = sol.sol(t).reshape(6, N_RING, -1)
        ax_a.plot(t, traj[5, 0], ls, color=col, lw=1.7, label=name)
        ax_a.plot(t, traj[4, 0], ls, color=col, lw=1.0, alpha=0.55)
        finals[name] = unpack(sol.sol(T_END))
    ax_a.set(
        xlabel=r"Time, $t$", ylabel=r"$c^{L,R}(t)$",
        xlim=(0, 150), ylim=(0, 0.80),
    )
    ax_a.legend(**legend_kw)
    plabel(ax_a, "a")

    draw_cells(ax_b, finals["Binding"][4], finals["Binding"][5], BLUE)
    for name, _, _, col, ls in models[1:]:
        xs, ys = _profile_xy(finals[name][4], finals[name][5])
        ax_b.plot(xs, ys, color=col, lw=1.1, ls=ls, zorder=4)
    ax_b.set(
        xlabel="Cell number", ylabel=r"$c$", xlim=(0, N_RING), ylim=(0, 0.68)
    )
    handles = [
        Line2D([0], [0], color=BLUE, lw=4, alpha=0.85),
        Line2D([0], [0], color=GREEN, lw=1.3, ls="--"),
        Line2D([0], [0], color=ORANGE, lw=1.3, ls=":"),
    ]
    ax_b.legend(handles, [m[0] for m in models], **legend_kw)
    plabel(ax_b, "b")

    # (c)-(l): bifurcation diagrams. Sharpness sweeps (odd columns) also
    # start from a polarised cell to reveal tristability.
    def lin(a, b):
        return np.linspace(a, b, 120)

    grid = [
        ("Binding", [
            (rhs_binding, P_BIND_DESTAB, "eta", lin(1, 40),
             "Destabilising\nstrength, $\\eta$"),
            (rhs_binding, P_BIND_DESTAB, "n", lin(0.5, 10),
             "Destabilising\nsharpness, $n$"),
            (rhs_binding, P_BIND_STAB, "mu", lin(1, 40),
             "Stabilising\nstrength, $\\mu$"),
            (rhs_binding, P_BIND_STAB, "m", lin(0.5, 10),
             "Stabilising\nsharpness, $m$"),
        ]),
        ("Trafficking", [
            (rhs_traffic_destab, P_TRAF_DESTAB, "etaD", lin(1, 30),
             "Destabilising\nstrength, $\\eta_D$"),
            (rhs_traffic_destab, P_TRAF_DESTAB, "nD", lin(0.5, 25),
             "Destabilising\nsharpness, $n_D$"),
            (rhs_traffic_stab, P_TRAF_STAB, "muD", lin(1, 30),
             "Stabilising\nstrength, $\\mu_D$"),
            (rhs_traffic_stab, P_TRAF_STAB, "mD", lin(0.5, 25),
             "Stabilising\nsharpness, $m_D$"),
        ]),
        ("Degradation", [
            (rhs_degradation, P_DEGRAD, "Pi", lin(1, 30),
             "Feedback\nstrength, $\\Pi$"),
            (rhs_degradation, P_DEGRAD, "p", lin(0.5, 25),
             "Feedback\nsharpness, $p$"),
        ]),
    ]
    letters = iter("cdefghijkl")
    rows = []
    for r, (row_label, panels) in enumerate(grid, start=1):
        for c, (rhs, base, key, values, xlabel) in enumerate(panels):
            ax = fig.add_subplot(gs[r, c])
            _bifurcation_axis(
                ax, rhs, base, key, values, xlabel,
                hysteresis=c % 2 == 1, ylab=c == 0,
            )
            letter = next(letters)
            plabel(ax, letter, size=9)
            if letter == "c":
                ax.legend(frameon=False, fontsize=fs(6.5))
            if c == 0:
                rows.append((ax, row_label))
    finalise_layout(fig, rows, size=11)
    save(fig, "fig_onset")


# ---------------------------------------------------------------------------
# Figure 3: clone phenotypes in the complex
# ---------------------------------------------------------------------------
def fig_clone_complex():
    """Figure 3: complex profiles around single and double clones."""
    set_text_scale(10, frac=0.92)
    fig, axes = plt.subplots(6, 2, figsize=(10, 15), layout="constrained")
    letters = iter("abcdefghijkl")
    rows = []
    for r, (label, rhs, base, single, double) in enumerate(VARIANTS.values()):
        for c, (clone, kind) in enumerate(
            [(single, "Single"), (double, "Double")]
        ):
            _, _, _, _, c_l, c_r = unpack(clone_state(rhs, base, clone))
            ax = axes[r, c]
            shade_clone(ax)
            draw_cells(ax, c_l, c_r, BLUE)
            add_polarity_arrows(ax, c_l, c_r, max(c_l.max(), c_r.max()))
            ax.set(xlim=(0, N_RING), ylabel=r"$c$")
            plabel(ax, next(letters), f"{kind} {CLONE_LABEL[clone]}")
            if r == 5:
                ax.set_xlabel("Cell number")
            if c == 0:
                rows.append((ax, stacked(label)))
    finalise_layout(fig, rows)
    save(fig, "fig_clone_complex")


# ---------------------------------------------------------------------------
# Figure 4: unbound proteins around double clones
# ---------------------------------------------------------------------------
def fig_clone_unbound():
    """Figure 4: unbound proteins and read-outs around double clones."""
    states = {
        key: clone_state(rhs, base, double)
        for key, (_, rhs, base, _, double) in VARIANTS.items()
    }
    set_text_scale(10, frac=0.92)
    fig = plt.figure(figsize=(10, 12), layout="constrained")
    gs = fig.add_gridspec(5, 2, height_ratios=[1, 1, 1, 0.62, 1.15])
    letters = iter("abcdefghi")
    rows = []
    species = [(0, "$a$", ORANGE), (2, "$b$", GREEN)]

    # (a)-(f) unbound a and b
    for r, key in enumerate(
        ["binding_destab", "traffic_destab", "degradation_over"]
    ):
        y = states[key].reshape(6, N_RING)
        for c, (k, sp, col) in enumerate(species):
            ax = fig.add_subplot(gs[r, c])
            shade_clone(ax)
            draw_cells(ax, y[k], y[k + 1], col)
            ax.set(xlim=(0, N_RING), ylabel=sp)
            plabel(ax, next(letters), f"Unbound {sp}")
            if key.startswith("degradation"):
                ax.set(yscale="log", ylim=(1e-2, 1.5e3))
                ax.yaxis.set_major_locator(mticker.LogLocator(numticks=6))
                ax.tick_params(labelbottom=False)
            else:
                ax.set(ylim=(0, None), xlabel="Cell number")
            if c == 0:
                rows.append((ax, stacked(VARIANTS[key][0])))

    # (g),(h) within-cell asymmetry under degradation feedback
    y = states["degradation_over"].reshape(6, N_RING)
    for c, (k, sp, col) in enumerate(species):
        ax = fig.add_subplot(gs[3, c])
        s = sp.strip("$")
        shade_clone(ax)
        ax.axhline(0.0, color="0.55", lw=0.7, zorder=1)
        ax.bar(
            np.asarray(WILD_TYPE) + 0.5, (y[k + 1] - y[k])[WILD_TYPE],
            width=0.86, color=col, edgecolor="k", lw=0.4, zorder=2,
        )
        ax.set(
            xlim=(0, N_RING), xlabel="Cell number",
            ylabel=f"${s}^{{R}} - {s}^{{L}}$",
        )
        ax.yaxis.set_major_locator(mticker.MaxNLocator(5, symmetric=True))
        plabel(ax, next(letters), f"Within-cell asymmetry in {sp}")
        if c == 0:
            rows.append((ax, "Degradation\n(asymmetry)"))

    # (i) read-outs for all six variants
    ax = fig.add_subplot(gs[4, :])
    metrics = [clone_metrics(s) for s in states.values()]
    x, w = np.arange(len(VARIANTS)), 0.27
    bars = zip(
        (-w, 0, w),
        ("U_a", "S_a", "S_c"),
        (r"$U_a$", r"$S_a$", r"$S_c$"),
        READOUT_COLOURS,
    )
    for dx, field, lab, col in bars:
        values = [m[field] for m in metrics]
        ax.bar(x + dx, values, w, color=col, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [stacked(v[0]) for v in VARIANTS.values()], fontsize=fs(8)
    )
    ax.set(ylabel="Read-out value", ylim=(0, 1.32))
    ax.legend(
        frameon=False, fontsize=fs(8), ncol=3, loc="upper center",
        columnspacing=1.4, handlelength=1.5, borderaxespad=0.3,
    )
    plabel(ax, next(letters), "Read-outs around a double clone")
    finalise_layout(fig, rows)
    save(fig, "fig_clone_unbound")


# ---------------------------------------------------------------------------
# Figure 5: range of non-autonomy
# ---------------------------------------------------------------------------
def fig_range():
    """Figure 5: reversed cells against feedback strength."""
    strengths = np.arange(1, 42, 2, dtype=float)
    panels = [
        ("binding_destab", "eta",
         r"Destabilising feedback strength, $\eta$", ""),
        ("binding_stab", "mu",
         r"Stabilising feedback strength, $\mu$", ""),
        ("traffic_destab", "etaD",
         r"Destabilising feedback strength, $\eta_D$", ""),
        ("traffic_stab", "muD",
         r"Stabilising feedback strength, $\mu_D$", ""),
        ("degradation_under", "Pi",
         r"Feedback strength, $\Pi$", "Underexpression"),
        ("degradation_over", "Pi",
         r"Feedback strength, $\Pi$", "Overexpression"),
    ]
    set_text_scale(9)
    fig, axes = plt.subplots(3, 2, figsize=(9, 9), layout="constrained")
    rows = []
    for k, (ax, (key, par, xlabel, title)) in enumerate(
        zip(axes.flat, panels)
    ):
        label, rhs, base, single, double = VARIANTS[key]
        ax.axvline(
            CLONE_STRENGTH, color="0.45", ls=(0, (4, 3)), lw=0.9, zorder=0
        )
        for clone, mk, col in [(single, "^", BLUE), (double, "o", ORANGE)]:
            rev = [
                count_reversed(
                    *unpack(clone_state(rhs, base, clone, **{par: v}))[4:]
                )
                for v in strengths
            ]
            ax.plot(
                strengths, rev, mk, color=col, ms=6,
                label=f"{CLONE_LABEL[clone]} clone",
            )
        ax.set(
            xlabel=xlabel, ylabel="# cells with\nreversed polarity",
            xlim=(strengths[0], strengths[-1]), ylim=(0, None),
        )
        ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
        plabel(ax, "abcdef"[k], title)
        ax.legend(frameon=False)
        if k % 2 == 0:
            rows.append((ax, label.split(" ")[0]))
    finalise_layout(fig, rows, wspace=0.09)
    save(fig, "fig_range")


# ---------------------------------------------------------------------------
# Figure S2: multistability of the binding model
# ---------------------------------------------------------------------------
def fig_s_multistability():
    """Figure S2: nullclines, equilibria and the tristable regime."""
    base = dict(
        gamma=1.0, nu=2.0, eta=1.0, kappa=0.3, n=2.0, mu=1.0, rho=1.0, m=2.0
    )
    cases = [
        ("a", base, "Monostable (1 equilibrium)"),
        ("b", dict(base, eta=50.0), "Bistable (3 equilibria, destab.)"),
        ("c", dict(base, mu=100.0), "Bistable (3 equilibria, stab.)"),
        ("d", dict(base, eta=5.0, mu=20.0, rho=0.25, m=5.0),
         "Tristable (5 equilibria)"),
    ]
    xmax = 0.65
    grid = np.linspace(0.001, xmax, 400)
    xg, yg = np.meshgrid(grid, grid)

    set_text_scale(8.5, frac=0.86)
    fig, axes = plt.subplots(3, 2, figsize=(8.5, 11.1), layout="constrained")
    for ax, (letter, par, desc) in zip(axes.flat, cases):
        inside = (xg + yg) < min(1, par["gamma"]) - 0.001
        for z, col in [
            (binding_l(xg, yg, par), "tab:red"),
            (binding_l(yg, xg, par), "tab:blue"),
        ]:
            ax.contour(
                xg, yg, np.where(inside, z, np.nan), levels=[0],
                colors=col, linewidths=1.5,
            )
        ax.plot([0, xmax], [0, xmax], "k--", lw=0.5, alpha=0.3)
        eqs = binding_equilibria(par, xmax)
        ax.plot(eqs[:, 0], eqs[:, 1], "ko", ms=5, zorder=5)
        ax.set(
            xlabel=r"$x$", ylabel=r"$y$", xlim=(0, xmax), ylim=(0, xmax),
            aspect="equal",
        )
        plabel(ax, letter, desc, size=8)
        if letter == "a":
            ax.legend(
                [Line2D([0], [0], color="tab:red", lw=1.5),
                 Line2D([0], [0], color="tab:blue", lw=1.5)],
                [r"$\mathcal{L}_x = 0$", r"$\mathcal{L}_y = 0$"],
                frameon=False, fontsize=fs(8),
            )

    # (e),(f): with fast exchange, dx/dt = L_x / 4 and dy/dt = L_y / 4
    par = cases[3][1]
    c0 = binding_suss(par)

    def cell(t, s):
        return [binding_l(s[0], s[1], par) / 4, binding_l(s[1], s[0], par) / 4]

    tt = np.linspace(0, 20, 400)
    runs = [
        (axes[2, 0], "e", 0.02, r"Small bias $\to$ unpolarised"),
        (axes[2, 1], "f", 0.05, r"Larger bias $\to$ polarised"),
    ]
    for ax, letter, amp, desc in runs:
        sol = solve_ivp(
            cell, [0, tt[-1]], [max(c0 - amp, 1e-4), c0 + amp],
            rtol=1e-9, atol=1e-11, dense_output=True,
        )
        xx = sol.sol(tt)
        ax.plot(tt, xx[0], color=BLUE, label=r"$c^L$")
        ax.plot(tt, xx[1], "--", color=BLUE, label=r"$c^R$")
        ax.axhline(c0, color="gray", ls=":", lw=0.8, label="SUSS")
        ax.set(xlabel=r"Time, $t$", ylabel=r"$c^{L,R}$", ylim=(-0.02, 0.6))
        plabel(ax, letter, f"{desc} ($A={amp}$)", size=8)
        ax.legend(fontsize=fs(7), loc="center right", frameon=False)
    finalise_layout(fig)
    save(fig, "figS_multistability")


# ---------------------------------------------------------------------------
# Figure S3: stability discriminants
# ---------------------------------------------------------------------------
def _disc_binding(par, key):
    """psi (key 'eta') or phi (key 'mu') at the binding-model SUSS."""
    c, g = binding_suss(par), par["gamma"]
    ab = 0.5 * (1 - 2 * c) * (g - 2 * c) / (2 * g)
    v = hill(c, 1, par["eta"], par["kappa"], par["n"])
    if key == "eta":
        dv = hill_deriv(c, 1, par["eta"], par["kappa"], par["n"])
        return par["nu"] * (v - c * dv)
    dk = hill_deriv(c, 1, par["mu"], par["rho"], par["m"])
    return par["nu"] * v - g * ab * dk


def _disc_trafficking(par, key):
    """Delta (key 'etaD') or Omega (key 'muD') at the trafficking SUSS."""
    g, nu = par["gamma"], par["nu"]
    c = brentq(
        lambda c: (1 - 2 * c) * (g - 2 * c) - 4 * nu * c,
        1e-9, 0.5 * min(1, g) - 1e-9,
    )
    if key == "etaD":
        args, sign = (1, par["etaD"], par["kappaD"], par["nD"]), -1
    else:
        args, sign = (par["muD"], 1, par["rhoD"], par["mD"]), 1
    return nu * (hill(c, *args) + sign * 2 * c * hill_deriv(c, *args))


def _disc_degradation(par, key):
    """Y at the degradation-model SUSS."""
    args = (1, par["Pi"], par["tau"], par["p"])
    c = brentq(
        lambda c: hill(c, *args) - par["omega_a"] / (par["zeta"] * c),
        1e-6,
        10.0,
    )
    return hill(c, *args) - c * hill_deriv(c, *args)


def fig_s_discriminants():
    """Figure S3: discriminants against feedback strength."""
    panels = [
        ("a", "Binding", _disc_binding, [
            (P_BIND_DESTAB, "eta", 40, r"$\psi$ (destab., vs $\eta$)"),
            (P_BIND_STAB, "mu", 40, r"$\phi$ (stab., vs $\mu$)"),
        ]),
        ("b", "Trafficking", _disc_trafficking, [
            (P_TRAF_DESTAB, "etaD", 30, r"$\Delta$ (destab., vs $\eta_D$)"),
            (P_TRAF_STAB, "muD", 30, r"$\Omega$ (stab., vs $\mu_D$)"),
        ]),
        ("c", "Degradation", _disc_degradation, [
            (P_DEGRAD, "Pi", 30, r"$\mathcal{Y}$ (vs $\Pi$)"),
        ]),
    ]
    set_text_scale(12)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    for ax, (letter, title, fn, curves) in zip(axes, panels):
        ax.axhline(0, color="0.6", lw=0.8)
        for (par, key, top, lab), col in zip(curves, (BLUE, ORANGE)):
            x = np.linspace(1, top, 200)
            y = [fn(dict(par, **{key: v}), key) for v in x]
            ax.plot(x, y, "-", color=col, lw=1.6, label=lab)
        plabel(ax, letter, title)
        ax.set(xlabel="Feedback strength", ylabel="Discriminant")
        y0, y1 = ax.get_ylim()
        ax.set_ylim(y0 - 0.40 * (y1 - y0), y1)  # room for the legend
        ax.legend(frameon=False, fontsize=fs(7), loc="lower left")
    finalise_layout(fig, wspace=0.08)
    save(fig, "figS_discriminants")


# ---------------------------------------------------------------------------
# Figure S4: coarsening and the clone-induced front
# ---------------------------------------------------------------------------
def fig_s_spacetime():
    """Figure S4: random initial bias, and the front around a clone."""
    par, n = P_BIND_DESTAB, N_RING

    def polarity(y0, tmax, npts):
        sol = solve(
            rhs_binding, y0, tmax, par, rtol=1e-7, atol=1e-9,
            t_eval=np.linspace(0, tmax, npts),
        )
        return sol.t, sol.y[5 * n:] - sol.y[4 * n:5 * n]

    def random_start(seed):
        eps = np.random.default_rng(seed).uniform(-0.05, 0.05, n)
        return ic_uniform(eps=eps)

    def kymograph(subfig, ax, t, pol, letter, title):
        vmax = np.max(np.abs(pol))
        im = ax.pcolormesh(
            np.arange(n), t, pol.T, cmap="RdBu", vmin=-vmax, vmax=vmax,
            shading="nearest",
        )
        ax.set(xlabel="Cell number", ylabel=r"Time, $t$")
        plabel(ax, letter, title)
        subfig.colorbar(im, ax=ax, label=r"$c^R-c^L$")

    set_text_scale(11.5)
    with plt.rc_context({"font.size": fs(9), "axes.linewidth": 0.8}):
        fig = plt.figure(figsize=(11.5, 8.0), layout="constrained")
        top, bottom = fig.subfigures(2, 1, height_ratios=[1.3, 1])
        ax_top, ax_bot = top.subplots(1, 2), bottom.subplots(1, 3)

        t, pol = polarity(random_start(2), 2500, 200)
        kymograph(top, ax_top[0], t, pol, "a", "Coarsening from random bias")
        t, pol = polarity(clone_problem(par, "a")[0], 150, 600)
        kymograph(
            top, ax_top[1], t, pol, "b", r"Front around a single $a^-$ clone"
        )
        for xb in (min(CLONE) - 0.5, max(CLONE) + 0.5):
            ax_top[1].plot([xb, xb], [0, t[-1]], "k--", lw=0.8)
        ax_top[1].text(
            np.mean(CLONE), t[-1] * 0.93, "clone", ha="center", va="top",
            fontsize=fs(8),
        )

        for ax, letter, seed in zip(ax_bot, "cde", (2, 5, 9)):
            final = polarity(random_start(seed), 2500, 200)[1][:, -1]
            colours = [BLUE if v > 0 else RED for v in final]
            ax.bar(np.arange(n), final, width=0.9, color=colours)
            ax.axhline(0, color="k", lw=0.6)
            sign = np.sign(final)
            defects = int(np.sum(sign != np.roll(sign, 1)))
            plabel(ax, letter, f"Seed {seed} ({defects} defects)", size=9)
            ax.set(xlabel="Cell number", ylabel=r"$c^R-c^L$")
        save(fig, "figS_spacetime")


# ---------------------------------------------------------------------------
# Figure S5: robustness to partner asymmetry
# ---------------------------------------------------------------------------
GAMMAS = [0.25, 0.5, 1.0, 2.0, 4.0]
SIGMAS = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
THETA_RATIOS = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
OMEGA_RATIOS = [0.25, 0.5, 0.8, 1.0, 1.25, 2.0, 4.0]
LAMBDA_TURNOVER = 0.003
CONSERVATIVE = ["binding_destab", "binding_stab", "traffic_destab",
                "traffic_stab"]


def _fmt_unit(v):
    """Compact label for a value in [0, 1], e.g. '.38'."""
    return "0" if v <= 0 else "1" if v >= 1 else f"{v:.2f}"[1:]


def _sweep_metrics(rhs, base, clone, **kwargs):
    return clone_metrics(clone_state(rhs, base, clone, T_SWEEP, **kwargs))


def fig_s_robustness():
    """Figure S5: double-clone read-outs under partner asymmetry."""
    observables = [
        ("n_rev", "Reversed cells", 12, "Reds", lambda v: f"{v:.0f}"),
        ("S_c", "Antiphase fraction $S_{c}$", 1, "Purples", _fmt_unit),
        ("U_a", "Asymmetry $U_a$", 1, "Blues", _fmt_unit),
    ]
    set_text_scale(12.5, frac=0.95)
    fig = plt.figure(figsize=(12.5, 13.0), layout="constrained")
    top, bot = fig.subfigures(2, 1, height_ratios=[4.0, 1.25])
    axes = np.vstack([top.subplots(4, 3), bot.subplots(1, 3)])
    letters = iter("abcdefghijklmno")
    rows = []

    # (a)-(l) conservative models over (gamma, sigma)
    for i, key in enumerate(CONSERVATIVE):
        label, rhs, base, _, double = VARIANTS[key]
        print(f"  {key}")
        results = np.empty((len(GAMMAS), len(SIGMAS)), dtype=object)
        for (gi, g), (si, s) in (
            ((gi, g), (si, s))
            for gi, g in enumerate(GAMMAS)
            for si, s in enumerate(SIGMAS)
        ):
            results[gi, si] = _sweep_metrics(
                rhs, base, double, gamma=g, sigma=s
            )
        for j, (field, subtitle, vmax, cmap, fmt) in enumerate(observables):
            mat = np.vectorize(lambda m: m[field], otypes=[float])(results)
            ax = axes[i, j]
            im = ax.imshow(
                mat, origin="lower", aspect="auto", cmap=cmap,
                vmin=0, vmax=vmax,
            )
            ax.set_xticks(range(len(SIGMAS)))
            ax.set_yticks(range(len(GAMMAS)))
            ax.set_xticklabels(
                [f"{s:g}" for s in SIGMAS] if i == 3 else [], fontsize=fs(7)
            )
            ax.set_yticklabels(
                [f"{g:g}" for g in GAMMAS] if j == 0 else [], fontsize=fs(7)
            )
            if i == 3:
                ax.set_xlabel(r"$\sigma = D_B/D_A$", fontsize=fs(9))
            if j == 0:
                ax.set_ylabel(
                    r"$\gamma = B_{\mathrm{tot}}/A_{\mathrm{tot}}$",
                    fontsize=fs(9),
                )
                rows.append((ax, stacked(label)))
            plabel(ax, next(letters), subtitle, size=8)
            for (a, b), v in np.ndenumerate(mat):
                ax.text(
                    b, a, fmt(v), ha="center", va="center", fontsize=fs(7),
                    color="k" if v < 0.6 * vmax else "w",
                )
            ax.plot(
                SIGMAS.index(1.0), GAMMAS.index(1.0), marker="s", ms=13,
                mfc="none", mec="k", mew=1.6,
            )
            if i == 3:
                cbar = top.colorbar(
                    im, ax=list(axes[:4, j]), fraction=0.05, pad=0.02
                )
                cbar.ax.tick_params(labelsize=fs(7))

    # (m)-(o) degradation model
    print("  degradation")
    styles = [("ab_over", BLUE, "o"), ("ab_under", ORANGE, "s")]

    def antiphase_panel(ax, ratios, run, xlabel, title):
        for clone, col, mk in styles:
            res = [run(clone, r) for r in ratios]
            lab = CLONE_LABEL[clone]
            ax.plot(
                ratios, [m["S_a"] for m in res], marker=mk, color=col,
                label=lab + " (in $a$)",
            )
            ax.plot(
                ratios, [m["S_c"] for m in res], marker=mk, color=col,
                ls="--", alpha=0.55, label=lab + " (in $c$)",
            )
        ax.set_xscale("log")
        ax.set_xlabel(xlabel, fontsize=fs(8))
        ax.set_ylabel("antiphase fraction", fontsize=fs(8))
        ax.set_ylim(-0.05, 1.05)
        ax.axvline(1.0, color="k", lw=0.8, ls=":")
        plabel(ax, next(letters), title, size=7)

    antiphase_panel(
        axes[4, 0], THETA_RATIOS,
        lambda clone, r: _sweep_metrics(
            rhs_degradation, P_DEGRAD, clone, theta_b=0.1 * r
        ),
        r"diffusive asymmetry $\theta_{b}/\theta_{a}$", "Diffusive asymmetry",
    )
    rows.append((axes[4, 0], "Degradation"))

    ax = axes[4, 1]
    times = np.logspace(2, 5.3, 25)
    for lam, col in [(0.0, RED), (LAMBDA_TURNOVER, BLUE), (0.01, GREEN)]:
        y0, par = clone_problem(P_DEGRAD, "ab_over", lam=lam)
        sol = solve(rhs_degradation, y0, times[-1], par, t_eval=times)
        ax.plot(
            sol.t, np.max(sol.y[:4 * N_RING], axis=0), color=col,
            label=rf"$\lambda = {lam:g}$",
        )
    ax.set(xscale="log", yscale="log")
    ax.set_xlabel("time", fontsize=fs(8))
    ax.set_ylabel("max unbound concentration", fontsize=fs(8))
    plabel(ax, next(letters), r"Unbound pool vs $\lambda$", size=7)
    ax.legend(
        fontsize=fs(7), frameon=False, loc="upper left", handlelength=1.4,
        handletextpad=0.4, borderaxespad=0.3, labelspacing=0.3,
    )

    antiphase_panel(
        axes[4, 2], OMEGA_RATIOS,
        lambda clone, r: _sweep_metrics(
            rhs_degradation, P_DEGRAD, clone, lam=LAMBDA_TURNOVER,
            omega_ratio=r,
        ),
        r"production ratio $\omega_{b}/\omega_{a}$", "Production asymmetry",
    )
    axes[4, 2].axvspan(0.8, 1.25, color="k", alpha=0.07)

    finalise_layout(fig, rows, size=9)
    # Shared legend for (m) and (o), centred under the bottom row.
    renderer = fig.canvas.get_renderer()
    inverse = fig.transFigure.inverted()
    bbs = [a.get_tightbbox(renderer).transformed(inverse) for a in axes[4]]
    fig.legend(
        *axes[4, 0].get_legend_handles_labels(), loc="upper center",
        bbox_to_anchor=(
            0.5 * (bbs[0].x0 + bbs[-1].x1), min(b.y0 for b in bbs) - 0.006
        ),
        ncol=4, frameon=False, fontsize=fs(8), columnspacing=1.8,
        handlelength=2.0, handletextpad=0.5,
    )
    save(fig, "figS_robustness")


# ---------------------------------------------------------------------------
# Figures keyed by output file name.
FIGURES = {
    "fig_onset": fig_onset,
    "fig_clone_complex": fig_clone_complex,
    "fig_clone_unbound": fig_clone_unbound,
    "fig_range": fig_range,
    "figS_multistability": fig_s_multistability,
    "figS_discriminants": fig_s_discriminants,
    "figS_spacetime": fig_s_spacetime,
    "figS_robustness": fig_s_robustness,
}


def main(names):
    """Generate the named figures, or all of them."""
    for name in names or FIGURES:
        if name not in FIGURES:
            sys.exit(f"Unknown figure {name!r}. Choose from {list(FIGURES)}.")
        print(f"Generating {name}")
        FIGURES[name]()


if __name__ == "__main__":
    main(sys.argv[1:])
