"""Cell 8h: the regions of the (b, a) map worked out by hand for FitzHugh-Nagumo, f = u - u³ - v, g = ε(u - b v - a).

No network simulation: fixed points, fold, Hopf and Turing are closed form; the in-step test is a cycle average in the
small-ε limit (one integral per point); only the edge where a lone node's oscillation turns divergent (b < 0, a
homoclinic bifurcation, no formula) is found by running lone nodes.

    fixed points   b u³ + (1 - b) u - a = 0,  v = u - u³
    Jacobian       J = [[1 - 3u², -1], [ε, -εb]],  tr J = 1 - 3u² - εb,  det J = ε(1 - b + 3bu²)
    fold           det J = 0:  a = ± (2/3) |1 - b|^(3/2) / √(3|b|)        (cusp at b = 1, a = 0; min |a| = 1 at b = -1/2)
    Hopf           tr J = 0, det J > 0:  a = ± √((1 - εb)/3) (1 - 2b/3 - εb²/3)    (needs εb² < 1)
    Turing         a stable state with det(J + Λ diag(Du, Dv)) < 0 for one of the network's modes Λ.
                   Dv = 0: det/ε = 1 - b + 3bu² + b Du|Λ|, so only b < 0, at 3u² < 1/|b| + 1 - Du|Λ|max
    in step        a node difference δ on mode Λ: δu is damped fast and follows δv, δu ≈ δv / (1 - 3u² - Du|Λ|), so
                   dδv/dt = [ε / (1 - 3u² - Du|Λ|) - εb - Dv|Λ|] δv. Averaged over the cycle, in step breaks up when
                   max over Λ of  ε(-b - <1 / (3u² + Du|Λ| - 1)>) - Dv|Λ|  > 0.
                   For ε -> 0 the cycle runs along the outer branches of v = u - u³ (1/√3 < |u| < 2/√3) with
                   dv/dt = ε(u - bv - a), so <h> = ∫ h(u) |dv/du| / |u - bv - a| du / ∫ |dv/du| / |u - bv - a| du.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, to_rgb
from matplotlib.patches import Patch

from .bifurcation import floquet_growth, limit_cycle_jacobians, lone_node_bounded
from .config import MODELS
from .core import MOTION_CLASSES

SKETCH_CLASSES = [  # (name, colour, legend)
    ('uniform', MOTION_CLASSES['uniform']['color'], 'uniform: a stable state, no network mode grows'),
    ('still pattern', MOTION_CLASSES['still pattern']['color'], 'still pattern: Turing, det(J + Λ diag(Du, Dv)) < 0'),
    ('in step or moving', MOTION_CLASSES['in step']['color'],
     'oscillates, in step stable: in step OR waves / spirals\n(both stable - the start decides)'),
    ('moving', MOTION_CLASSES['spirals']['color'],
     'oscillates, in step unstable: a moving pattern must form\n(waves / spirals)'),
    ('divergent', MOTION_CLASSES['divergent']['color'], 'divergent: a lone node blows up'),
    ('bistable', '#c9a227', 'bistable: two stable states (domains; with Dv = 0\nthe fronts move and one state wins)'),
]
S3 = np.sqrt(3)


def cubic_roots(b, a):
    """Real roots u of b u³ + (1 - b) u - a = 0 for arrays b, a: (n, 3) with NaN for complex / missing roots."""
    b, a = np.broadcast_arrays(np.asarray(b, float), np.asarray(a, float))
    out = np.full(b.shape + (3,), np.nan)
    lin = np.abs(b) < 1e-9
    out[lin, 0] = a[lin]  # b = 0: u = a
    bb, aa = b[~lin], a[~lin]
    comp = np.zeros(bb.shape + (3, 3))  # companion matrix of u³ + p u + q, p = (1 - b)/b, q = -a/b
    comp[..., 1, 0] = comp[..., 2, 1] = 1
    comp[..., 0, 2] = aa / bb
    comp[..., 1, 2] = -(1 - bb) / bb
    roots = np.linalg.eigvals(comp)
    out[~lin] = np.where(np.abs(roots.imag) < 1e-7 * (1 + np.abs(roots.real)), roots.real, np.nan)
    return out


def relaxation_average(b, a, K, n=600):
    """<1 / (3u² + K - 1)> over the ε -> 0 cycle (outer branches of v = u - u³), weighted by the time spent there.
    b, a: arrays (points); K: array (modes). Returns (points, modes); NaN where the slow flow stalls on a branch (a
    fixed point sits on it, so there is no cycle)."""
    b, a = np.asarray(b, float)[:, None], np.asarray(a, float)[:, None]
    total, weight, stalled = 0.0, 0.0, np.zeros(len(b), bool)
    for lo, hi in ((1 / S3, 2 / S3), (-2 / S3, -1 / S3)):
        u = np.linspace(lo, hi, n + 2)[1:-1][None, :]
        speed = u - b * (u - u ** 3) - a  # dv/dt / ε on the branch
        stalled |= (np.sign(speed) != np.sign(u)).any(axis=1)
        dt = np.abs(3 * u ** 2 - 1) / np.maximum(np.abs(speed), 1e-12)  # dt = |dv/du| du / |dv/dt| (× ε)
        weight = weight + dt.sum(axis=1)
        total = total + dt @ (1 / (3 * u[0][:, None] ** 2 + np.asarray(K, float)[None, :] - 1))
    avg = total / weight[:, None]
    avg[stalled] = np.nan
    return avg


def analytic_regions(params, Du, Dv, modes, xs, ys, bounded_check=True, coarse=6):
    """Class index (into SKETCH_CLASSES) on the grid ys × xs of (b, a), plus the in-step growth and Turing grids."""
    eps = params['eps']
    B, A = np.meshgrid(xs, ys)
    b, a = B.ravel(), A.ravel()
    u = cubic_roots(b, a)
    bc = b[:, None]
    det = 1 - bc + 3 * bc * u ** 2  # det J / ε
    tr = 1 - 3 * u ** 2 - eps * bc
    stable = (det > 0) & (tr < 0)  # NaN roots compare False
    n_stable = stable.sum(axis=1)
    # Turing at the (first) stable state: det(J + Λ D) over the network's modes
    lam = -np.abs(np.asarray(modes, float))
    us = np.where(stable, u, np.nan)
    us = np.array([row[np.isfinite(row)][0] if np.isfinite(row).any() else np.nan for row in us])
    fu = (1 - 3 * us ** 2)[:, None]
    det_mode = (fu + Du * lam) * (-eps * b[:, None] + Dv * lam) + eps  # - fv gu = +ε
    turing = np.any(det_mode < 0, axis=1) & (n_stable >= 1)
    cls = np.zeros(len(b), int)
    cls[(n_stable == 1) & turing] = 1
    cls[n_stable >= 2] = 5
    no_stable = n_stable == 0
    only_saddle = no_stable & ~np.any(det > 0, axis=1)
    cls[only_saddle] = 4
    osc = no_stable & ~only_saddle
    # in step. Dv = 0: the cycle-average formula, max over the modes of ε(-b - <1/(3u² + Du|Λ| - 1)>), max at the
    # shortest wavelength. Dv > 0: the long modes decide and the "δu follows δv" step fails there (it can get the sign
    # wrong), so use the Floquet calculation instead, on every `coarse`-th grid point.
    growth = np.full(len(b), np.nan)
    idx = np.where(osc)[0]
    if Dv == 0:
        with np.errstate(all='ignore'):
            for chunk in np.array_split(idx, max(1, len(idx) // 2000)):
                if len(chunk):
                    avg = relaxation_average(b[chunk], a[chunk], [Du * np.abs(lam).max()])
                    growth[chunk] = eps * (-b[chunk] - avg[:, 0])
    elif len(idx):
        spec = MODELS['fitzhugh_nagumo']
        centre = [np.mean(r) for r in spec.phase_range]
        lam_s = np.unique(np.abs(lam))
        if len(lam_s) > 40:
            lam_s = lam_s[np.unique(np.linspace(0, len(lam_s) - 1, 40).astype(int))]
        shift = -lam_s[:, None, None] * np.diag([Du, Dv])
        ii, jj = np.unravel_index(idx, B.shape)
        pick = idx[(ii % coarse == 0) & (jj % coarse == 0)]
        Js = limit_cycle_jacobians(spec, params, 'b', 'a', [(b[k], a[k], centre[0] - 0.01, centre[1] - 0.01)
                                                            for k in pick])
        coarse_growth = {k: floquet_growth(J, shift).max() for k, J in zip(pick, Js) if J is not None}
        if coarse_growth:  # every oscillating point takes its nearest computed neighbour's value
            keys = np.array(list(coarse_growth))
            ki, kj = np.unravel_index(keys, B.shape)
            vals = np.array(list(coarse_growth.values()))
            near = np.argmin((ii[:, None] - ki[None]) ** 2 + (jj[:, None] - kj[None]) ** 2, axis=1)
            growth[idx] = vals[near]
    cls[osc] = np.where(growth[osc] > 0, 3, 2)
    if bounded_check:  # b < 0: does the oscillation fit between the saddles? (homoclinic - no formula)
        check = np.where(osc & (b < 0))[0]
        spec = MODELS['fitzhugh_nagumo']
        centre = [np.mean(r) for r in spec.phase_range]
        ok = lone_node_bounded(spec, params, 'b', 'a', [(b[k], a[k], centre[0] - 0.01, centre[1] - 0.01)
                                                        for k in check])
        cls[check[~ok]] = 4
    growth[cls == 4] = np.nan  # no oscillation to break up where a lone node diverges
    shape = B.shape
    return cls.reshape(shape), growth.reshape(shape), turing.reshape(shape)


def show_analytic_sketch(s, x_range=None, y_range=None, points=(300, 250), outcome=None):
    """FitzHugh-Nagumo only: the regions of the (b, a) map from the formulas in this module's docstring, for your ε,
    Du, Dv and network modes - a few seconds, no network simulation. x_range / y_range default to
    MODELS[...].bifurcation_plane (or outcome's range). outcome: the dict show_outcome_map returned, drawn beside it
    with the same lines. Returns dict(xs, ys, classes, in_step, turing, figure)."""
    cfg, model = s.cfg, s.model
    if cfg.model != 'fitzhugh_nagumo':
        print(f"Analytic sketch skipped: the formulas are for fitzhugh_nagumo, not {cfg.model}")
        return None
    spec = MODELS[cfg.model]
    params = model['params']
    eps, Du, Dv = params['eps'], s.diffusion['Du'], s.diffusion['Dv']
    if outcome is not None:
        half = lambda c: (c[1] - c[0]) / 2
        x_range = x_range or (outcome['xs'][0] - half(outcome['xs']), outcome['xs'][-1] + half(outcome['xs']))
        y_range = y_range or (outcome['ys'][0] - half(outcome['ys']), outcome['ys'][-1] + half(outcome['ys']))
    x_range = x_range or spec.bifurcation_plane[1]
    y_range = y_range or spec.bifurcation_plane[3]
    xs, ys = np.linspace(*x_range, points[0]), np.linspace(*y_range, points[1])
    modes = np.unique(np.round(s.net['eigvals'], 9))
    modes = modes[np.abs(modes) > 1e-9]
    lam_max = np.abs(modes).max()
    cls, growth, turing = analytic_regions(params, Du, Dv, modes, xs, ys)

    # --- the numbers worth knowing
    print(f"ε = {eps:g}, Du = {Du:g}, Dv = {Dv:g}; network |Λ|max = {lam_max:.3g}, so Du|Λ|max = {Du * lam_max:.3g}")
    print(f"Hopf crosses a = 0 at b = (√(1 + 3ε) - 1)/ε = {(np.sqrt(1 + 3 * eps) - 1) / eps:.3g}")
    if Dv == 0:
        r = np.roots([eps, Du * lam_max, -1])
        print(f"Turing (b < 0 only, since Dv = 0) meets Hopf at b = -{r[r > 0][0]:.3g} "
              f"(εb² + Du|Λ|max |b| - 1 = 0); below that every stable state between Hopf and the fold patterns")
    row = growth[np.argmin(np.abs(ys - params['a']))]
    flips = np.where((np.diff(np.sign(row)) != 0) & np.isfinite(row[1:]) & np.isfinite(row[:-1]))[0]
    if len(flips):
        print(f"In step breaks up (a = {params['a']:g}) at b ≈ "
              + ", ".join(f"{(xs[k] + xs[k + 1]) / 2:.3g}" for k in flips)
              + (" (small-ε cycle average)" if Dv == 0 else " (Floquet, numerical: the formula needs Dv = 0)"))
    elif np.isfinite(row).any():
        print(f"In step at a = {params['a']:g}: " + ("unstable" if np.nanmin(row) > 0 else "stable")
              + " across the whole oscillating range")
    present = sorted(set(cls.ravel()))
    for k in present:
        print(f"  {SKETCH_CLASSES[k][0]}: {np.mean(cls == k):.0%} of the map")

    # --- figure
    panels = 2 if outcome is not None else 1
    fig, axes = plt.subplots(1, panels, figsize=(9.5 * panels, 7.5), constrained_layout=True, sharey=True,
                             squeeze=False)
    ax = axes[0, 0]
    ax.pcolormesh(xs, ys, cls, cmap=ListedColormap([c for _, c, _ in SKETCH_CLASSES]), vmin=-0.5,
                  vmax=len(SKETCH_CLASSES) - 0.5, shading='nearest', alpha=0.85, rasterized=True)

    def lines(target, lw):
        for seg in (np.linspace(max(1, x_range[0]), x_range[1], 400), np.linspace(x_range[0], min(-1e-3, x_range[1]), 400)):
            if seg[0] < seg[-1]:
                fold = 2 / 3 * np.abs(1 - seg) ** 1.5 / np.sqrt(3 * np.abs(seg))
                for sg in (1, -1):
                    target.plot(seg, sg * fold, 'k', lw=lw)
        bh = xs[eps * xs ** 2 < 1]
        hopf = np.sqrt((1 - eps * bh) / 3) * (1 - 2 * bh / 3 - eps * bh ** 2 / 3)
        for sg in (1, -1):
            target.plot(bh, sg * hopf, color='tab:blue', lw=lw)
        if 0 < turing.mean() < 1:
            target.contour(xs, ys, turing.astype(float), levels=[0.5], colors='tab:red', linewidths=lw, zorder=3)
        if np.nanmin(growth, initial=np.inf) < 0 < np.nanmax(growth, initial=-np.inf):
            target.contour(xs, ys, np.where(np.isfinite(growth), growth, np.nan), levels=[0], colors='tab:purple',
                           linewidths=lw + 0.5, linestyles='--', zorder=4)
    lines(ax, 2)
    handles = [Patch(color=c, alpha=0.85, label=lab) for k, (_, c, lab) in enumerate(SKETCH_CLASSES) if k in present]
    handles += [plt.Line2D([], [], color='k', lw=2, label='fold: det J = 0'),
                plt.Line2D([], [], color='tab:blue', lw=2, label='Hopf: tr J = 0'),
                plt.Line2D([], [], color='tab:red', lw=2, label='Turing on this network'),
                plt.Line2D([], [], color='tab:purple', lw=2, ls='--', label='in step breaks up (' + ('cycle average' if Dv == 0 else 'Floquet, numerical') + ')')]
    ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(0, -0.08), ncol=2, fontsize=8.5, frameon=False)
    ax.set_title(f"analytic sketch: ε = {eps:g}, Du = {Du:g}, Dv = {Dv:g}, Du|Λ|max = {Du * lam_max:.3g}\n"
                 "formulas, except where a lone node's oscillation turns divergent (b < 0: run numerically)"
                 + ("" if Dv == 0 else "\nand in step breaking up (Dv > 0: Floquet, numerical)"),
                 fontsize=10)
    if outcome is not None:
        from .outcome import draw_outcomes, outcome_legend
        ax2 = axes[0, 1]
        seen = draw_outcomes(ax2, outcome['xs'], outcome['ys'], outcome['runs'])
        lines(ax2, 1.5)
        ax2.legend(handles=outcome_legend(seen), loc='upper left', bbox_to_anchor=(0, -0.08), ncol=2, fontsize=8.5,
                   frameon=False)
        ax2.set_title("simulated (show_outcome_map), same lines", fontsize=10)
    for a_ in axes[0]:
        a_.set_xlim(*x_range)
        a_.set_ylim(*y_range)
        a_.set_xlabel('b')
    ax.set_ylabel('a')
    plt.show()
    return dict(xs=xs, ys=ys, classes=cls, in_step=growth, turing=turing, figure=fig)
