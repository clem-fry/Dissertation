"""Cell 8f: what the network actually does across parameter space, with the theory drawn on top.

show_outcome_map       the bifurcation_plane (two kinetic parameters), each cell coloured by what your network did
                       (Du, Dv, start and T as in the run), with the lone-node and diffusion lines over it
show_diffusion_plane   one kinetic parameter against Dv / Du (Du fixed), so diffusion itself is on an axis

How to read them: the fill is simulation, the lines are linear theory. Where a colour edge follows a line, the
theory explains it. Where a colour edge has no line, it is something linear theory can't see: which of several
stable outcomes the start falls into (in step vs waves vs spirals), or a nonlinear border such as the edge of the
lone node's oscillating region (dotted). A cell whose random starts ended in different kinds of behaviour is
split into one strip per start (MIXED = 'split', the default), coloured by the most common one ('majority'), or
blended and hatched ('blend'). show_outcome_breakdown(o) draws one map per kind of behaviour: the fraction of starts
that ended in it.
"""
import time

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch, Rectangle

from .bifurcation import (PLANE_CURVES, border_kind, bifurcation_plane, floquet_growth, in_step_plane,
                          limit_cycle_jacobians, lone_node_bounded, motion_plane, plane_fixed_points)
from .config import MODELS
from .core import classify, mode_eigenvalues, motion_grid, MOTION_CLASSES, numerical_jacobian

NO_START = '#ffffff'  # cells with no fixed point to start the network from
MIXED = 'split'       # how a cell shows its random starts: 'split' -> one vertical strip per start, in that start's
                      # colour (a solid cell = all agree); 'majority' -> the most common outcome's colour;
                      # 'blend' -> colours mixed in proportion, hatched


def blend(runs, mixed=None):
    """RGB of one cell from the classes its random starts ended in: (rgb, did they differ?). mixed: 'majority' -> the
    most common class (ties: the first in MOTION_CLASSES), 'blend' -> the colours averaged; None -> MIXED."""
    runs = [r for r in runs if r is not None]
    if not runs:
        return to_rgb(NO_START), False
    if (mixed or MIXED) == 'majority':
        top = max(MOTION_CLASSES, key=lambda k: runs.count(k))
        return to_rgb(MOTION_CLASSES[top]['color']), len(set(runs)) > 1
    rgb = np.mean([to_rgb(MOTION_CLASSES[r]['color']) for r in runs], axis=0)
    return tuple(rgb), len(set(runs)) > 1


def draw_outcomes(ax, xs, ys, runs, log_y=False, mixed=None):
    """Fill cell (i, j) centred on (xs[j], ys[i]) with blend(runs[i][j], mixed); with mixed = 'blend' also hatch the
    cells whose starts differ. Returns the classes seen ('mixed' included if any cell differs). log_y: ys are spaced
    evenly in log."""
    mixed = mixed or MIXED
    edges = lambda c, log: (np.exp(edges(np.log(c), False)) if log else
                            np.concatenate([[c[0] - (c[1] - c[0]) / 2], (c[1:] + c[:-1]) / 2,
                                            [c[-1] + (c[-1] - c[-2]) / 2]]))
    xe, ye = edges(np.asarray(xs, float), False), edges(np.asarray(ys, float), log_y)
    if mixed == 'split':  # each cell -> k strips, strip m = start m's outcome
        k = max(len(cell) for row in runs for cell in row)
        xs_split = np.concatenate([np.linspace(xe[j], xe[j + 1], k + 1)[:-1] for j in range(len(xs))] + [xe[-1:]])
        rgb = np.ones((len(ys), len(xs) * k, 3))
        seen = set()
        for i in range(len(ys)):
            for j in range(len(xs)):
                cell = list(runs[i][j])
                seen |= {r for r in cell if r is not None}
                if len({r for r in cell if r is not None}) > 1:
                    seen.add('mixed')
                for m in range(k):
                    r = cell[m] if m < len(cell) else None
                    rgb[i, j * k + m] = to_rgb(MOTION_CLASSES[r]['color']) if r else to_rgb(NO_START)
        ax.pcolormesh(xs_split, ye, rgb, shading='flat', zorder=1, rasterized=True)
        return seen
    rgb = np.zeros((len(ys), len(xs), 3))
    seen = set()
    for i in range(len(ys)):
        for j in range(len(xs)):
            rgb[i, j], differ = blend(runs[i][j], mixed)
            seen |= {r for r in runs[i][j] if r is not None}
            if differ:
                seen.add('mixed')
                if mixed == 'blend':
                    ax.add_patch(Rectangle((xe[j], ye[i]), xe[j + 1] - xe[j], ye[i + 1] - ye[i], fill=False,
                                           hatch='///', edgecolor=(1, 1, 1, 0.7), linewidth=0, zorder=2))
    ax.pcolormesh(xe, ye, rgb, shading='flat', zorder=1, rasterized=True)
    return seen


def outcome_legend(seen, mixed=None):
    order = [k for k in MOTION_CLASSES if k in seen and k != 'mixed']
    handles = [Patch(color=MOTION_CLASSES[k]['color'], label=MOTION_CLASSES[k]['label']) for k in order]
    if 'mixed' in seen:
        if (mixed or MIXED) == 'split':
            handles.append(Patch(color='none', label='each cell: one vertical strip per random start\n'
                                                     '(solid = every start did the same)'))
        elif (mixed or MIXED) == 'blend':
            handles.append(Patch(facecolor='0.6', hatch='///', edgecolor='w',
                                 label='hatched: random starts ended differently\n(colour blended in proportion)'))
        else:
            handles.append(Patch(color='none', label='where random starts ended differently,\nthe most common outcome is shown'))
    return handles


def print_tally(runs):
    flat = [r for row in runs for cell in row for r in cell if r is not None]
    cells = [cell for row in runs for cell in row]
    mixed = sum(len({r for r in c if r is not None}) > 1 for c in cells)
    print("  " + ", ".join(f"{k}: {flat.count(k) / max(len(flat), 1):.0%}" for k in MOTION_CLASSES if k in flat)
          + f" of runs; {mixed} of {len(cells)} cells depend on the start")


def real_fold(spec, params, x_name, at, width):
    """Is the change in fixed points near x = at a real fold (two fixed points meet), not a pair running out of the
    searched range together (FitzHugh-Nagumo b -> 0 from below)? Bisects to the border, then checks the two closest
    fixed points on the side that has more of them are next to each other (same test as the bifurcation map)."""
    def found(x):
        f, g = spec.factory(**{**params, x_name: x})
        return np.array(plane_fixed_points(spec, f, g)).reshape(-1, 2)
    lo, hi = at - width / 2, at + width / 2
    n_lo = len(found(lo))
    for _ in range(14):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if len(found(mid)) == n_lo else (lo, mid)
    more = max(found(lo), found(hi), key=len)
    if len(more) < 2:
        return False
    (u_lo, u_hi), (v_lo, v_hi) = spec.plane_range or spec.phase_range
    scaled = more / [u_hi - u_lo, v_hi - v_lo]
    gaps = np.linalg.norm(scaled[:, None] - scaled[None], axis=-1)[np.triu_indices(len(more), 1)]
    return gaps.min() < 0.02


def show_outcome_breakdown(outcome, lines=None):
    """One small map per kind of behaviour in `outcome` (the dict show_outcome_map returned): the fraction of random
    starts at each parameter point that ended in it, white = never, full colour = every start. lines: a function
    lines(ax) drawing theory lines on each panel; default: the outcome's bifurcation-map curves (fold, Hopf,
    Turing). Returns the figure."""
    from matplotlib.colors import LinearSegmentedColormap
    xs, ys, runs = outcome['xs'], outcome['ys'], outcome['runs']
    kinds = [k for k in MOTION_CLASSES if k != 'mixed' and any(k in cell for row in runs for cell in row)]
    if lines is None and outcome.get('plane') is not None:
        curves = outcome['plane'][4]

        def lines(ax):
            for kind, segments in curves.items():
                if segments:
                    ax.add_collection(LineCollection(segments, colors=PLANE_CURVES[kind]['color'], linewidths=1.2,
                                                     zorder=3))
    cols = min(3, len(kinds))
    rows = int(np.ceil(len(kinds) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.2 * rows), squeeze=False, sharex=True, sharey=True,
                             constrained_layout=True)
    half = lambda c: (c[1] - c[0]) / 2
    for ax, kind in zip(axes.ravel(), kinds):
        frac = np.array([[np.mean([r == kind for r in cell]) if len(cell) else np.nan for cell in row]
                         for row in runs])
        cmap = LinearSegmentedColormap.from_list(kind, ['#ffffff', MOTION_CLASSES[kind]['color']])
        mesh = ax.pcolormesh(xs, ys, frac, cmap=cmap, vmin=0, vmax=1, shading='nearest', rasterized=True)
        if lines is not None:
            lines(ax)
        ax.set_xlim(xs[0] - half(xs), xs[-1] + half(xs))
        ax.set_ylim(ys[0] - half(ys), ys[-1] + half(ys))
        everywhere = np.nanmean(frac == 1) * 100
        sometimes = np.nanmean((frac > 0) & (frac < 1)) * 100
        ax.set_title(f"{kind}: every start in {everywhere:.0f}% of cells,\nsome starts in {sometimes:.0f}%",
                     fontsize=10)
        fig.colorbar(mesh, ax=ax, shrink=0.8, label='fraction of starts')
    for ax in axes.ravel()[len(kinds):]:
        ax.set_visible(False)
    names = outcome['plane'][5] if outcome.get('plane') is not None else ('x', 'y')
    for ax in axes[-1]:
        ax.set_xlabel(names[0])
    for ax in axes[:, 0]:
        ax.set_ylabel(names[1])
    fig.suptitle(f"How often each behaviour happens: {len(runs[0][0])} random starts per cell", fontsize=11)
    plt.show()
    return fig


# === 8f. OUTCOME MAP: the network's behaviour over the bifurcation_plane

def show_outcome_map(s, points=20, seeds=3, motion_range=None, in_step=True, show_current=True, plane=None):
    """Runs your network (Du, Dv, start, T) on a points × points grid over MODELS[...].bifurcation_plane (or
    motion_range = ((x_lo, x_hi), (y_lo, y_hi))), `seeds` random starts per cell, and colours each cell by what it
    did. Lines: saddle-node (black) and Hopf (blue) of a lone node, the dotted edge of where a lone node oscillates,
    Turing (red) and in step breaking up (purple dashed) on your network. All runs go in one batch: time grows with
    points² × seeds × T (14 × 14 × 2 on a 20 × 20 grid with T = 200: ~30 s; 20 × 20 × 3 with T = 500: ~4 min).
    plane: the first value show_bifurcation_plane returned, to skip recomputing the lines.
    Returns dict(xs, ys, runs, plane, in_step, figure)."""
    cfg, model = s.cfg, s.model
    if MODELS[cfg.model].bifurcation_plane is None:
        print(f"Outcome map skipped: no bifurcation_plane set for {cfg.model} in MODELS")
        return None
    if plane is None:
        plane = bifurcation_plane(cfg, model, s.diffusion, s.net)
    xs_p, ys_p, regions, turing, curves, names = plane
    growth = in_step_plane(cfg, model, s.diffusion, s.net, xs_p, ys_p, regions, names) if in_step else None
    T = s.n_steps * cfg.dt
    seed_list = tuple(cfg.seed + k for k in range(seeds))
    print(f"Running the network at {points}×{points} parameter points × {seeds} starts (T = {T:.4g})...")
    t0 = time.time()
    X, Y, _, _, _, flat = motion_plane(cfg, model, s.diffusion, s.net, T, points, motion_range, seed_list)
    print(f"  done in {time.time() - t0:.0f} s")
    xs, ys = X[:points], Y[::points]
    runs = [flat[i * points:(i + 1) * points] for i in range(points)]
    print_tally(runs)

    fig, ax = plt.subplots(figsize=(12, 8.5), constrained_layout=True)
    seen = draw_outcomes(ax, xs, ys, runs)
    for kind, segments in curves.items():
        if segments:
            ax.add_collection(LineCollection(segments, colors=PLANE_CURVES[kind]['color'], linewidths=2.2,
                                             capstyle='round', zorder=3))
    oscillating = np.array([[r[1] == 'oscillatory' for r in row] for row in regions], float)
    lines = []
    if 0 < oscillating.mean() < 1:
        ax.contour(xs_p, ys_p, oscillating, levels=[0.5], colors='k', linewidths=1.2, linestyles=':', zorder=3)
        lines.append(plt.Line2D([], [], color='k', ls=':', lw=1.2,
                                label='edge of where a lone node oscillates\n(Hopf, or a nonlinear border)'))
    if growth is not None and np.nanmin(growth, initial=np.inf) < 0 < np.nanmax(growth, initial=-np.inf):
        ax.contour(xs_p, ys_p, growth, levels=[0], colors='tab:purple', linewidths=2.2, linestyles='--', zorder=3)
        lines.append(plt.Line2D([], [], color='tab:purple', ls='--', lw=2.2,
                                label='in step breaks up on this network\n(Floquet: a non-uniform mode grows on the '
                                      'cycle)'))
    lines = [plt.Line2D([], [], color=PLANE_CURVES[k]['color'], lw=2.2,
                        label={'saddle-node': 'saddle-node: lone node gains / loses\na pair of fixed points',
                               'Hopf': 'Hopf: lone node starts oscillating',
                               'Turing': 'Turing: a still pattern grows from the\nstable state on this network'}[k])
             for k in PLANE_CURVES if curves.get(k)] + lines
    x_name, y_name = names
    current = model['params']
    if show_current:
        ax.plot(current[x_name], current[y_name], marker='*', ms=16, color='k', mec='w', mew=1.5, zorder=5)
        lines.append(plt.Line2D([], [], ls='', marker='*', ms=12, color='k', mec='w', label='current run'))
    ax.legend(handles=outcome_legend(seen) + lines, loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=9,
              frameon=False, labelspacing=0.7, title='fill: what the network did\nlines: linear theory')
    lo = lambda c: c[0] - (c[1] - c[0]) / 2
    hi = lambda c: c[-1] + (c[-1] - c[-2]) / 2
    ax.set_xlim(lo(xs), hi(xs))
    ax.set_ylim(lo(ys), hi(ys))
    ax.set_xlabel(x_name)
    ax.set_ylabel(y_name)
    others = ", ".join(f"{k} = {v:g}" for k, v in current.items() if k not in names)
    ax.set_title(f"{model['name']}: what the network does ({others})\n"
                 f"Du = {s.diffusion['Du']:g}, Dv = {s.diffusion['Dv']:g}, {cfg.grid_size}×{cfg.grid_size} network, "
                 f"runs to T = {T:.4g}, {seeds} random start{'s' if seeds > 1 else ''} per cell", fontsize=10)
    plt.show()
    return dict(xs=xs, ys=ys, runs=runs, plane=plane, in_step=growth, figure=fig)


# === 8g. DIFFUSION PLANE: one kinetic parameter against Dv / Du
# Du stays at your value and Dv = ratio × Du, so moving up the map only changes how fast v spreads relative to u.
# Turing is a threshold in this ratio; waves and spirals need v to spread little (bottom). The strip on top is a lone
# node with no diffusion, which doesn't depend on the ratio.

LONE_NODE_COLOURS = {'stable': '#d9d9d6', 'bistable': '#c9a227', 'oscillatory': '#2a78d6', 'divergent': '#555555'}


def show_diffusion_plane(s, x=None, ratios=(0.01, 100), points=(20, 13), seeds=3, Du=None, in_step=True,
                         show_current=True):
    """x = (param, (lo, hi)): the kinetic parameter on the x axis (default: the first of MODELS[...].
    bifurcation_plane), the others kept at the run's values. ratios: Dv / Du range (log axis). points = (n_x, n_ratio)
    cells simulated, each with `seeds` random starts; Du: fixed Du (default yours). One batch per ratio row, each with
    its own time step, so the high-Dv rows are the slow ones (12 × 9 × 2 on a 20 × 20 grid with T = 200: ~25 s;
    the default 20 × 13 × 3 with T = 500: ~4 min). Returns dict(xs, ratios, runs, figure)."""
    cfg, model, net = s.cfg, s.model, s.net
    spec = MODELS[cfg.model]
    if x is None:
        if spec.bifurcation_plane is None:
            print(f"Diffusion plane skipped: pass x=('param', (lo, hi)) - {cfg.model} has no bifurcation_plane")
            return None
        x = spec.bifurcation_plane[:2]
    x_name, (x_lo, x_hi) = x
    Du = s.diffusion['Du'] if Du is None else Du
    params = model['params']
    n_x, n_r = points
    pad = 0.5 * (x_hi - x_lo) / n_x
    xs = np.linspace(x_lo + pad, x_hi - pad, n_x)
    rs = np.geomspace(*ratios, n_r)
    T = s.n_steps * cfg.dt
    seed_list = list(range(cfg.seed, cfg.seed + seeds))

    # --- simulation, one ratio row at a time
    print(f"Running the network at {n_x} {x_name} values × {n_r} ratios Dv/Du × {seeds} starts "
          f"(Du = {Du:g}, T = {T:.4g})...")
    t0, runs = time.time(), []
    for k, r in enumerate(rs):
        row = motion_grid(cfg, net, dict(Du=Du, Dv=Du * r), [{**params, x_name: v} for v in xs], T,
                          seeds=seed_list)[0]
        runs.append(row)
        if k == 0 or (k + 1) % 4 == 0 or k == n_r - 1:
            print(f"  row {k + 1}/{n_r} (Dv/Du = {r:.3g}) after {time.time() - t0:.0f} s")
    print_tally(runs)

    # --- theory on a finer grid
    xf = np.linspace(x_lo, x_hi, 240)
    rf = np.geomspace(*ratios, 160)
    modes = np.unique(np.round(net['eigvals'], 9))
    modes = modes[np.abs(modes) > 1e-9]
    lone, turing_grid, centre = [], np.zeros((len(rf), len(xf))), [np.mean(r) for r in spec.phase_range]
    signatures = []
    for j, v in enumerate(xf):
        f, g = spec.factory(**{**params, x_name: v})
        kinds = []
        for u0, v0 in plane_fixed_points(spec, f, g):
            J = numerical_jacobian(f, g, u0, v0)
            kind = classify(J).split(' ')[0]
            kinds.append(kind)
            if kind == 'stable' and np.isfinite(J).all() and len(modes):
                lead = mode_eigenvalues(J, Du, Du * rf[:, None], modes[None, :])[0]
                turing_grid[:, j] = np.maximum(turing_grid[:, j],
                                               np.any((lead.real > 1e-9) & (np.abs(lead.imag) < 1e-9), axis=1))
        signatures.append(tuple((k, kinds.count(k)) for k in ('stable', 'saddle', 'unstable') if k in kinds))
        lone.append('bistable' if kinds.count('stable') > 1 else 'stable' if 'stable' in kinds else None)
    check = [j for j, kind in enumerate(lone) if kind is None]
    other = [n for n in params if n != x_name][:1]  # lone_node_bounded wants a y parameter; use one at its value
    y_name = other[0] if other else x_name
    bounded = lone_node_bounded(spec, params, x_name, y_name,
                                [(xf[j], params[y_name], centre[0] - 0.01, centre[1] - 0.01) for j in check])
    for j, ok in zip(check, bounded):
        lone[j] = 'oscillatory' if ok else 'divergent'
    borders = [(0.5 * (xf[j] + xf[j + 1]), border_kind(signatures[j], signatures[j + 1]))
               for j in range(len(xf) - 1) if signatures[j] != signatures[j + 1]]
    borders = [(at, kind) for at, kind in borders
               if kind is not None and (kind != 'saddle-node' or real_fold(spec, params, x_name, at, xf[1] - xf[0]))]
    growth = None
    osc = [j for j, kind in enumerate(lone) if kind == 'oscillatory'][::4]  # every 4th: Floquet is the slow part
    if in_step and osc:
        print(f"In-step stability at {len(osc)} oscillating {x_name} values...")
        lam = modes[np.unique(np.linspace(0, len(modes) - 1, 40).astype(int))] if len(modes) > 40 else modes
        r_in = np.geomspace(*ratios, 60)
        shift = lam[None, :, None, None] * np.stack([np.diag([Du, Du * r]) for r in r_in])[:, None]  # (r, Λ, 2, 2)
        Js = limit_cycle_jacobians(spec, params, x_name, y_name,
                                   [(xf[j], params[y_name], centre[0] - 0.01, centre[1] - 0.01) for j in osc])
        growth = np.full((len(r_in), len(osc)), np.nan)
        for c, J in enumerate(Js):
            if J is not None:
                growth[:, c] = floquet_growth(J, shift).max(axis=1)

    # --- figure: lone-node strip on top, outcome map below
    fig, (top, ax) = plt.subplots(2, 1, figsize=(12, 9), sharex=True, constrained_layout=True,
                                  gridspec_kw=dict(height_ratios=(1, 14)))
    strip = np.array([[to_rgb(LONE_NODE_COLOURS[k]) for k in lone]])
    top.pcolormesh(np.r_[xf - (xf[1] - xf[0]) / 2, xf[-1] + (xf[1] - xf[0]) / 2], [0, 1], strip, shading='flat')
    top.set_yticks([])
    top.set_title(f"{model['name']}: what the network does as v's spreading rate changes "
                  f"({', '.join(f'{k} = {v:g}' for k, v in params.items() if k != x_name)})\n"
                  f"strip: one node, no diffusion.   map: Du = {Du:g}, Dv = ratio × Du, {cfg.grid_size}×"
                  f"{cfg.grid_size} network, runs to T = {T:.4g}, {seeds} random start{'s' if seeds > 1 else ''} "
                  "per cell", fontsize=10)
    seen = draw_outcomes(ax, xs, rs, runs, log_y=True)
    ax.set_yscale('log')
    lines = []
    for at, kind in borders:
        for a in (top, ax):
            a.axvline(at, color=PLANE_CURVES[kind]['color'], lw=2.2, zorder=3)
    for kind in dict.fromkeys(k for _, k in borders):
        lines.append(plt.Line2D([], [], color=PLANE_CURVES[kind]['color'], lw=2.2,
                                label={'saddle-node': 'saddle-node (lone node)',
                                       'Hopf': 'Hopf: lone node starts oscillating'}[kind]))
    if 0 < turing_grid.mean() < 1:
        ax.contour(xf, rf, turing_grid, levels=[0.5], colors='tab:red', linewidths=2.2, zorder=3)
        lines.append(plt.Line2D([], [], color='tab:red', lw=2.2,
                                label='Turing: a still pattern grows from the\nstable state on this network'))
    if growth is not None and np.nanmin(growth, initial=np.inf) < 0 < np.nanmax(growth, initial=-np.inf):
        ax.contour(xf[osc], np.geomspace(*ratios, 60), growth, levels=[0], colors='tab:purple', linewidths=2.2,
                   linestyles='--', zorder=3)
        lines.append(plt.Line2D([], [], color='tab:purple', ls='--', lw=2.2,
                                label='in step breaks up on this network'))
    ax.axhline(1, color='0.25', lw=0.8, ls=(0, (2, 3)), zorder=3)
    if show_current:
        r_now = s.diffusion['Dv'] / s.diffusion['Du'] if s.diffusion['Du'] else np.inf
        y_now = np.clip(r_now, *ratios)
        ax.plot(params[x_name], y_now, marker='*' if r_now == y_now else 'v', ms=16, color='k', mec='w', mew=1.5,
                zorder=5, clip_on=False)
        lines.append(plt.Line2D([], [], ls='', marker='*', ms=12, color='k', mec='w',
                                label=f'current run (Dv/Du = {r_now:.3g}' + (', off the axis)' if r_now != y_now
                                                                            else ')')))
    lone_handles = [Patch(color=LONE_NODE_COLOURS[k], label=f'strip: lone node {k}')
                    for k in LONE_NODE_COLOURS if k in lone]
    ax.legend(handles=outcome_legend(seen) + lines + lone_handles, loc='upper left', bbox_to_anchor=(1.02, 1),
              fontsize=9, frameon=False, labelspacing=0.7, title='fill: what the network did\nlines: linear theory')
    edge = lambda c: (c[0] - (c[1] - c[0]) / 2, c[-1] + (c[-1] - c[-2]) / 2)
    ax.set_xlim(*edge(xs))
    ax.set_ylim(*np.exp(edge(np.log(rs))))
    ax.set_xlabel(x_name)
    ax.set_ylabel('Dv / Du  (how fast v spreads relative to u)')
    plt.show()
    return dict(xs=xs, ratios=rs, runs=runs, figure=fig)
