"""Old cells 8-8d: phase plane, bifurcation diagram, two-parameter bifurcation map, Turing bifurcation."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

import parameters
import simulation
from .config import MODELS
from .core import classify, find_fixed_points, mode_eigenvalues, motion_grid, MOTION_CLASSES, numerical_jacobian


# === 8. NO DIFFUSION: fixed points & stability
# With Du = Dv = 0 the Laplacian term vanishes and every node is an independent copy of
# du/dt = f(u, v), dv/dt = g(u, v), so one vectorised run traces a whole grid of trajectories.
# A Turing pattern needs the fixed point to be stable here (and unstable once diffusion is on).
# Bistable models have a saddle between two stable states; its stable manifold (dashed, the
# separatrix) splits the plane into the two basins, and each node falls into one of them.
# (classify and find_fixed_points are defined in cell 1.)

def separatrix(f, g, saddle, J, u_range, v_range, dt=0.01, n=5000):
    """Stable manifold of a saddle: integrate backwards in time from just either side of it."""
    w, V = np.linalg.eig(J)
    direction = V[:, np.argmin(w.real)].real
    (u_lo, u_hi), (v_lo, v_hi) = u_range, v_range
    curves = []
    for sign in (1, -1):
        x = saddle + 1e-4 * sign * direction
        path = [x]
        for _ in range(n):
            x = x - dt * np.array([f(*x), g(*x)])
            if not (u_lo <= x[0] <= u_hi and v_lo <= x[1] <= v_hi):
                break
            path.append(x)
        curves.append(np.array(path))
    return curves


def phase_plane(model, u_range, v_range, side=6, dt=0.001):
    f, g = model['f'], model['g']

    fixed_points = find_fixed_points(f, g, u_range, v_range)
    print('\nFixed points without diffusion:')
    for u0, v0 in fixed_points:
        J = numerical_jacobian(f, g, u0, v0)
        print(f"  ({u0:.4g}, {v0:.4g}):  {classify(J):<18} eigenvalues {np.round(np.linalg.eigvals(J), 3)}")

    # run long enough for the slowest decay at the main steady state to settle (~5 e-folds)
    slowest = np.abs(np.linalg.eigvals(model['J']).real).min()
    n = int(min(5 / max(slowest, 1e-3), 200) / dt)

    U0, V0 = np.meshgrid(np.linspace(*u_range, side), np.linspace(*v_range, side))
    starts = np.column_stack([U0.ravel(), V0.ravel()])
    _, _, (u_traj, v_traj) = simulation.simulation_vectorised(
        f, g, 0, 0, grid_size=side, n=n, dt=dt, initial_conditions=starts.copy(), show=False)

    uu, vv = np.meshgrid(np.linspace(*u_range, 200), np.linspace(*v_range, 200))
    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    ax.streamplot(uu, vv, f(uu, vv), g(uu, vv), color='0.8', density=1.2)
    ax.contour(uu, vv, f(uu, vv), levels=[0], colors='tab:red')     # u-nullcline: du/dt = 0
    ax.contour(uu, vv, g(uu, vv), levels=[0], colors='tab:blue')    # v-nullcline: dv/dt = 0
    ax.plot(u_traj.T, v_traj.T, color='k', lw=0.8, alpha=0.6)
    for u0, v0 in fixed_points:
        J = numerical_jacobian(f, g, u0, v0)
        stable = classify(J).startswith('stable')
        ax.plot(u0, v0, 'o', ms=10, mfc='k' if stable else 'w', mec='k', zorder=5)
        if classify(J).startswith('saddle'):
            for k, curve in enumerate(separatrix(f, g, np.array([u0, v0]), J, u_range, v_range)):
                ax.plot(curve[:, 0], curve[:, 1], color='k', ls='--', lw=1.5, zorder=4,
                        label='separatrix (basin boundary)' if k == 0 else None)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=9, loc='upper left', bbox_to_anchor=(1.02, 1), frameon=False)
    ax.set_xlim(u_range)
    ax.set_ylim(v_range)
    ax.set_xlabel('u')
    ax.set_ylabel('v')
    ax.set_title(f"{model['name']} phase plane (no diffusion)\nred = u-nullcline, blue = v-nullcline, "
                 "● stable / ○ unstable", fontsize=10)
    plt.show()
    return fixed_points, fig


# === 8b. BIFURCATION DIAGRAM: how the fixed points change as one kinetic parameter is varied
# Sweeps MODELS[cfg.model].bifurcation = (param, (lo, hi)) - or param_plane's first parameter - and finds every
# fixed point (no diffusion) at each value. A bifurcation is a parameter value where the phase plane changes:
#   fold (saddle-node)  a saddle and a stable state collide and both vanish -> the number of fixed points drops by 2
#   Hopf                a stable spiral turns unstable (no fixed point appears or vanishes) -> oscillations start
# Bottom row: the nullclines either side of and at each bifurcation, so you can watch the crossings change.
# Limit cycles (triangles): past a Hopf the node settles onto an oscillation instead of a fixed point, so one node is
# simulated at each value and the max/min of u, v on the oscillation plotted. The sweep goes up (▲) and then down (▼),
# each run starting where the last ended. Both agree and the amplitude grows from 0 at the Hopf -> supercritical
# (oscillations switch on gently). They disagree -> subcritical: a big oscillation appears suddenly, with hysteresis.

BIFURCATION_POINTS = 161  # parameter values in the sweep


LIMIT_CYCLE_POINTS = 41   # parameter values simulated for the limit-cycle branch (in each direction)


LIMIT_CYCLE_PERIODS = 60  # time simulated at each, in periods 2π/ω of the fixed point; the last third is measured


def bifurcation_parameter(spec, model_name):
    if spec.bifurcation is not None:
        return spec.bifurcation
    if spec.param_plane is not None:
        return spec.param_plane[0], spec.param_plane[1]
    raise ValueError(f"no bifurcation parameter set for {model_name} (MODELS[...].bifurcation)")


def fixed_point_signature(spec, params, name, value):
    """Fixed points (u, v, kind) at name = value, inside spec.phase_range."""
    f, g = spec.factory(**{**params, name: value})
    (u_lo, u_hi), (v_lo, v_hi) = spec.phase_range
    points = [(u, v, classify(numerical_jacobian(f, g, u, v))) for u, v in find_fixed_points(f, g, *spec.phase_range)
              if u_lo <= u <= u_hi and v_lo <= v <= v_hi]
    return sorted(points)


def bifurcation_diagram(cfg, model):
    spec = MODELS[cfg.model]
    name, (lo, hi) = bifurcation_parameter(spec, cfg.model)
    values = np.linspace(lo, hi, BIFURCATION_POINTS)
    sweep = [fixed_point_signature(spec, model['params'], name, x) for x in values]
    # stability only: a stable spiral turning into a stable node is not a bifurcation
    signature = lambda points: (len(points), tuple(sorted(kind.split(' ')[0] for _, _, kind in points)))

    bifurcations = []  # (value, label): refined by bisection between neighbours whose signatures differ
    for k in range(len(values) - 1):
        left = signature(sweep[k])
        if left == signature(sweep[k + 1]):
            continue
        a, b = values[k], values[k + 1]
        for _ in range(25):
            middle = (a + b) / 2
            a, b = (middle, b) if signature(fixed_point_signature(spec, model['params'], name, middle)) == left \
                else (a, middle)
        right = signature(sweep[k + 1])
        if abs(left[0] - right[0]) % 2:  # folds remove fixed points in pairs: a single one just crossed the edge
            print(f"Note: at {name} ≈ {(a + b) / 2:.3g} a fixed point moves {'out of' if right[0] < left[0] else 'into'}"
                  f" the plotted range {spec.phase_range} - not a bifurcation")
            continue
        if left[0] != right[0]:
            label = f"fold: {abs(left[0] - right[0])} fixed points {'vanish' if right[0] < left[0] else 'appear'}"
        elif any('spiral' in kind for _, _, kind in sweep[k] + sweep[k + 1]):
            label = 'Hopf: spiral changes stability'
        else:
            label = 'stability change'
        bifurcations.append(((a + b) / 2, label))
    return name, values, sweep, bifurcations


def limit_cycles(spec, params, name, values):
    """One node, no diffusion, at each value: sweep up then down. Returns {'up': rows, 'down': rows}, each row
    (value, u_min, u_max, v_min, v_max, period) for the values where the node is still oscillating at the end."""
    from scipy.integrate import solve_ivp
    (u_lo, u_hi), (v_lo, v_hi) = spec.phase_range
    size = max(u_hi - u_lo, v_hi - v_lo)
    branches = {}
    for direction, sweep_values in (('up', values), ('down', values[::-1])):
        state, rows = None, []
        for x in sweep_values:
            f, g = spec.factory(**{**params, name: x})
            points = fixed_point_signature(spec, params, name, x)
            mu = np.concatenate([np.linalg.eigvals(numerical_jacobian(f, g, u, v)) for u, v, _ in points]) \
                if points else np.array([1.0])
            omega = np.abs(mu.imag).max() if np.abs(mu.imag).max() > 1e-6 else np.abs(mu).min()
            T = min(LIMIT_CYCLE_PERIODS * 2 * np.pi / max(omega, 1e-3), 1e4)
            if state is None:  # first value: start next to a fixed point
                state = np.array(points[0][:2]) if points else np.array([np.mean(spec.phase_range[0]),
                                                                          np.mean(spec.phase_range[1])])
            # continue from the last run; if that settles, also try next to each unstable spiral, whose cycle may
            # sit in a different basin (e.g. Gray-Scott's red state while the last run sat at the blue one)
            starts = [state] + [np.array(p[:2]) for p in points if p[2] == 'unstable spiral']
            for k, start in enumerate(starts):
                try:  # the kick pushes the node off an unstable fixed point
                    sol = solve_ivp(lambda t, x: [f(*x), g(*x)], (0, T), start + 1e-3 * size, method='LSODA',
                                    rtol=1e-6, atol=1e-9, t_eval=np.linspace(2 * T / 3, T, 3000))
                except (ValueError, FloatingPointError, OverflowError):
                    continue
                u, v = sol.y
                if not sol.success or not np.isfinite(sol.y).all() or np.abs(sol.y).max() > 10 * size:
                    continue  # ran away
                if k == 0:
                    state = sol.y[:, -1]
                half = len(u) // 2
                amplitude = np.ptp(u[half:])
                if amplitude < 1e-3 * size or amplitude < 0.95 * np.ptp(u[:half]):  # settled, or still decaying
                    continue
                state = sol.y[:, -1]
                rises = np.flatnonzero((u[:-1] < u.mean()) & (u[1:] >= u.mean()))
                period = np.diff(sol.t[rises]).mean() if len(rises) > 1 else np.nan
                rows.append((x, u.min(), u.max(), v.min(), v.max(), period))
                break
            else:
                if not np.isfinite(state).all() or np.abs(state).max() > 10 * size:
                    state = None  # restart from a fixed point at the next value
        branches[direction] = sorted(rows)
    return branches


def describe_limit_cycles(spec, params, name, cycles, bifurcations):
    up = {round(r[0], 9) for r in cycles['up']}
    down = {round(r[0], 9) for r in cycles['down']}
    if not up and not down:
        print(f"Limit cycles: none for {name} in this range - every run settles on a fixed point."
              + (" There is a Hopf, so past it the oscillation grows until the node falls to another fixed point: "
                 "no stable cycle (subcritical Hopf)." if any(l.startswith('Hopf') for _, l in bifurcations) else ""))
        return
    only = sorted(up ^ down)
    if only:
        print(f"Limit cycles: HYSTERESIS - for {name} in [{only[0]:.3g}, {only[-1]:.3g}] the node oscillates only "
              "when coming from the oscillating side -> subcritical Hopf (oscillations switch on suddenly).")
    else:
        print("Limit cycles: the same sweeping up and down (no hysteresis) -> supercritical Hopf: "
              "the amplitude grows smoothly from 0 at the Hopf point.")
    rows = cycles['up'] + cycles['down']
    for b, label in bifurcations:
        if not label.startswith('Hopf'):
            continue
        f, g = spec.factory(**{**params, name: b})
        points = fixed_point_signature(spec, params, name, b)
        dets = [np.linalg.det(numerical_jacobian(f, g, u, v)) for u, v, kind in points if 'spiral' in kind]
        if dets:
            omega = np.sqrt(max(dets))
            near = min(rows, key=lambda r: abs(r[0] - b))
            print(f"  at the Hopf {name} = {b:.4g}: onset frequency ω = √det J = {omega:.3g} -> period "
                  f"2π/ω = {2 * np.pi / omega:.3g};  simulated cycle at {name} = {near[0]:.3g}: period "
                  f"{near[5]:.3g}, u from {near[1]:.3g} to {near[2]:.3g}")


def analytic_hopf(spec, params, name, values):
    """Roots of spec.hopf's residual along the sweep (sign changes, refined with brentq)."""
    from scipy.optimize import brentq
    residual = lambda x: spec.hopf[0](**{**params, name: x})
    r = np.array([residual(x) for x in values])
    return [brentq(residual, values[k], values[k + 1]) for k in np.flatnonzero(np.sign(r[:-1]) != np.sign(r[1:]))]


def plot_bifurcation(cfg, model, name, values, sweep, bifurcations, cycles=None):
    spec = MODELS[cfg.model]
    current = model['params'][name]
    edges = [values[0], *[b for b, _ in bifurcations], values[-1]]
    snapshots = []  # inside each region, then at each bifurcation
    for k in range(len(edges) - 1):
        snapshots.append((edges[k] + edges[k + 1]) / 2)
        if k < len(bifurcations):
            snapshots.append(bifurcations[k][0])
    snapshots = [float(np.round(x, 6)) + 0.0 for x in snapshots[:7]]  # + 0.0: no '-0'
    bifurcations = [(float(np.round(b, 6)) + 0.0, label) for b, label in bifurcations]

    fig = plt.figure(figsize=(max(9, 2.6 * len(snapshots)), 11), constrained_layout=True)
    gs = GridSpec(3, len(snapshots), figure=fig, height_ratios=[1.1, 1.1, 1])
    styles = {'stable': dict(color='k', s=8), 'saddle': dict(color='tab:red', s=8),
              'unstable': dict(color='tab:orange', s=8)}
    top = fig.add_subplot(gs[0, :])
    for row, (ax, which) in enumerate([(top, 'u'), (fig.add_subplot(gs[1, :], sharex=top), 'v')]):
        for x, points in zip(values, sweep):
            for u, v, kind in points:
                key = 'stable' if kind.startswith('stable') else 'saddle' if kind.startswith('saddle') else 'unstable'
                ax.scatter(x, u if which == 'u' else v, **styles[key], zorder=3)
        for direction, marker in (('up', '^'), ('down', 'v')):
            rows = np.array((cycles or {}).get(direction, [])).reshape(-1, 6)
            lo_col, hi_col = (1, 2) if which == 'u' else (3, 4)
            for col in (lo_col, hi_col):
                ax.scatter(rows[:, 0], rows[:, col], marker=marker, s=22, facecolor='none',
                           edgecolor='tab:green', lw=0.9, zorder=2)
        for b, label in bifurcations:
            ax.axvline(b, color='tab:purple', ls='--', lw=1.2)
            if row == 0:  # labels above the plot, clear of the branches
                ax.annotate(f"{name} = {b:.3g}\n{label}", (b, 1), xycoords=('data', 'axes fraction'), xytext=(0, 3),
                            textcoords='offset points', ha='center', va='bottom', fontsize=8, color='tab:purple')
        ax.axvline(current, color='0.5', lw=1, ls=':')
        ax.set_ylabel(f'{which} at the fixed point')
    ax.annotate(f"current {name} = {current:g}", (current, 0), xycoords=('data', 'axes fraction'), xytext=(4, 4),
                textcoords='offset points', fontsize=8, color='0.4')
    ax.set_xlim(values[0], values[-1])
    ax.set_xlabel(name)
    top.tick_params(labelbottom=False)
    top.set_title(f"{model['name']}: bifurcation diagram (no diffusion), other parameters "
                  + ", ".join(f"{k} = {v:g}" for k, v in model['params'].items() if k != name), fontsize=11, pad=30)
    for key, text in [('stable', 'stable'), ('saddle', 'saddle'), ('unstable', 'unstable node / spiral')]:
        top.scatter([], [], **{**styles[key], 's': 30}, label=text)
    if cycles and (cycles['up'] or cycles['down']):
        for marker, text in (('^', 'limit cycle max/min,\nsweeping up'), ('v', 'limit cycle max/min,\nsweeping down')):
            top.scatter([], [], marker=marker, s=30, facecolor='none', edgecolor='tab:green', label=text)
    top.legend(fontsize=9, loc='upper left', bbox_to_anchor=(1.005, 1), frameon=False)

    (u_lo, u_hi), (v_lo, v_hi) = spec.phase_range
    uu, vv = np.meshgrid(np.linspace(u_lo, u_hi, 200), np.linspace(v_lo, v_hi, 200))
    at_bifurcation = {b for b, _ in bifurcations}
    for k, x in enumerate(snapshots):
        ax = fig.add_subplot(gs[2, k])
        f, g = spec.factory(**{**model['params'], name: x})
        ax.contour(uu, vv, f(uu, vv), levels=[0], colors='tab:red')   # u-nullcline
        ax.contour(uu, vv, g(uu, vv), levels=[0], colors='tab:blue')  # v-nullcline
        for u, v, kind in fixed_point_signature(spec, model['params'], name, x):
            ax.plot(u, v, 'o', ms=8, mfc='k' if kind.startswith('stable') else 'w', mec='k', zorder=5)
        ax.set_title(f"{name} = {x:.3g}" + ("\n(bifurcation)" if x in at_bifurcation else ""), fontsize=9,
                     color='tab:purple' if x in at_bifurcation else 'k')
        ax.set_xlabel('u', fontsize=9)
        if k == 0:
            ax.set_ylabel('v', fontsize=9)
        ax.tick_params(labelsize=8)
    fig.suptitle("top two: fixed points against the parameter  |  bottom: nullclines (red: du/dt = 0, blue: dv/dt = 0), "
                 "● stable / ○ unstable", fontsize=10)
    plt.show()
    return fig


# === 8c. TWO-PARAMETER BIFURCATION MAP: how two kinetic parameters move each other's bifurcations
# MODELS[cfg.model].bifurcation_plane = (x_param, x_range, y_param, y_range). Every (x, y) is coloured by its set of
# fixed points (how many, and which are stable / saddle / unstable). The borders between colours are the bifurcation
# curves, refined by bisection along rows and columns and drawn by type:
#   black  saddle-node (fold)  det J = 0: fixed points appear / vanish in pairs (or a stable point becomes a saddle)
#   blue   Hopf                tr J = 0 with det J > 0: a fixed point changes stability, the count stays the same
#   red    Turing              with your Du, Dv and network: a stable fixed point gains (or loses) a growing
#                              non-uniform mode with real λ, while nothing changes without diffusion
# Where there is no stable fixed point the region is split by what a lone node (no diffusion) does when started just
# off the unstable fixed point: oscillatory (it settles on a limit cycle, stays bounded) or divergent (it runs off to
# large u, v). The border between them is not a local bifurcation (for FitzHugh-Nagumo it is roughly the homoclinic
# curve, where the limit cycle hits a saddle), so it shows as a change of colour, not a line.
# Cell 8b's diagram is one horizontal slice (dotted line), so its bifurcations are where that line crosses a curve.

BIFURCATION_PLANE_POINTS = 50  # grid points per axis (~3 ms each, so 50 -> ~10 s)
PLANE_CURVES = {'saddle-node': dict(color='k', label='saddle-node (fold): det J = 0'),
                'Hopf': dict(color='tab:blue', label='Hopf: tr J = 0, det J > 0'),
                'Turing': dict(color='tab:red', label='Turing: a non-uniform network mode of a\nstable state '
                                                      'crosses Re λ = 0 (pattern\ngrows on the side away from Hopf)')}


def plane_fixed_points(spec, f, g):
    """Fixed points inside spec.plane_range (or phase_range). A wide plane_range also gets the phase_range guesses,
    so the fixed points near the middle aren't missed between its coarse starting grid."""
    search = spec.plane_range or spec.phase_range
    found = find_fixed_points(f, g, *spec.phase_range)
    if spec.plane_range is not None:
        found += [p for p in find_fixed_points(f, g, *spec.plane_range)
                  if not any(np.allclose(p, q, atol=1e-6) for q in found)]
    (u_lo, u_hi), (v_lo, v_hi) = search
    return [(u, v) for u, v in found if u_lo <= u <= u_hi and v_lo <= v <= v_hi]


def plane_point(spec, params, x_name, x, y_name, y, diffusion=None, modes=None, tol=1e-9):
    """(signature, turing, start) at (x, y): the fixed-point counts by kind; whether a stable fixed point has a
    growing, non-oscillating non-uniform network mode (Turing; False without diffusion / modes); and, when there is no
    stable fixed point, the one a lone node is started from to see if it oscillates or diverges (else None)."""
    f, g = spec.factory(**{**params, x_name: x, y_name: y})
    kinds, turing, points = [], False, plane_fixed_points(spec, f, g)
    for u, v in points:
        J = numerical_jacobian(f, g, u, v)
        kind = classify(J).split(' ')[0]
        kinds.append(kind)
        if kind == 'stable' and modes is not None and len(modes) and np.isfinite(J).all():
            leading = mode_eigenvalues(J, diffusion['Du'], diffusion['Dv'], modes)[0]
            turing |= bool(np.any((leading.real > tol) & (np.abs(leading.imag) < tol)))
    start = None
    if points and 'stable' not in kinds:  # prefer the unstable node / spiral a limit cycle would surround
        start = points[kinds.index('unstable')] if 'unstable' in kinds else points[0]
    signature = tuple((k, kinds.count(k)) for k in ('stable', 'saddle', 'unstable') if k in kinds)
    return signature, turing, start


def lone_node_bounded(spec, params, x_name, y_name, points, T=600.0, dt=0.01, limit=1e3, growth=1.5):
    """For each (x, y, u0, v0): does a single node (no diffusion) started at (u0 + 0.01, v0) stay bounded? Diverged if
    it passes `limit`, or if it is still growing: its largest |u| + |v| over the second half of the run is more than
    `growth` times that over the first half (a limit cycle repeats the same size; a slow runaway near a fold - e.g.
    FitzHugh-Nagumo b just below 0, e-folding every 1/(eps |b|) - keeps getting bigger long before it hits the limit).
    All points are integrated together (parameters as arrays), so a whole grid takes a few seconds."""
    if not points:
        return np.array([], dtype=bool)
    x, y, u, v = (np.array(column, dtype=float) for column in zip(*points))
    f, g = spec.factory(**{**params, x_name: x, y_name: y})
    u = u + 0.01  # kick u only: callers start at (centre - 0.01, centre - 0.01), and +0.01 on both put it
                  # exactly on a fixed point at the centre (FitzHugh-Nagumo a = 0), where it never moves
    alive = np.ones(len(u), dtype=bool)
    n = int(T / dt)
    size = np.zeros((2, len(u)))  # largest |u| + |v| in each half of the run
    with np.errstate(all='ignore'):
        for step in range(n):
            du, dv = f(u, v), g(u, v)
            u, v = np.where(alive, u + dt * du, u), np.where(alive, v + dt * dv, v)
            alive &= np.isfinite(u) & np.isfinite(v) & (np.abs(u) < limit) & (np.abs(v) < limit)
            half = 2 * step // n
            size[half] = np.maximum(size[half], np.where(alive, np.abs(u) + np.abs(v), 0))
            if not alive.any():
                break
    return alive & (size[1] <= growth * size[0])


def plane_signature(spec, params, x_name, x, y_name, y):
    return plane_point(spec, params, x_name, x, y_name, y)[0]


def describe_signature(signature, behaviour=None):
    if behaviour is not None:
        return f"no stable fixed point: {behaviour.upper()}"
    if not signature:
        return 'no fixed point in range'
    text = ' + '.join(f"{n} {kind}" for kind, n in signature)
    if signature == (('unstable', 1),):
        text += ' (oscillates)'
    elif dict(signature).get('stable', 0) == 2:
        text += ' (bistable)'
    return text


def explain_signature(signature, behaviour=None):
    """What a node does in a region with these fixed points (no diffusion), for the legend. behaviour: 'oscillatory' /
    'divergent' from lone_node_bounded where there is no stable fixed point."""
    if behaviour == 'oscillatory':
        return 'nothing to settle on: a node circles a\nlimit cycle forever (stays bounded)'
    if behaviour == 'divergent':
        return 'nothing to settle on: a node runs off\nto large u, v'
    n = dict(signature)
    stable, saddle, unstable = n.get('stable', 0), n.get('saddle', 0), n.get('unstable', 0)
    if not signature:
        return 'none found in the searched (u, v) range'
    if stable == 0:
        if saddle == 0:
            return 'nothing to settle on: every node keeps\noscillating (limit cycle around the spiral)'
        if unstable == 0:
            return 'nothing to settle on: nodes run off\nto large u, v'
        return 'nothing to settle on: nodes oscillate or\nrun off, depending on where they start'
    if stable == 1:
        if saddle == 0 and unstable == 0:
            return 'monostable: every node returns to the one\nuniform state (Turing can act here)'
        return ('monostable: nodes near the stable state return\nto it; the saddle(s) mark how far a kick can go'
                + ('\nbefore it escapes' if saddle else ''))
    if stable == 2:
        return 'bistable: each node falls to one of two states,\nsplit by the saddle -> domains / labyrinths'
    return f'multistable: {stable} stable states to fall into'


def border_kind(a, b):
    """Which bifurcation separates fixed-point signatures a and b (None: a point just left the plotted range)."""
    count = lambda s: sum(n for _, n in s)
    if (count(a) - count(b)) % 2:
        return None
    if count(a) != count(b) or dict(a).get('saddle', 0) != dict(b).get('saddle', 0):
        return 'saddle-node'
    return 'Hopf'


def border_segments(points, n_rows, n_cols):
    """Join refined border points into line segments, marching-squares style: inside each grid cell, the crossings on
    its edges are paired up (nearest first). points: {(edge, i, j): (x, y)}, edge 'h' = (i, j)-(i, j+1), 'v' =
    (i, j)-(i+1, j)."""
    segments = []
    for i in range(n_rows - 1):
        for j in range(n_cols - 1):
            on_cell = [np.asarray(points[key]) for key in (('h', i, j), ('h', i + 1, j), ('v', i, j), ('v', i, j + 1))
                       if key in points]
            while len(on_cell) >= 2:
                pairs = [(np.linalg.norm(on_cell[a] - on_cell[b]), a, b)
                         for a in range(len(on_cell)) for b in range(a + 1, len(on_cell))]
                _, a, b = min(pairs)
                segments.append((on_cell[a], on_cell[b]))
                on_cell = [p for k, p in enumerate(on_cell) if k not in (a, b)]
    return segments


def bifurcation_plane(cfg, model, diffusion=None, net=None):
    """xs, ys, grid of regions (signature, 'oscillatory' / 'divergent' / None), turing (bool grid), curves
    {kind: [segment, ...]}, names. With diffusion and net, also the Turing curve."""
    spec = MODELS[cfg.model]
    if spec.bifurcation_plane is None:
        raise ValueError(f"no bifurcation_plane set for {cfg.model} in MODELS")
    x_name, x_range, y_name, y_range = spec.bifurcation_plane
    xs = np.linspace(*x_range, BIFURCATION_PLANE_POINTS)
    ys = np.linspace(*y_range, BIFURCATION_PLANE_POINTS)
    modes = None
    if diffusion is not None and net is not None:
        modes = np.unique(np.round(net['eigvals'], 9))
        modes = modes[np.abs(modes) > 1e-9]  # non-uniform modes only: diffusion can't touch the uniform one
    at = lambda x, y: plane_point(spec, model['params'], x_name, x, y_name, y, diffusion, modes)
    grid = [[at(x, y) for x in xs] for y in ys]

    def is_fold(*ends):  # a real fold: just before it the two vanishing fixed points sit next to each other
        sets = []
        for x, y in ends:
            f, g = spec.factory(**{**model['params'], x_name: x, y_name: y})
            sets.append(np.array(plane_fixed_points(spec, f, g)).reshape(-1, 2))
        more = max(sets, key=len)
        if len(more) < 2:
            return False
        (u_lo, u_hi), (v_lo, v_hi) = spec.plane_range or spec.phase_range
        scaled = more / [u_hi - u_lo, v_hi - v_lo]
        gaps = np.linalg.norm(scaled[:, None] - scaled[None], axis=-1)[np.triu_indices(len(more), 1)]
        return gaps.min() < 0.02

    def bisect(i, j, di, dj, key):  # 10 steps between grid neighbours -> the two ends, either side of the border
        a, b = np.array([xs[j], ys[i]]), np.array([xs[j + dj], ys[i + di]])
        for _ in range(10):
            middle = (a + b) / 2
            a, b = (middle, b) if key(at(*middle)) == key(grid[i][j]) else (a, middle)
        return a, b

    points = {kind: {} for kind in PLANE_CURVES}
    for i in range(len(ys)):
        for j in range(len(xs)):
            for edge, di, dj in (('h', 0, 1), ('v', 1, 0)):
                if i + di >= len(ys) or j + dj >= len(xs):
                    continue
                (sig_a, turing_a, _), (sig_b, turing_b, _) = grid[i][j], grid[i + di][j + dj]
                if sig_a != sig_b:
                    kind = border_kind(sig_a, sig_b)
                    if kind is not None:
                        ends = bisect(i, j, di, dj, lambda p: p[0])
                        if kind == 'saddle-node' and not is_fold(*ends):
                            continue  # a pair of fixed points ran out of the searched range together: no fold
                        points[kind][(edge, i, j)] = sum(ends) / 2
                    continue
                # same fixed points either side: only what diffusion does changed
                if turing_a != turing_b:
                    points['Turing'][(edge, i, j)] = sum(bisect(i, j, di, dj, lambda p: p[1])) / 2
    curves = {kind: border_segments(p, len(ys), len(xs)) for kind, p in points.items()}
    # with no stable fixed point, does a lone node oscillate (bounded) or diverge? All such points integrated together
    checks = [(i, j) for i in range(len(ys)) for j in range(len(xs)) if grid[i][j][2] is not None]
    # started from the middle of the phase plane, not just off the fixed point: near a fold a saddle repels so weakly
    # (FitzHugh-Nagumo b just below 0) that a node started next to it sits there for most of the run
    centre = [np.mean(r) for r in spec.phase_range]
    bounded = lone_node_bounded(spec, model['params'], x_name, y_name,
                                [(xs[j], ys[i], centre[0] - 0.01, centre[1] - 0.01) for i, j in checks])
    behaviour = {(i, j): 'oscillatory' if ok else 'divergent' for (i, j), ok in zip(checks, bounded)}
    # one colour each for oscillatory / divergent, whatever saddles and unstable points they hold
    regions = [[((), behaviour[i, j]) if (i, j) in behaviour else (grid[i][j][0], None) for j in range(len(xs))]
               for i in range(len(ys))]
    turing = np.array([[point[1] for point in row] for row in grid])
    return xs, ys, regions, turing, curves, (x_name, y_name)


def plot_bifurcation_plane(cfg, model, xs, ys, grid, turing, curves, names, show_current=False, motion=None,
                           in_step=None, diffusion=None):
    from matplotlib.collections import LineCollection
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    x_name, y_name = names
    kinds = sorted({s for row in grid for s in row}, key=lambda s: (s[1] is None, -sum(n for _, n in s[0]), s))
    index = np.array([[kinds.index(s) for s in row] for row in grid])
    palette = ['#d9d9d6', '#2a78d6', '#eb6834', '#8b5fbf', '#c9a227', '#3a9e6f', '#a6611a', '#d64f8a', '#5fb8c9',
               '#7a7a2e']
    colours = [palette[k % len(palette)] for k in range(len(kinds))]

    fig, ax = plt.subplots(figsize=(12.5, 9), constrained_layout=True)
    # each region filled on its own (contourf of its indicator), so the edges follow the curves instead of grid steps
    for k, colour in enumerate(colours):
        ax.contourf(xs, ys, (index == k).astype(float), levels=[0.5, 1.5], colors=[colour], alpha=0.45,
                    antialiased=True)
    for kind, segments in curves.items():
        if segments:
            ax.add_collection(LineCollection(segments, colors=PLANE_CURVES[kind]['color'], linewidths=2,
                                             linestyles=PLANE_CURVES[kind].get('ls', '-'), capstyle='round',
                                             zorder=3))
    in_step_line = in_step is not None and np.nanmin(in_step, initial=np.inf) < 0 < np.nanmax(in_step, initial=-np.inf)
    if in_step_line:  # where nodes oscillating in step stop staying in step on this network (in_step_plane)
        ax.contour(xs, ys, in_step, levels=[0], colors='tab:purple', linewidths=2, linestyles='--', zorder=3)
    if motion is not None:  # what the network actually did at each sampled point (motion_plane)
        mx, my, classes = motion[:3]
        for kind, style in MOTION_CLASSES.items():
            at = [(x, y) for x, y, c in zip(mx, my, classes) if c == kind]
            if at:
                plain = style['marker'] in ('x', '.') or style['marker'].startswith('$')  # no white outline
                ax.scatter(*np.array(at).T, marker=style['marker'], color=style['color'],
                           s=110 if style['marker'].startswith('$') else 70, zorder=4,
                           edgecolors=None if plain else 'w', linewidths=0.6)
    hopf = MODELS[cfg.model].hopf  # analytic Hopf condition, if the model has one: shown in the legend
    current = model['params']
    if show_current:  # the run's own (x, y) and cell 8b's sweep through it
        ax.axhline(current[y_name], color='0.3', ls=':', lw=1)
        ax.plot(current[x_name], current[y_name], marker='*', ms=16, color='k', mec='w', mew=1.5, zorder=5)
        ax.annotate(f"current ({x_name}={current[x_name]:g}, {y_name}={current[y_name]:g})",
                    (current[x_name], current[y_name]), textcoords='offset points', fontsize=9,
                    **(dict(xytext=(-10, 8), ha='right') if current[x_name] > (xs[0] + xs[-1]) / 2
                       else dict(xytext=(8, 8))))
    ax.legend(handles=[Patch(color=c, alpha=0.6, label=f"{describe_signature(*s)}\n{explain_signature(*s)}")
                       for c, s in zip(colours, kinds)]
                      + [plt.Line2D([], [], color=PLANE_CURVES[k]['color'], lw=2, ls=PLANE_CURVES[k].get('ls', '-'),
                                    label=PLANE_CURVES[k]['label'] + (f"\n(analytic: {hopf[1]})"
                                                                      if k == 'Hopf' and hopf is not None else ''))
                         for k in PLANE_CURVES if curves.get(k)]
                      + ([plt.Line2D([], [], color='tab:purple', lw=2, ls='--',
                                     label='in step breaks up: inside the oscillating region,\nnodes ticking together '
                                           'stop staying together\non this network (a non-uniform mode grows on\n'
                                           'the limit cycle) on the side where '
                                           + ('b' if names[0] == 'b' else names[0]) + ' is '
                                           + in_step_side(xs, in_step))] if in_step_line else [])
                      + ([plt.Line2D([], [], color='0.3', ls=':', label='cell 8b sweep')] if show_current else [])
                      + ([plt.Line2D([], [], ls='', marker=MOTION_CLASSES[k]['marker'], color=MOTION_CLASSES[k]['color'],
                                     ms=8, label='run: ' + MOTION_CLASSES[k]['label'])
                          for k in MOTION_CLASSES if k in motion[2]] if motion is not None else []),
              loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=8.5, frameon=False, labelspacing=0.6,
              title='fixed points (no diffusion) and what nodes do')
    ax.set_xlim(xs[0], xs[-1])
    ax.set_ylim(ys[0], ys[-1])
    ax.set_xlabel(x_name)
    ax.set_ylabel(y_name)
    others = ", ".join(f"{k} = {v:g}" for k, v in current.items() if k not in names)
    network = (f"Du = {diffusion['Du']:g}, Dv = {diffusion['Dv']:g}, {cfg.grid_size}×{cfg.grid_size} network"
               if diffusion is not None else None)
    layers = ['colours, black & blue lines: one node, no diffusion']
    if network:
        layers.append(f"red{' & purple' if in_step_line else ''} lines"
                      f"{' & markers' if motion is not None else ''}: {network}")
    if motion is not None:
        seeds = len(motion[5][0]) if len(motion) > 5 and motion[5] else 1
        layers.append(f"markers: runs to T = {motion[4]:.4g}, {seeds} random start{'s' if seeds > 1 else ''} each")
    ax.set_title(f"{model['name']}: two-parameter bifurcation map ({others})\n" + "\n".join(layers), fontsize=10)
    plt.show()
    return fig


# === 8d. TURING BIFURCATION: the same sweep as 8b, but with diffusion on this network
# Cell 8b's parameter and range, now with your Du, Dv and the network's Laplacian modes. At each value the fixed point
# the run starts from is linearised and every mode Λ gets a growth rate Re λ (the dispersion relation):
#   Turing point  a non-uniform mode (Λ < 0) crosses Re λ = 0 with real λ -> a stationary pattern appears
#   Hopf point    the uniform mode (Λ = 0) crosses with complex λ         -> the whole network oscillates (same as 8b:
#                 diffusion can't touch the uniform mode)
# Whichever is crossed first as the parameter moves decides what you see. Top: Re λ of each of your network's modes.
# Bottom: the dispersion relation over (parameter, Λ) for a continuous Λ. The black curve is Re λ = 0 (the neutral
# curve), inside the dotted curve λ is complex (oscillatory), and the grey lines are the modes your network has.
# Du, Dv stay fixed while the parameter moves, so the designed peak (target_mode, target_growth) only holds at the
# current value.

TURING_LAMBDA_POINTS = 200  # Λ values in the continuous map


def turing_sweep(cfg, model, diffusion, net, name, values):
    spec = MODELS[cfg.model]
    modes = np.unique(np.round(net['eigvals'], 9))
    Lambda = np.linspace(1.1 * min(modes.min(), -1e-3), 0, TURING_LAMBDA_POINTS)
    current = model['params'][name]
    start = int(np.argmin(np.abs(values - current)))
    J_at = [None] * len(values)
    # follow the run's own fixed point outwards from the current value (a fresh solve could jump to another branch)
    for order in (range(start, len(values)), range(start - 1, -1, -1)):
        previous = model['steady_state']
        for k in order:
            f, g = spec.factory(**{**model['params'], name: values[k]})
            for guess in (previous, model['steady_state'], spec.guess):
                try:
                    previous = parameters.find_steady_state(f, g, initial_guess=guess)
                except RuntimeError:
                    continue
                J_at[k] = numerical_jacobian(f, g, *previous)
                break
            else:  # the followed point vanished (fold): carry on from the nearest remaining fixed point
                points = find_fixed_points(f, g, *spec.phase_range)
                if points:
                    previous = min(points, key=lambda p: np.linalg.norm(p - previous))
                    J_at[k] = numerical_jacobian(f, g, *previous)
    keep = [k for k in range(len(values)) if J_at[k] is not None and np.isfinite(J_at[k]).all()]
    J = np.array([J_at[k] for k in keep])
    network = mode_eigenvalues(J[:, None], diffusion['Du'], diffusion['Dv'], modes)[0]          # (values, modes)
    continuous = mode_eigenvalues(J[:, None], diffusion['Du'], diffusion['Dv'], Lambda)[0]      # (values, Λ)
    return {'name': name, 'values': values[keep], 'modes': modes, 'Lambda': Lambda, 'network': network,
            'continuous': continuous}


def turing_crossings(sweep, tol=1e-9):
    """Where the uniform mode, and the fastest non-uniform mode, cross Re λ = 0 (linear interpolation)."""
    x, modes, lam = sweep['values'], sweep['modes'], sweep['network']
    uniform = np.abs(modes) < 1e-9
    crossings = []
    for label, columns in (('uniform', uniform), ('non-uniform', ~uniform)):
        if not columns.any():
            continue
        rates = lam[:, columns].real
        fastest = rates.max(axis=1)
        for k in np.flatnonzero(np.sign(fastest[:-1]) != np.sign(fastest[1:])):
            t = fastest[k] / (fastest[k] - fastest[k + 1])
            at = x[k] + t * (x[k + 1] - x[k])
            side = k if fastest[k] > 0 else k + 1  # the unstable side
            j = np.argmax(rates[side])
            mode = modes[columns][j]
            oscillating = abs(lam[side, columns][j].imag) > tol
            if label == 'uniform':
                kind = 'Hopf (whole network oscillates)' if oscillating else 'uniform mode unstable (saddle / runaway)'
            else:
                kind = f"{'wave instability' if oscillating else 'Turing'}: mode Λ = {mode:.3g}"
            crossings.append((at, kind, 'gains' if fastest[k + 1] > 0 else 'loses'))
    return sorted(crossings)


def plot_turing_bifurcation(cfg, model, diffusion, sweep, crossings, n_nodes):
    from matplotlib.colors import TwoSlopeNorm
    name, x, modes = sweep['name'], sweep['values'], sweep['modes']
    current = model['params'][name]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 9), sharex=True, constrained_layout=True,
                                      gridspec_kw={'height_ratios': [1, 1.2]})
    cmap = plt.get_cmap('viridis')
    for j, mode in enumerate(modes):
        rates = sweep['network'][:, j]
        if abs(mode) < 1e-9:
            top.plot(x, rates.real, color='k', lw=2.2, zorder=4, label='uniform mode (Λ = 0)')
        else:
            top.plot(x, rates.real, color=cmap(mode / modes.min()), lw=1, zorder=3)
        oscillating = np.abs(rates.imag) > 1e-9
        top.plot(x[oscillating], rates.real[oscillating], 'o', ms=2, color='0.35', zorder=5)
    top.plot([], [], 'o', ms=3, color='0.35', label='oscillatory (complex λ)')
    top.axhline(0, color='0.3', lw=0.8)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, modes.min()))
    fig.colorbar(sm, ax=top, label='network mode Λ', pad=0.01)
    top.set_ylabel('growth rate Re λ')
    rates = sweep['network'].real
    top.set_ylim(max(rates.min(), -3 * max(np.abs(rates).max(axis=1).min(), 0.2)), 1.15 * max(rates.max(), 0.05))
    top.legend(fontsize=9, loc='lower left', frameon=False)
    top.set_title(f"{model['name']}: Turing bifurcation on your network ({n_nodes} nodes, "
                  f"Du = {diffusion['Du']:.3g}, Dv = {diffusion['Dv']:.3g}), other parameters "
                  + ", ".join(f"{k} = {v:g}" for k, v in model['params'].items() if k != name), fontsize=11, pad=30)

    growth = sweep['continuous'].real.T
    limit = np.abs(growth).max()
    mesh = bottom.pcolormesh(x, sweep['Lambda'], growth, cmap='RdBu_r', shading='nearest',
                             norm=TwoSlopeNorm(0, -limit, limit))
    fig.colorbar(mesh, ax=bottom, label='growth rate Re λ', pad=0.01)
    bottom.contour(x, sweep['Lambda'], growth, levels=[0], colors='k', linewidths=1.5)
    complex_part = (np.abs(sweep['continuous'].imag.T) > 1e-9).astype(float)
    if 0 < complex_part.mean() < 1:
        bottom.contour(x, sweep['Lambda'], complex_part, levels=[0.5], colors='0.2', linestyles=':', linewidths=1.2)
    for mode in modes:
        bottom.axhline(mode, color='0.5', lw=0.5, alpha=0.6)
    bottom.set_ylabel('Laplacian eigenvalue Λ')
    bottom.set_xlabel(name)

    for ax in (top, bottom):
        ax.axvline(current, color='0.5', lw=1, ls=':')
        for at, kind, _ in crossings:
            ax.axvline(at, color='tab:purple', ls='--', lw=1.2)
    for at, kind, change in crossings:
        top.annotate(f"{name} = {at:.3g}\n{kind}", (at, 1), xycoords=('data', 'axes fraction'), xytext=(0, 3),
                     textcoords='offset points', ha='center', va='bottom', fontsize=8, color='tab:purple')
    bottom.annotate(f"current {name} = {current:g}", (current, 0), xycoords=('data', 'axes fraction'), xytext=(4, 4),
                    textcoords='offset points', fontsize=8, color='0.2')
    bottom.set_xlim(x[0], x[-1])
    plt.show()
    return fig


# === 8e. DISPERSION ACROSS TWO PARAMETERS: how two kinetic parameters reshape the dispersion relation together
# Du, Dv and the network stay fixed (as in 8d) while two kinetic parameters change, and the run's fixed point is
# followed from the current values. Small multiples: the dispersion relation at a few (x, y) combinations, one panel
# each, on the same axes (red dots = your network's unstable modes). Maps, over a finer grid: the fastest growth
# among your network's modes (black line = 0, the edge of patterning) and which mode Λ wins there (the wavelength).
# Reading the maps: contours parallel to an axis -> that parameter doesn't matter there; diagonal contours -> the two
# trade off (raising one can be undone by changing the other); bunched contours -> small changes matter a lot.

DISPERSION_PANELS = 4        # values of each parameter in the small multiples
DISPERSION_MAP_POINTS = 40   # grid points per axis in the maps


def dispersion_parameters(spec, model_name):
    """(x_name, x_range, y_name, y_range): MODELS[...].bifurcation_plane, or param_plane."""
    plane = spec.bifurcation_plane or spec.param_plane
    if plane is None:
        raise ValueError(f"no bifurcation_plane or param_plane set for {model_name} in MODELS - pass x and y")
    return plane


def follow_fixed_points(spec, model, x_name, xs, y_name, ys):
    """Jacobian (and kind) of the run's fixed point at every (x, y), continued outwards from the current values so
    it stays on the same branch where it can. NaN where no fixed point is found."""
    params = model['params']
    J = np.full((len(ys), len(xs), 2, 2), np.nan)

    def solve(x, y, previous):
        f, g = spec.factory(**{**params, x_name: x, y_name: y})
        for guess in (previous, model['steady_state'], spec.guess):
            try:
                point = parameters.find_steady_state(f, g, initial_guess=guess)
            except RuntimeError:
                continue
            if np.isfinite(point).all():
                return point, numerical_jacobian(f, g, *point)
        # Newton stalls near a fold (the followed point has just vanished): search the whole phase plane and take
        # the fixed point nearest the last one
        points = [np.array(p) for p in plane_fixed_points(spec, f, g) if np.isfinite(p).all()]
        if points:
            point = min(points, key=lambda p: np.linalg.norm(p - previous))
            return point, numerical_jacobian(f, g, *point)
        return previous, None

    i0, j0 = int(np.argmin(np.abs(ys - params[y_name]))), int(np.argmin(np.abs(xs - params[x_name])))
    column = {}  # up and down the column through the current x, then out along each row
    for order in (range(i0, len(ys)), range(i0 - 1, -1, -1)):
        previous = model['steady_state']
        for i in order:
            previous, Jp = solve(xs[j0], ys[i], previous)
            if Jp is not None:
                J[i, j0], column[i] = Jp, previous
    for i in range(len(ys)):
        for order in (range(j0 + 1, len(xs)), range(j0 - 1, -1, -1)):
            previous = column.get(i, model['steady_state'])
            for j in order:
                previous, Jp = solve(xs[j], ys[i], previous)
                if Jp is not None:
                    J[i, j] = Jp
    return J


def dispersion_across(cfg, model, diffusion, net, x=None, y=None):
    """x, y = (name, (lo, hi)); None -> MODELS[...].bifurcation_plane."""
    spec = MODELS[cfg.model]
    if x is None or y is None:
        x_name, x_range, y_name, y_range = dispersion_parameters(spec, cfg.model)
        x, y = x or (x_name, x_range), y or (y_name, y_range)
    for name, _ in (x, y):
        if name not in model['params']:
            raise ValueError(f"{cfg.model} has no parameter '{name}' - its parameters are {', '.join(model['params'])}")
    modes = np.unique(np.round(net['eigvals'], 9))
    low = 1.05 * min(modes.min(), -1e-3)
    Lambda = np.unique(np.concatenate([np.linspace(low, 0, 300), -np.geomspace(1e-4, abs(low), 200)]))
    out = {'x': x[0], 'y': y[0], 'modes': modes, 'Lambda': Lambda}
    for key, n in (('panel', DISPERSION_PANELS), ('map', DISPERSION_MAP_POINTS)):
        xs, ys = np.linspace(*x[1], n), np.linspace(*y[1], n)
        J = follow_fixed_points(spec, model, x[0], xs, y[0], ys)
        grid = Lambda if key == 'panel' else modes
        lam = mode_eigenvalues(J[..., None, :, :], diffusion['Du'], diffusion['Dv'], grid)[0]  # (y, x, Λ)
        out[key] = {'xs': xs, 'ys': ys, 'J': J, 'lam': lam}
    lam = out['map']['lam']
    rates = np.where(np.isfinite(lam.real), lam.real, -np.inf)
    fastest = np.argmax(rates, axis=-1)
    out['map']['growth'] = np.where(np.isfinite(rates.max(axis=-1)), rates.max(axis=-1), np.nan)
    out['map']['mode'] = np.where(out['map']['growth'] > 1e-9, modes[fastest], np.nan)
    out['map']['oscillating'] = np.abs(np.take_along_axis(lam.imag, fastest[..., None], -1)[..., 0]) > 1e-9
    return out


def plot_dispersion_across(cfg, model, diffusion, d):
    from matplotlib.colors import TwoSlopeNorm
    x_name, y_name, modes, Lambda = d['x'], d['y'], d['modes'], d['Lambda']
    p = d['panel']
    xs, ys, lam = p['xs'], p['ys'], p['lam']
    curves = lam.real[np.isfinite(lam.real)]
    top = 1.2 * max(curves.max() if curves.size else 0, 0.05)
    bottom = max(curves.min() if curves.size else -1, -3 * top)
    current = model['params']
    others = ", ".join(f"{k} = {v:g}" for k, v in current.items() if k not in (x_name, y_name))
    design = f"Du = {diffusion['Du']:.3g}, Dv = {diffusion['Dv']:.3g} (fixed), {len(modes)} distinct network modes"

    fig, axes = plt.subplots(len(ys), len(xs), figsize=(2.6 * len(xs) + 1, 2.2 * len(ys) + 1), sharex=True,
                             sharey=True, constrained_layout=True, squeeze=False)
    network = mode_eigenvalues(p['J'][..., None, :, :], diffusion['Du'], diffusion['Dv'], modes)[0].real
    for i, yv in enumerate(ys):
        for j, xv in enumerate(xs):
            ax = axes[len(ys) - 1 - i, j]  # highest y on top, as on the maps
            if not np.isfinite(p['J'][i, j]).all():
                ax.text(0.5, 0.5, 'no fixed point', ha='center', va='center', transform=ax.transAxes, color='0.4')
                continue
            curve = lam[i, j]
            ax.fill_between(Lambda, 0, 1, where=curve.real > 0, transform=ax.get_xaxis_transform(),
                            color='tab:red', alpha=0.1, lw=0)
            ax.plot(Lambda, curve.real, color='0.55', lw=1.4)
            ax.plot(Lambda, np.where(np.abs(curve.imag) > 1e-9, curve.real, np.nan), color='tab:orange', lw=2.2)
            unstable = network[i, j] > 1e-9
            ax.scatter(modes, network[i, j], s=12, c=np.where(unstable, 'tab:red', 'tab:blue'), zorder=3)
            ax.axhline(0, color='k', lw=0.7)
            ax.set_title(f"{x_name} = {xv:.3g}, {y_name} = {yv:.3g}\n{classify(p['J'][i, j]).split(' (')[0]}, "
                         f"{unstable.sum()} unstable", fontsize=8)
            ax.tick_params(labelsize=7)
    axes[0, 0].set_ylim(bottom - 0.05 * (top - bottom), top)
    for ax in axes[-1]:
        ax.set_xlabel('Λ', fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel('Re λ', fontsize=9)
    fig.suptitle(f"{model['name']}: dispersion relation as {x_name} (columns) and {y_name} (rows) change\n"
                 f"{design}{', ' + others if others else ''}  |  orange: complex λ (oscillatory)", fontsize=11)
    plt.show()

    m = d['map']
    fig2, (left, right) = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    growth = m['growth']
    limit = np.nanmax(np.abs(growth)) if np.isfinite(growth).any() else 1
    mesh = left.pcolormesh(m['xs'], m['ys'], growth, cmap='RdBu_r', shading='nearest',
                           norm=TwoSlopeNorm(0, -limit, limit))
    fig2.colorbar(mesh, ax=left, label='fastest growth among network modes, Re λ')
    left.set_title('How fast the fastest mode grows (black: 0, dotted: oscillatory)', fontsize=10)
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('0.85')
    mesh = right.pcolormesh(m['xs'], m['ys'], m['mode'], cmap=cmap, shading='nearest')
    fig2.colorbar(mesh, ax=right, label='Λ of the fastest-growing mode')
    right.set_title('Which mode wins (grey: nothing grows)', fontsize=10)
    for ax in (left, right):
        if np.nanmin(growth) < 0 < np.nanmax(growth):
            ax.contour(m['xs'], m['ys'], growth, levels=[0], colors='k', linewidths=1.5)
        osc = (m['oscillating'] & (growth > 1e-9)).astype(float)
        if 0 < osc.mean() < 1:
            ax.contour(m['xs'], m['ys'], osc, levels=[0.5], colors='k', linestyles=':', linewidths=1.2)
        X, Y = np.meshgrid(xs, ys)
        ax.scatter(X, Y, marker='+', s=40, color='k', alpha=0.5, label='small-multiple panels')
        ax.plot(current[x_name], current[y_name], marker='*', ms=15, color='k', mec='w', mew=1.5, label='current')
        ax.set_xlabel(x_name)
        ax.set_ylabel(y_name)
    left.legend(fontsize=8, loc='upper left', framealpha=0.8)
    fig2.suptitle(f"{model['name']}: how {x_name} and {y_name} together decide what grows  |  {design}",
                  fontsize=11)
    plt.show()
    return fig, fig2


def show_dispersion_params(s, x=None, y=None):
    """Dispersion relation across two kinetic parameters, e.g. show_dispersion_params(s, x=('b', (-2, 2)),
    y=('eps', (0.1, 1))). None -> MODELS[...].bifurcation_plane. Returns (data, figures), or None."""
    try:
        d = dispersion_across(s.cfg, s.model, s.diffusion, s.net, x, y)
    except ValueError as err:
        print(f"Dispersion across parameters skipped: {err}")
        return None
    m, current = d['map'], s.model['params']
    grows = np.nanmean(m['growth'] > 1e-9)
    print(f"Dispersion across {d['x']} and {d['y']}: a network mode grows over {grows:.0%} of the map "
          f"({np.nanmean(m['oscillating'] & (m['growth'] > 1e-9)):.0%} oscillatory); at the current "
          f"{d['x']} = {current[d['x']]:g}, {d['y']} = {current[d['y']]:g}: {s.prediction}")
    return d, plot_dispersion_across(s.cfg, s.model, s.diffusion, d)


def show_phase_plane(s):
    """Returns (fixed points, figure)."""
    return phase_plane(s.model, *MODELS[s.cfg.model].phase_range)


def show_bifurcation(s):
    """Returns (parameter name, values, fixed points at each, bifurcations, limit cycles, figure), or None if the
    model has no bifurcation parameter."""
    cfg, model = s.cfg, s.model
    spec = MODELS[cfg.model]
    try:
        name, values, sweep, bifurcations = bifurcation_diagram(cfg, model)
    except ValueError as err:
        print(f"Bifurcation diagram skipped: {err}")
        return None
    for value, label in bifurcations:
        print(f"Bifurcation at {name} = {value:.4g}: {label}")
    if not bifurcations:
        print(f"No bifurcation for {name} in [{values[0]:g}, {values[-1]:g}] - widen the range in "
              "MODELS[...].bifurcation.")
    if spec.hopf is not None:
        roots = analytic_hopf(spec, model['params'], name, values)
        print(f"Analytic Hopf ({spec.hopf[1]}): {name} = "
              + (", ".join(f"{r:.4g}" for r in roots) if roots else 'none in this range'))
    cycles = limit_cycles(spec, model['params'], name, np.linspace(values[0], values[-1], LIMIT_CYCLE_POINTS))
    describe_limit_cycles(spec, model['params'], name, cycles, bifurcations)
    fig = plot_bifurcation(cfg, model, name, values, sweep, bifurcations, cycles)
    return name, values, sweep, bifurcations, cycles, fig


IN_STEP_MODES = 40  # network modes checked on the limit cycle (spread over the network's range of Λ)


def limit_cycle_jacobians(spec, params, x_name, y_name, points, T_settle=300.0, T_record=150.0, dt=0.01, h=1e-6):
    """For each (x, y, u0, v0): settle a lone node onto its limit cycle from (u0 + 0.01, v0) and return the Jacobian
    along one period, shape (steps, 2, 2) at spacing dt - or None where no clean cycle is found (settled, diverged,
    period > T_record). All points are settled together."""
    if not points:
        return []
    x, y, u, v = (np.array(column, dtype=float) for column in zip(*points))
    f, g = spec.factory(**{**params, x_name: x, y_name: y})
    u = u + 0.01  # kick u only: callers start at (centre - 0.01, centre - 0.01), and +0.01 on both put it
                  # exactly on a fixed point at the centre (FitzHugh-Nagumo a = 0), where it never moves
    with np.errstate(all='ignore'):
        for _ in range(int(T_settle / dt)):
            u, v = u + dt * f(u, v), v + dt * g(u, v)
        n = int(T_record / dt)
        track = np.empty((n, 2, len(u)))
        for k in range(n):
            u, v = u + dt * f(u, v), v + dt * g(u, v)
            track[k, 0], track[k, 1] = u, v
    out = []
    for p in range(len(u)):
        uu, vv = track[:, 0, p], track[:, 1, p]
        if not (np.isfinite(uu).all() and np.isfinite(vv).all()) or np.ptp(uu) < 1e-3:
            out.append(None)
            continue
        mid = (uu.max() + uu.min()) / 2
        up = np.where((uu[:-1] < mid) & (uu[1:] >= mid))[0]
        if len(up) < 2:
            out.append(None)
            continue
        cyc = slice(up[-2], up[-1])
        f_p, g_p = spec.factory(**{**params, x_name: x[p], y_name: y[p]})
        cu, cv = uu[cyc], vv[cyc]
        J = np.empty((len(cu), 2, 2))  # Jacobian along the cycle, by central differences
        J[:, 0, 0] = (f_p(cu + h, cv) - f_p(cu - h, cv)) / (2 * h)
        J[:, 0, 1] = (f_p(cu, cv + h) - f_p(cu, cv - h)) / (2 * h)
        J[:, 1, 0] = (g_p(cu + h, cv) - g_p(cu - h, cv)) / (2 * h)
        J[:, 1, 1] = (g_p(cu, cv + h) - g_p(cu, cv - h)) / (2 * h)
        out.append(J)
    return out


def expm2(A):
    """Matrix exponential of a stack of 2 × 2 real matrices (..., 2, 2), in closed form: with s = tr/2 and
    q = sqrt(s² - det), exp(A) = e^s (cosh q I + sinh(q)/q (A - s I))."""
    s = (A[..., 0, 0] + A[..., 1, 1]) / 2
    det = A[..., 0, 0] * A[..., 1, 1] - A[..., 0, 1] * A[..., 1, 0]
    q = np.sqrt(s * s - det + 0j)
    small = np.abs(q) < 1e-8
    q_safe = np.where(small, 1.0, q)
    ratio = np.where(small, 1.0 + q * q / 6, np.sinh(q_safe) / q_safe)
    I = np.eye(2)
    out = np.exp(s)[..., None, None] * (np.cosh(q)[..., None, None] * I
                                         + ratio[..., None, None] * (A - s[..., None, None] * I))
    return out.real


def floquet_growth(J, shift, dt=0.01):
    """Growth rate ln(largest |Floquet multiplier|) / period of dX/dt = (J(t) + S) X over one period, for every
    constant matrix S in `shift` (shape (..., 2, 2)) at once. Returns shape shift.shape[:-2]."""
    shift = np.asarray(shift, dtype=float)
    flat = shift.reshape(-1, 2, 2)
    M = np.broadcast_to(np.eye(2), flat.shape).copy()
    for Jt in J:  # exact exponential step of the fundamental matrix, all shifts at once: stable even when a large
        M = expm2(dt * (Jt + flat)) @ M  # Dv |Λ| makes dt * A big (an explicit step would blow up there)
    with np.errstate(divide='ignore'):
        rates = np.log(np.abs(np.linalg.eigvals(M)).max(axis=1)) / (len(J) * dt)
    return rates.reshape(shift.shape[:-2])


def in_step_growth(spec, params, x_name, y_name, points, diffusion, modes, T_settle=300.0, T_record=150.0, dt=0.01,
                   h=1e-6):
    """For each (x, y, u0, v0) where a lone node oscillates: settle it onto its limit cycle from (u0 + 0.01, v0), take
    one period, and check whether nodes oscillating in step stay in step on the network. Each non-uniform network
    mode Λ is linearised along the cycle, dX/dt = (J(t) + Λ diag(Du, Dv)) X, over one period (Floquet): growth =
    ln(largest |multiplier|) / period, maximised over the modes. > 0: a small difference between nodes grows, so the
    in-step oscillation breaks up into a pattern by itself; < 0: in step is stable (waves / spirals can still exist,
    but only if the start puts them there). NaN where no clean cycle is found (settled, diverged, period > T_record)."""
    shift = np.asarray(modes)[:, None, None] * np.diag([diffusion['Du'], diffusion['Dv']])  # (modes, 2, 2)
    return np.array([np.nan if J is None else floquet_growth(J, shift, dt).max()
                     for J in limit_cycle_jacobians(spec, params, x_name, y_name, points, T_settle, T_record, dt, h)])


def in_step_plane(cfg, model, diffusion, net, xs, ys, grid, names):
    """in_step_growth on every oscillatory point of the bifurcation map (grid = its regions). Returns a growth grid
    (NaN outside the oscillatory region) for the contour where in-step oscillation loses stability."""
    spec = MODELS[cfg.model]
    x_name, y_name = names
    lam = np.unique(np.round(net['eigvals'], 9))
    lam = lam[np.abs(lam) > 1e-9]
    if len(lam) > IN_STEP_MODES:  # spread over the range, always keeping the longest and the shortest wavelength
        lam = lam[np.unique(np.linspace(0, len(lam) - 1, IN_STEP_MODES).astype(int))]
    centre = [np.mean(r) for r in spec.phase_range]
    cells = [(i, j) for i in range(len(ys)) for j in range(len(xs)) if grid[i][j][1] == 'oscillatory']
    growth = in_step_growth(spec, model['params'], x_name, y_name,
                            [(xs[j], ys[i], centre[0] - 0.01, centre[1] - 0.01) for i, j in cells], diffusion, lam)
    out = np.full((len(ys), len(xs)), np.nan)
    for (i, j), rate in zip(cells, growth):
        out[i, j] = rate
    return out


def in_step_side(xs, growth):
    """'smaller' / 'larger': on which side along x the in-step oscillation is unstable (growth > 0), for the legend."""
    cols = np.nanmean(np.where(np.isfinite(growth), growth > 0, np.nan), axis=0)
    with np.errstate(all='ignore'):
        cols = np.where(np.isfinite(np.nanmax(growth, axis=0)), cols, np.nan)
    unstable_x = np.nanmean(np.where(cols > 0.5, xs, np.nan))
    stable_x = np.nanmean(np.where(cols < 0.5, xs, np.nan))
    return 'smaller' if unstable_x < stable_x else 'larger'


def motion_plane(cfg, model, diffusion, net, T, n_points=12, motion_range=None, seeds=(0,)):
    """Runs the network (your Du, Dv, start and T) on an n_points × n_points grid over MODELS[...].bifurcation_plane
    (or motion_range = ((x_lo, x_hi), (y_lo, y_hi)) inside it) and sorts each run (core.MOTION_CLASSES). Returns (x values, y values, classes, diffusion, T) for
    plot_bifurcation_plane's motion layer."""
    x_name, x_range, y_name, y_range = MODELS[cfg.model].bifurcation_plane
    if motion_range is not None:
        x_range, y_range = motion_range
    pad = lambda lo, hi: (lo + 0.03 * (hi - lo), hi - 0.03 * (hi - lo))  # keep markers off the frame
    X, Y = np.meshgrid(np.linspace(*pad(*x_range), n_points), np.linspace(*pad(*y_range), n_points))
    points = [{**model['params'], x_name: x, y_name: y} for x, y in zip(X.ravel(), Y.ravel())]
    runs = motion_grid(cfg, net, diffusion, points, T, seeds=list(seeds))[0]
    classes = [c[0] if len(set(c)) == 1 else 'mixed' for c in runs]
    return X.ravel(), Y.ravel(), classes, diffusion, T, runs


def show_bifurcation_plane(s, show_current=False, motion=False, motion_points=12, motion_range=None, motion_seeds=3,
                           in_step=True):
    """Returns ((xs, ys, grid, turing, curves, names), figure), or None if the model has no bifurcation_plane.
    grid = regions (signature, 'oscillatory' / 'divergent' / None); curves = {'saddle-node' | 'Hopf' | 'Turing':
    [segment, ...]}; turing = bool grid (stable state with a growing pattern mode, uses s.diffusion and s.net).
    show_current=True marks the run's own parameters (star) and cell 8b's sweep (dotted line).
    motion=True also runs your network (Du, Dv, start, T) at motion_points × motion_points parameter points and marks
    what it did: divergent / uniform / still pattern / in step / waves / spirals (core.MOTION_CLASSES). All points run
    together; time grows with motion_points² × T (12 × 12 on a 32 × 32 grid with T = 400: about a minute).
    motion_range = ((x_lo, x_hi), (y_lo, y_hi)) runs only that part of the map, e.g. ((-1, 1.5), (-0.6, 0.6)) to
    look closely at the oscillating wedge. motion_seeds: random starts per point (all run together, so time grows
    in proportion); points where they end differently get a '?' and are listed.
    in_step=True draws the purple dashed line where nodes oscillating in step stop staying in step on your network
    (Floquet check of every network mode on the lone node's limit cycle; ~10-30 s)."""
    try:
        plane = bifurcation_plane(s.cfg, s.model, s.diffusion, s.net)
    except ValueError as err:
        print(f"Two-parameter bifurcation map skipped: {err}")
        return None
    for region in sorted({r for row in plane[2] for r in row}, key=lambda r: (r[1] is None, r)):
        print(f"Region: {describe_signature(*region)} - {explain_signature(*region).replace(chr(10), ' ')}")
    for kind, segments in plane[4].items():
        print(f"{kind} curve: {'found' if segments else 'none in this range'}")
    growth = None
    if in_step and s.diffusion is not None:
        growth = in_step_plane(s.cfg, s.model, s.diffusion, s.net, plane[0], plane[1], plane[2], plane[5])
        if np.isfinite(growth).any():
            print(f"In-step oscillation: unstable on this network at {np.mean(growth[np.isfinite(growth)] > 0):.0%} "
                  f"of the oscillating points (largest growth {np.nanmax(growth):+.3g}, smallest {np.nanmin(growth):+.3g})")
    layer = None
    if motion:
        T = s.n_steps * s.cfg.dt
        seeds = tuple(s.cfg.seed + k for k in range(motion_seeds))
        print(f"Running the network at {motion_points}×{motion_points} parameter points × {motion_seeds} starts "
              f"(T = {T:.4g})...")
        layer = motion_plane(s.cfg, s.model, s.diffusion, s.net, T, motion_points, motion_range, seeds)
        for kind in MOTION_CLASSES:
            if kind in layer[2]:
                print(f"  {kind}: {layer[2].count(kind)} points")
        x_name, y_name = plane[5]
        for x, y, c, runs in zip(*layer[:3], layer[5]):
            if c == 'mixed':
                tally = ", ".join(f"{runs.count(k)} {k}" for k in MOTION_CLASSES if k in runs)
                print(f"    mixed at {x_name} = {x:.3g}, {y_name} = {y:.3g}: {tally}")
    return plane, plot_bifurcation_plane(s.cfg, s.model, *plane, show_current=show_current, motion=layer,
                                         in_step=growth, diffusion=s.diffusion)


def show_turing_bifurcation(s):
    """Returns (sweep, crossings, figure), or None if the model has no bifurcation parameter."""
    cfg, model = s.cfg, s.model
    try:
        name, (lo, hi) = bifurcation_parameter(MODELS[cfg.model], cfg.model)
    except ValueError as err:
        print(f"Turing bifurcation skipped: {err}")
        return None
    sweep = turing_sweep(cfg, model, s.diffusion, s.net, name, np.linspace(lo, hi, BIFURCATION_POINTS))
    crossings = turing_crossings(sweep)
    for at, kind, change in crossings:
        print(f"Diffusion on: at {name} = {at:.4g} the network {change} an unstable mode - {kind}")
    if not crossings:
        print(f"Diffusion on: no mode changes stability for {name} in [{lo:g}, {hi:g}].")
    print(f"At the current {name} = {model['params'][name]:g}: {s.prediction}")
    return sweep, crossings, plot_turing_bifurcation(cfg, model, s.diffusion, sweep, crossings, len(s.net['eigvals']))
