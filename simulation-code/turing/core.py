"""Old cells 1-5: steady state & Jacobian, Du/Dv design, network & linear stability, simulation, analysis."""
import numpy as np
from scipy import ndimage
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

import analysis
import models
import parameters
import simulation
from .config import MODELS


# === 1. MODEL: steady state & Jacobian

def numerical_jacobian(f, g, u0, v0, h=1e-6):
    """Central-difference Jacobian [[fu, fv], [gu, gv]] at (u0, v0)."""
    hu, hv = h * max(1, abs(u0)), h * max(1, abs(v0))
    return np.array([
        [(f(u0 + hu, v0) - f(u0 - hu, v0)) / (2 * hu), (f(u0, v0 + hv) - f(u0, v0 - hv)) / (2 * hv)],
        [(g(u0 + hu, v0) - g(u0 - hu, v0)) / (2 * hu), (g(u0, v0 + hv) - g(u0, v0 - hv)) / (2 * hv)],
    ])


def classify(J):
    tr, det = np.trace(J), np.linalg.det(J)
    if det < 0:
        return 'saddle (unstable)'
    kind = 'spiral' if tr**2 - 4*det < 0 else 'node'
    return f"stable {kind}" if tr < 0 else f"unstable {kind}"


def find_fixed_points(f, g, u_range, v_range, n_guesses=8):
    """Run the root finder from a grid of guesses and keep the distinct solutions."""
    found = []
    for u in np.linspace(*u_range, n_guesses):
        for v in np.linspace(*v_range, n_guesses):
            try:
                x = parameters.find_steady_state(f, g, (u, v))
            except RuntimeError:
                continue
            if np.isfinite(x).all() and not any(np.allclose(x, y, atol=1e-6) for y in found):
                found.append(x)
    return found


def build_model(cfg):
    """Pick the fixed point the run starts from (see ModelSpec.start) and linearise there.

    'stable': the fixed point found from spec.guess, or - if that one is unstable - the stable fixed
              point nearest to it, so models with several fixed points still work.
    'saddle': the saddle between two stable states. Its uniform mode is unstable, so the network
              splits into domains of the two states instead of forming a Turing pattern.
              Past a fold (e.g. FitzHugh-Nagumo with |a| > 0.27) only one fixed point is left: the run
              then starts there instead, as for 'stable' (or 'oscillatory' if it's an unstable spiral).
    If there is no stable fixed point at all, the run starts at the unstable one anyway (start = 'unstable'), with
    a note: the uniform mode then grows on its own, so expect oscillation or runaway rather than a Turing pattern.
    """
    spec = MODELS[cfg.model]
    kinetic_params = {**spec.params, **cfg.model_params}
    f, g = spec.factory(**kinetic_params)

    try:
        u0, v0 = parameters.find_steady_state(f, g, initial_guess=spec.guess)
    except RuntimeError:  # none near the guess (e.g. past a fold): take the nearest one anywhere in phase_range
        points = find_fixed_points(f, g, *spec.phase_range)
        if not points:
            raise ValueError(f"{cfg.model} has no fixed point in {spec.phase_range} for {kinetic_params}.") from None
        u0, v0 = min(points, key=lambda x: np.linalg.norm(x - np.array(spec.guess)))
    J = numerical_jacobian(f, g, u0, v0)
    stable_states = []
    start = spec.start

    if start == 'saddle':
        points = [(x, numerical_jacobian(f, g, *x)) for x in find_fixed_points(f, g, *spec.phase_range)]
        if len(points) == 1:  # past a fold: one state left, nothing to sit between
            (u0, v0), J = points[0]
            u0, v0 = np.round([u0, v0], 12) + 0.0  # tidy -4.9e-324 -> 0
            start = 'stable'
            kind = classify(J)
            print(f"Note: {cfg.model} is not bistable for {', '.join(f'{k} = {v:g}' for k, v in kinetic_params.items())} "
                  f"- only one fixed point, ({u0:.3g}, {v0:.3g}), {'an' if kind[0] in 'aeiou' else 'a'} {kind}. "
                  "Starting there instead of at a "
                  "saddle" + (": expect no pattern unless a mode grows (see the dispersion relation)."
                              if classify(J).startswith('stable') else '.'))

    if cfg.allow_oscillatory and start == 'stable' and classify(J) == 'unstable spiral':
        start = 'oscillatory'  # keep it: the uniform state oscillates with growing amplitude (Hopf)

    if start == 'stable' and not classify(J).startswith('stable') or start == 'saddle':
        points = [(x, numerical_jacobian(f, g, *x)) for x in find_fixed_points(f, g, *spec.phase_range)]
        stable_states = [x for x, Jx in points if classify(Jx).startswith('stable')]
        if start == 'saddle' and len(stable_states) < 2:  # nothing to sit between: start as for 'stable'
            print(f"Note: {cfg.model} is not bistable for {kinetic_params}: {len(stable_states)} stable fixed point(s) "
                  f"in {spec.phase_range}. Starting at a single fixed point instead of a saddle.")
            start = 'stable'
        candidates = [(x, Jx) for x, Jx in points
                      if classify(Jx).startswith('saddle' if start == 'saddle' else 'stable')]
        if candidates:
            (u0, v0), J = min(candidates, key=lambda c: np.linalg.norm(c[0] - np.array(spec.guess)))
        else:  # carry on from the unstable fixed point: the uniform state itself grows away from it
            start = 'unstable'
            print(f"Note: {cfg.model} has no stable fixed point in {spec.phase_range} - starting at "
                  f"({u0:.3g}, {v0:.3g}), {'an' if classify(J)[0] in 'aeiou' else 'a'} {classify(J)}. The uniform mode "
                  "grows on its own, so expect the network to oscillate or run away rather than form a Turing pattern.")

    return {'name': cfg.model, 'params': kinetic_params, 'f': f, 'g': g,
            'steady_state': np.array([u0, v0]), 'J': J, 'kind': classify(J),
            'start': start, 'stable_states': stable_states}


# === 2. DIFFUSION PARAMETERS

def design_diffusion(cfg, model):
    """Solve for sigma = Dv/Du and Du so that mode Λ_m grows at rate λ_m (unless Du, Dv are given)."""
    J = model['J']
    designed = cfg.Du is None or cfg.Dv is None
    spec = MODELS[cfg.model]

    if model['start'] == 'saddle':  # not a Turing instability: no target to design for
        if designed:
            cfg.Du, cfg.Dv = spec.diffusion
        return {'Du': cfg.Du, 'Dv': cfg.Dv, 'sigma': cfg.Dv / cfg.Du, 'critical_sigma': np.nan,
                'designed': False}

    critical_sigma = float(np.real(parameters.critical_ratio(J)))

    if designed and spec.diffusion is not None:
        cfg.Du, cfg.Dv = spec.diffusion
        designed = False
    elif designed:
        try:
            sigma = float(np.real(parameters.find_sigma_for_growth(J, cfg.target_growth)))
        except ValueError:
            max_growth = np.real(parameters.peak_lambda(J, 300))
            raise ValueError(f"target_growth = {cfg.target_growth} is not reachable for {cfg.model}; "
                             f"choose something below ~{max_growth:.3g}.") from None
        cfg.Du = float(np.real(parameters.epsilon_for_eigenvalue(J, cfg.target_mode, sigma)))
        cfg.Dv = sigma * cfg.Du

    sigma = cfg.Dv / cfg.Du
    if J[0, 0] <= 0:
        print(f"Note: fu = {J[0, 0]:.3g} <= 0, so {cfg.model} has no Turing instability at this state - "
              "any pattern comes from the nonlinear dynamics (e.g. a seeded start).")
    elif not parameters.turing_check(J, sigma)[1] and model['start'] not in ('oscillatory', 'unstable'):
        # (oscillatory / unstable: the uniform mode grows anyway)
        print(f"WARNING: σ = Dv/Du = {sigma:.2f} is below the critical ratio {critical_sigma:.2f}; "
              "no mode is unstable, so expect no pattern.")

    return {'Du': cfg.Du, 'Dv': cfg.Dv, 'sigma': sigma, 'critical_sigma': critical_sigma, 'designed': designed}


# === 3. NETWORK & LINEAR STABILITY

def seed_background(model):
    """(background, patch) states for a seeded start: bistable -> low and high stable states,
    otherwise the steady state and MODELS[...].seed_patch (None -> raise u by the seed amplitude)."""
    if model['start'] == 'saddle':
        low, high = sorted(model['stable_states'], key=lambda x: x[0])
        return np.array(low), np.array(high)
    patch = MODELS[model['name']].seed_patch
    return model['steady_state'], None if patch is None else np.array(patch, dtype=float)


def initial_state(cfg, model):
    """Steady state plus noise - same noise as models.initial_fill(pert=True) in the other scripts, but seeded.
    With cfg.start_seed: no noise, just a disc of raised u in the mixddle of the domain."""
    if cfg.start_seed is not None:
        radius, amplitude, *seed_shape = cfg.start_seed
        background, patch = seed_background(model)
        if amplitude is not None or patch is None:
            amplitude = 0.5 * max(abs(background[0]), 1) if amplitude is None else amplitude
            patch = background + np.array([amplitude, 0.0])
        index = np.arange(cfg.grid_size ** 2)  # same ordering as simulation.shape_nodes: x fastest
        cx, cy = cfg.seed_centre or ((cfg.grid_size + 1) / 2,) * 2
        x, y = index % cfg.grid_size + 1 - cx, index // cfg.grid_size + 1 - cy
        if seed_shape:  # a shapes.py check(r, coords), which draws its shape in [1, 2r]: shift it to the centre
            inside = np.asarray(seed_shape[0](radius, np.column_stack([x + radius, y + radius])), dtype=bool)
        else:
            inside = np.hypot(x, y) < radius
        state = np.tile(background + np.array([cfg.start_offset, 0.0]), (cfg.grid_size ** 2, 1))
        state[inside] = patch
        return state

    np.random.seed(cfg.seed)
    start = model['steady_state'] + np.array([cfg.start_offset, 0.0])
    return start + cfg.initial_noise * models.initial_fill(cfg.grid_size, fill=0, pert=True)


def build_network(cfg, model):
    """Node positions, initial state, Laplacian and its eigen-decomposition."""
    initial = initial_state(cfg, model)
    # shape_nodes reads one initial row per node *inside* the shape, so drop the rows outside it
    index = np.arange(cfg.grid_size ** 2)
    inside = cfg.shape(cfg.grid_size / 2, np.column_stack([index % cfg.grid_size + 1, index // cfg.grid_size + 1]))
    initial = initial[np.broadcast_to(np.asarray(inside, dtype=bool), index.shape)]

    A, D, nodes = simulation.generate_nodes(threshold=cfg.threshold, shape=cfg.shape,
                                            grid_size=cfg.grid_size, initial_conditions=initial)
    A = chain_links(cfg, A, nodes)
    A, nodes = add_irregularities(cfg, A, nodes)
    D = np.diag(A.sum(axis=0))
    eigvals, eigvecs = np.linalg.eigh(A - D)  # ascending: most negative (shortest wavelength) first

    return {'initial': np.array([(node.u, node.v) for node in nodes]),
            'xy': np.array([(node.x, node.y) for node in nodes], dtype=int),  # lattice cell, for plotting
            'network': (A, D, nodes),
            'eigvals': eigvals, 'eigvecs': eigvecs,
            'mean_degree': np.diag(D).mean(),
            'n_components': connected_components(A, directed=False)[0],
            'isolated': int((np.diag(D) == 0).sum())}


def chain_type(cfg):
    """'closed' / 'open' for one-robot-wide shapes (see chain_links), None for ordinary lattice shapes."""
    return getattr(cfg.shape, 'chain', None) or getattr(getattr(cfg.shape, 'func', None), 'chain', None)  # func: partial


def chain_links(cfg, A, nodes, chain=None):
    """Shapes marked chain = 'closed' / 'open' (shapes.ring_line_check, shapes.horseshoe_line_check) are a single
    line of robots, treated as evenly spaced: each links to the robots within cfg.threshold steps along the line
    (1.1-1.9 -> 1 each side, 2.1 -> 2, 3.1 -> 3), instead of by distance on the lattice (whose stair-step
    corners would give uneven links). chain overrides the shape's own type (cell 15b reopens a cut ring)."""
    chain = chain or chain_type(cfg)
    if chain is None:
        return A
    xy = np.array([(node.x, node.y) for node in nodes], dtype=float) - (cfg.grid_size + 1) / 2
    order = np.argsort(np.arctan2(xy[:, 0], -xy[:, 1]) % (2 * np.pi))  # round the circle, starting at the bottom
    n, reach = len(order), max(1, int(cfg.threshold))
    A = np.zeros_like(A)
    for step in range(1, min(reach, n // 2 if chain == 'closed' else n - 1) + 1):
        ends = n if chain == 'closed' else n - step
        for k in range(ends):
            i, j = order[k], order[(k + step) % n]
            A[i, j] = A[j, i] = 1
    return A


def add_irregularities(cfg, A, nodes):
    """Jitter positions (and reconnect within cfg.threshold), remove nodes, drop links. Plots keep the lattice cells."""
    rng = np.random.default_rng(cfg.network_seed)
    if cfg.position_jitter > 0:
        xy = np.array([(node.x, node.y) for node in nodes], dtype=float)
        xy += rng.normal(scale=cfg.position_jitter, size=xy.shape)
        A = (cdist(xy, xy) < cfg.threshold).astype(float)
        np.fill_diagonal(A, 0)
    if cfg.missing_nodes > 0:
        keep = rng.random(len(nodes)) >= cfg.missing_nodes
        A, nodes = A[np.ix_(keep, keep)], [node for node, k in zip(nodes, keep) if k]
    if cfg.edge_dropout > 0:
        i, j = np.triu_indices_from(A, k=1)
        drop = (A[i, j] > 0) & (rng.random(len(i)) < cfg.edge_dropout)
        A[i[drop], j[drop]] = A[j[drop], i[drop]] = 0
    return A, nodes


def growth_rates(model, diffusion, Lambda):
    """Leading growth rate Re(λ) of each Laplacian mode Λ, from analysis.growth_rate."""
    (fu, fv), (gu, gv) = model['J']
    params = (fu, fv, 0, gu, gv, 0, diffusion['Du'], diffusion['Dv'])  # (a, b, c, d, e, w, Du, Dv) layout
    return analysis.growth_rate(params, np.atleast_1d(Lambda)).real


def mode_eigenvalues(J, Du, Dv, Lambda):
    """Both eigenvalues (leading first) of J + Λ diag(Du, Dv). J may be stacked (..., 2, 2) and broadcasts with Λ."""
    J = np.asarray(J)
    tr = J[..., 0, 0] + J[..., 1, 1] + (Du + Dv) * Lambda
    det = (J[..., 0, 0] + Du * Lambda) * (J[..., 1, 1] + Dv * Lambda) - J[..., 0, 1] * J[..., 1, 0]
    root = np.sqrt(tr ** 2 / 4 - det + 0j)
    return tr / 2 + root, tr / 2 - root


def predict_behaviour(eigvals, leading, tol=1e-9):
    """What linear theory says the network will do, from the leading eigenvalue of each mode."""
    unstable = leading.real > tol
    if not unstable.any():
        return 'no pattern (returns to uniform)'
    uniform = unstable & (np.abs(eigvals) < tol)
    oscillating = unstable & (np.abs(leading.imag) > tol)
    stationary = unstable & ~oscillating
    if uniform.any() and not oscillating[uniform].any():
        return 'saddle: nodes fall to either stable state -> domains and fronts (not Turing)'
    if oscillating.any() and stationary.any():
        fast_osc, fast_stat = leading.real[oscillating].max(), leading.real[stationary].max()
        winner = 'stationary pattern likely wins' if fast_stat > fast_osc else 'oscillation likely wins'
        return (f"Turing-Hopf: stationary (λ = {fast_stat:.2g}) and oscillatory (λ = {fast_osc:.2g}) "
                f"modes both grow - {winner}")
    if oscillating.any():
        return 'Hopf: whole domain oscillates (waves, from a noisy start)' if uniform.any() \
            else 'wave instability (oscillating pattern)'
    return 'stationary Turing pattern'


def check_timestep(cfg, model, diffusion, net, label=''):
    """Forward Euler needs |1 + dt·μ| < 1 for every decaying mode μ of J + Λ diag(Du, Dv), and dt·|μ| small for
    the growing ones (no step keeps those bounded, but too big a step distorts the growth and the oscillation it
    grows into; 0.05 -> ~125 steps per period). With cfg.auto_dt, sets cfg.dt to half that limit, and prints it."""
    mu = np.concatenate(mode_eigenvalues(model['J'], diffusion['Du'], diffusion['Dv'], net['eigvals']))
    decaying, growing = mu[mu.real < 0], mu[mu.real >= 0]
    limits = []
    if decaying.size:
        limits.append(np.min(-2 * decaying.real / np.abs(decaying) ** 2))
    if growing.size and np.abs(growing).max() > 0:
        limits.append(0.1 / np.abs(growing).max())  # halved below -> 0.05
    dt_max = min(limits) if limits else 1.0
    if cfg.auto_dt:
        cfg.dt = 0.5 * float(dt_max)
        print(f"dt = auto{label}: {cfg.dt:.3g}  (half the step limit {dt_max:.3g})")
    elif cfg.dt > dt_max:
        print(f"WARNING: dt = {cfg.dt} is too big for forward Euler here; use dt < {dt_max:.2e}.")


# === 4. SIMULATE (vectorised)

def run(cfg, model, diffusion, net, n_steps):
    """Simulate from net['initial'] (one (u, v) row per node, or per grid point as initial_state gives it)."""
    import copy
    A, D, nodes = net['network']
    initial = np.asarray(net['initial'], dtype=float)
    if len(initial) != len(nodes) and len(initial) == cfg.grid_size ** 2:  # whole grid -> the nodes the network kept
        initial = initial[(net['xy'][:, 1] - 1) * cfg.grid_size + net['xy'][:, 0] - 1]
    # simulation_vectorised starts from node.u, node.v: give it copies holding this start, leaving net's nodes alone
    nodes = [copy.copy(node) for node in nodes]
    for node, (u, v) in zip(nodes, initial):
        node.u, node.v = u, v
    out = simulation.simulation_vectorised(
        model['f'], model['g'], diffusion['Du'], diffusion['Dv'],
        grid_size=cfg.grid_size, n=n_steps, dt=cfg.dt,
        limits=cfg.limits, show=False, network=(A, D, nodes))

    if len(out) == 2:  # simulation_vectorised returns only (u, v) on blow-up
        raise RuntimeError("Simulation blew up - reduce dt (see any timestep warning above).")

    u, v, (u_log, v_log) = out
    return {'u': u.copy(), 'v': v.copy(), 'u_log': u_log, 'v_log': v_log,
            't': np.arange(1, n_steps + 1) * cfg.dt}


# === 5. ANALYSE

def to_grid(values, xy, grid_size):
    """Place node values on an image (NaN where there is no node, e.g. outside a circle)."""
    grid = np.full((grid_size, grid_size), np.nan)
    grid[xy[:, 1] - 1, xy[:, 0] - 1] = values
    return grid


def graph_fourier_power(u, eigvecs):
    """Fraction of the pattern's power in each Laplacian eigenmode (uniform mode removed)."""
    power = (eigvecs.T @ (u - u.mean())) ** 2
    return power / power.sum()


def linear_phase(amplitude):
    """Indices where the amplitude grows exponentially: after the initial decay, before 10% of its max."""
    end = np.argmax(amplitude > 0.1 * amplitude.max())
    start = np.argmin(amplitude[:end]) if end > 0 else 0
    return slice(start, end) if end - start > 2 else None


def rate_of_change(sim, n_points=100):
    """RMS |du/dt| across nodes, from differences over ~1% of the run (smooths float32 log noise)."""
    stride = max(len(sim['t']) // n_points, 1)
    idx = np.arange(0, len(sim['t']), stride)
    rate = np.linalg.norm(np.diff(sim['u_log'][:, idx], axis=1), axis=0) / np.sqrt(len(sim['u']))
    return sim['t'][idx[1:]], rate / (sim['t'][stride] - sim['t'][0])


def pattern_shape(u_grid, u0, spot_roundness=0.6, stripe_roundness=0.4):
    """Spots vs stripes, from the blobs of the minority phase after thresholding at u0.

    roundness = 16·area / perimeter² per blob (area-weighted mean over blobs):
    1 for a square, ~0.8 for a pixelated disc, ~4·width/length for a stripe, lower for labyrinths.
    Calibrated on a 30×30 grid: labyrinths (BVAM C = 0, linear model) ~0.3, mixed (BVAM C = 0.5-1) ~0.45-0.55,
    spots (BVAM C >= 1.5) ~0.65, Schnakenberg spots ~0.8. Small, pixelated spots score lower.
    """
    valid = np.isfinite(u_grid)
    above = (u_grid > u0) & valid
    fraction_above = above.sum() / valid.sum()
    if not 0.01 < fraction_above < 0.99:  # pattern sits on one side of u0 (e.g. Gray-Scott, u >= 0): use mid-range
        above = (u_grid > (np.nanmin(u_grid) + np.nanmax(u_grid)) / 2) & valid
        fraction_above = above.sum() / valid.sum()
    minority_above = fraction_above <= 0.5
    phase = above if minority_above else (~above & valid)

    labels, n_blobs = ndimage.label(phase)
    roundness, areas = [], []
    for k in range(1, n_blobs + 1):
        blob = np.pad(labels == k, 1).astype(int)
        area = blob.sum()
        if area < 3:
            continue
        perimeter = np.abs(np.diff(blob, axis=0)).sum() + np.abs(np.diff(blob, axis=1)).sum()
        roundness.append(16 * area / perimeter ** 2)
        areas.append(area)
    mean_roundness = np.average(roundness, weights=areas) if roundness else np.nan

    if not np.isfinite(mean_roundness):
        kind = 'none'
    elif mean_roundness >= spot_roundness:
        kind = 'spots' if minority_above else 'holes (inverse spots)'
    elif mean_roundness <= stripe_roundness:
        kind = 'stripes / labyrinth'
    else:
        kind = 'mixed spots & stripes'

    return {'type': kind, 'roundness': mean_roundness, 'n_blobs': len(areas),
            'minority_fraction': min(fraction_above, 1 - fraction_above)}


def observe_behaviour(model, amplitude, relative_rate, growth_scale):
    """Label the final state: uniform, settled pattern, or still changing."""
    if amplitude[-1] < 1e-3 * max(abs(model['steady_state'][0]), 1):
        return 'uniform (no pattern)'
    if relative_rate < 0.01 * growth_scale:
        return 'stationary pattern'
    return 'still changing (oscillating, drifting or not yet settled)'


def analyse(cfg, model, net, sim, growth):
    eigvals = net['eigvals']
    power = graph_fourier_power(sim['u'], net['eigvecs'])

    amplitude = sim['u_log'].std(axis=0)
    window = linear_phase(amplitude)
    measured_growth = (np.polyfit(sim['t'][window], np.log(amplitude[window]), 1)[0]
                       if window is not None else np.nan)

    # late-time |du/dt| relative to the pattern amplitude: ~0 once the pattern has settled
    rate_t, rate = rate_of_change(sim)
    relative_rate = rate[-1] / max(amplitude[-1], 1e-12)

    res = {
        'rate_t': rate_t,
        'rate': rate,
        'relative_rate': relative_rate,
        'observed': observe_behaviour(model, amplitude, relative_rate, max(abs(growth.max()), 1e-3)),
        'power': power,
        'amplitude': amplitude,
        'window': window,
        'predicted_mode': eigvals[np.argmax(growth)],
        'predicted_growth': growth.max(),
        'measured_mode': eigvals[np.argmax(power)],
        'measured_growth': measured_growth,
        'unstable_modes': int((growth > 0).sum()),
        'spectral_centroid': np.sum(eigvals * power),
        'contrast': np.ptp(sim['u']) / max(abs(model['steady_state'][0]), 1),
        'u_grid': to_grid(sim['u'], net['xy'], cfg.grid_size),
    }
    res['shape'] = (pattern_shape(res['u_grid'], model['steady_state'][0])
                    if res['observed'] != 'uniform (no pattern)' else
                    {'type': 'none', 'roundness': np.nan, 'n_blobs': 0, 'minority_fraction': 0})
    if np.isfinite(res['u_grid']).all():  # DCT wavelength only makes sense on a full square
        res['dct_wavelength'] = analysis.strongest_wavelength(res['u_grid'])
    return res


def wavelength(Lambda):
    return 2 * np.pi / np.sqrt(-Lambda) if Lambda < -1e-9 else np.inf  # uniform mode is ~-1e-16, not exactly 0


# === MOTION: what a run ends up doing (behaviour map for non-seeded models, motion layer on the bifurcation map)

MOTION_CLASSES = {'divergent': dict(color='#555555', marker='x', label='divergent: blows up'),
                  'uniform': dict(color='#b0b0aa', marker='.', label='uniform: settles to one state everywhere'),
                  'still pattern': dict(color='#d6457a', marker='s', label='still pattern: different, but fixed'),
                  'growing pattern': dict(color='#f2a7c6', marker='D',
                                          label='growing pattern: still, but the differences are still growing\n'
                                                '(not settled - may run away later)'),
                  'in step': dict(color='#2a78d6', marker='o', label='in step: the whole network oscillates as one'),
                  'waves': dict(color='#1baf7a', marker='>', label='waves: a moving pattern, no spiral centres'),
                  'spirals': dict(color='#8b5fbf', marker='*', label='spirals: moving, with rotating centres'),
                  'mixed': dict(color='k', marker='$?$', label='mixed: different random starts end differently')}


def phase_singularities(cfg, net, u, v, u_mid, v_mid):
    """Spiral centres in one snapshot: grid squares around which the phase atan2(v - v_mid, u - u_mid) turns by a
    full 2π. Squares touching a missing node (NaN) don't count."""
    theta = np.arctan2(to_grid(v, net['xy'], cfg.grid_size) - v_mid, to_grid(u, net['xy'], cfg.grid_size) - u_mid)
    step = lambda a, b: np.angle(np.exp(1j * (b - a)))
    winding = (step(theta[:-1, :-1], theta[:-1, 1:]) + step(theta[:-1, 1:], theta[1:, 1:])
               + step(theta[1:, 1:], theta[1:, :-1]) + step(theta[1:, :-1], theta[:-1, :-1]))
    return int(np.nansum(np.abs(np.round(winding / (2 * np.pi)))))


STILL_DRIFT = 0.03  # a still state whose node differences change by more than 3% over the late part isn't settled


def classify_motion(in_time, in_space, size, snapshots, mid, cfg, net, limit=1e3):
    """One of MOTION_CLASSES from the late part of a run: in_time = median over nodes of how much each node still
    changes (std over time); in_space = mean over time of how different the nodes are (std over nodes); size = the
    largest |u|, |v| reached; snapshots = a few late (u, v) states; mid = mean (u, v) over the late part.
    Blown up -> divergent; nodes not changing -> uniform / still pattern; changing but all alike -> in step;
    otherwise a moving pattern: spirals if the snapshots have phase singularities (rotating centres), else waves.
    A still state is only a 'still pattern' if the differences between nodes have stopped changing over the late
    part: shrinking by more than `drift` -> 'uniform' (the start's noise is still dying away, slowly, near a
    threshold); growing by more than `drift` -> 'growing pattern' (an instability that hasn't settled)."""
    if not np.isfinite(size) or size > limit:
        return 'divergent'
    tol = 1e-3 * max(size, 1)
    if in_time < tol or in_time < 0.05 * in_space:
        if in_space < tol:
            return 'uniform'
        first, last = np.nanstd(snapshots[0][0]), np.nanstd(snapshots[-1][0])
        if last < (1 - STILL_DRIFT) * first:
            return 'uniform'
        if last > (1 + STILL_DRIFT) * first:
            return 'growing pattern'
        return 'still pattern'
    if in_space < 0.1 * in_time:
        return 'in step'
    count = np.median([phase_singularities(cfg, net, u, v, *mid) for u, v in snapshots])
    return 'spirals' if count >= 1 else 'waves'


def motion_grid(cfg, net, diffusion, points, T, late=0.3, limit=1e3, n_snapshots=5, seeds=None):
    """Run the network at every parameter set in `points` (a list of model_params dicts) together - one array, one
    sparse product per step for all of them - with fixed Du, Dv (diffusion) and cfg's start (noise or seed), and sort
    each into MOTION_CLASSES (classify_motion) from the last `late` fraction of the run. Returns (classes, final u per
    point). A class is None where there is no fixed point to start from. Same forward Euler step and ±65504 clip as
    simulation_vectorised. dt is the main run's (cfg.dt), capped at half the diffusion step limit and at 0.05 - not
    each point's own auto dt, which linearises at the (often unstable) start and can ask for steps 1000x smaller than
    the run needs once it has left it. seeds: a list of noise seeds - each point is then run once per seed (all in
    the same batch) and classes / finals hold one entry per seed. Prints nothing."""
    if seeds is not None:
        pairs = [(i, k) for i in range(len(points)) for k in seeds]
        flat, flat_finals = motion_grid(cfg, net, diffusion, [{**points[i], '__seed__': k} for i, k in pairs], T,
                                        late, limit, n_snapshots)
        classes, finals = [[] for _ in points], [[] for _ in points]
        for (i, _), c, u in zip(pairs, flat, flat_finals):
            classes[i].append(c)
            finals[i].append(u)
        return classes, finals
    import contextlib
    import io
    from dataclasses import replace
    from scipy.sparse import csr_matrix
    A, D, _ = net['network']
    L = csr_matrix(A - D)
    keep = (net['xy'][:, 1] - 1) * cfg.grid_size + net['xy'][:, 0] - 1  # grid index of each node
    starts, kinetics, ok = [], [], []
    with contextlib.redirect_stdout(io.StringIO()):
        for params in points:
            params = dict(params)
            seed = params.pop('__seed__', cfg.seed)
            cfg_p = replace(cfg, model_params=params, seed=seed)
            try:
                model_p = build_model(cfg_p)
            except ValueError:
                ok.append(False)
                continue
            starts.append(initial_state(cfg_p, model_p)[keep])
            kinetics.append({**MODELS[cfg.model].params, **params})  # (seed already popped)
            ok.append(True)
    classes, finals = [None] * len(points), [None] * len(points)
    if not starts:
        return classes, finals
    diffusion_limit = 2 / (max(diffusion['Du'], diffusion['Dv'], 1e-12) * np.abs(net['eigvals']).max())
    dt = min(cfg.dt, 0.5 * diffusion_limit, 0.05)
    names = kinetics[0].keys()
    f, g = MODELS[cfg.model].factory(**{k: np.array([p[k] for p in kinetics], dtype=float)[:, None] for k in names})
    state = np.array(starts, dtype=float)              # (points, nodes, 2)
    U, V = state[..., 0].copy(), state[..., 1].copy()  # (points, nodes)
    clip = (-65504, 65504, -65504, 65504) if cfg.limits is None else cfg.limits
    n = int(round(T / dt))
    first = int((1 - late) * n)
    shots = set(np.linspace(first, n - 1, n_snapshots).astype(int))
    total, total_sq = np.zeros_like(U), np.zeros_like(U)
    spread, size = np.zeros(len(U)), np.zeros(len(U))
    mid = np.zeros((len(U), 2))
    snapshots = []
    with np.errstate(all='ignore'):
        for step in range(n):
            LU, LV = (L @ U.T).T, (L @ V.T).T
            dU = f(U, V) + diffusion['Du'] * LU
            dV = g(U, V) + diffusion['Dv'] * LV
            U += np.real(dU) * dt
            V += np.real(dV) * dt
            np.clip(U, clip[0], clip[1], out=U)
            np.clip(V, clip[2], clip[3], out=V)
            if step >= first:
                total += U
                total_sq += U ** 2
                spread += U.std(axis=1)
                size = np.maximum(size, np.maximum(np.abs(U).max(axis=1), np.abs(V).max(axis=1)))
                mid += np.column_stack([U.mean(axis=1), V.mean(axis=1)])
                if step in shots:
                    snapshots.append((U.copy(), V.copy()))
    m = n - first
    in_time = np.median(np.sqrt(np.maximum(total_sq / m - (total / m) ** 2, 0)), axis=1)
    in_space, mid = spread / m, mid / m
    size[~(np.isfinite(U).all(axis=1) & np.isfinite(V).all(axis=1))] = np.inf
    k = 0
    for i, good in enumerate(ok):
        if good:
            classes[i] = classify_motion(in_time[k], in_space[k], size[k],
                                         [(u[k], v[k]) for u, v in snapshots], mid[k], cfg, net, limit)
            finals[i] = U[k].copy()
            k += 1
    return classes, finals
