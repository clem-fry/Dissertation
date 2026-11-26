"""
Standalone Turing-pattern simulator.

    from turing_sim import simulate_turing

    def f(u, v, a, b): return a - u + u**2 * v
    def g(u, v, a, b): return b - u**2 * v

    t, U, V = simulate_turing(f, g, Du=0.8, Dv=32.0, params=dict(a=0.1, b=0.9),
                              grid_size=60, T=100, n_frames=50)
    # U, V: (n_frames, grid_size, grid_size), U[-1] is the final pattern

Solves, on a network of nodes laid out on a square lattice,
    du/dt = f(u, v) + Du * L u
    dv/dt = g(u, v) + Dv * L v
with forward Euler, where L = A - D is the graph Laplacian (A links nodes closer than `threshold`).
Free (no-flux) boundaries, the same as simulation.simulation_vectorised.

Only needs numpy and scipy. Factories from models.py work too: f, g = models.schnakenberg(0.1, 0.9).
"""

import numpy as np
from scipy.optimize import root
from scipy.sparse import coo_matrix, diags
from scipy.spatial import cKDTree


def lattice_laplacian(grid_size, threshold=1.1, shape=None, periodic=False):
    """Graph Laplacian L = A - D of the lattice nodes inside `shape`.

    shape: None (full square) or a shapes.py-style check(r, coords) -> bool array, with r = grid_size/2
           and coords an (N, 2) array of 1-indexed (x, y) lattice positions.
    Returns (L as a sparse matrix, mask) where mask is a (grid_size, grid_size) bool array, mask[y, x]
    True for nodes in the domain. Nodes are ordered as np.flatnonzero(mask) (x fastest).
    """
    y, x = np.divmod(np.arange(grid_size ** 2), grid_size)
    coords = np.column_stack([x + 1, y + 1])
    inside = np.ones(len(coords), bool) if shape is None else \
        np.broadcast_to(np.asarray(shape(grid_size / 2, coords), dtype=bool), (len(coords),))
    points = coords[inside].astype(float)

    tree = cKDTree(points, boxsize=grid_size if periodic else None)
    pairs = tree.query_pairs(threshold, output_type='ndarray')
    n = len(points)
    i, j = np.concatenate([pairs[:, 0], pairs[:, 1]]), np.concatenate([pairs[:, 1], pairs[:, 0]])
    A = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    L = A - diags(np.asarray(A.sum(axis=1)).ravel())
    return L.tocsr(), inside.reshape(grid_size, grid_size)


def steady_state(f, g, guess=(1.0, 1.0)):
    """Uniform steady state (u0, v0) with f = g = 0, found numerically from `guess`."""
    sol = root(lambda x: [f(*x), g(*x)], guess, method='hybr')
    if not sol.success:
        raise RuntimeError(f"No steady state found from guess {guess}: {sol.message}")
    return sol.x


def jacobian(f, g, u0, v0, h=1e-6):
    """Central-difference Jacobian [[fu, fv], [gu, gv]] at (u0, v0)."""
    hu, hv = h * max(1, abs(u0)), h * max(1, abs(v0))
    return np.array([
        [(f(u0 + hu, v0) - f(u0 - hu, v0)) / (2 * hu), (f(u0, v0 + hv) - f(u0, v0 - hv)) / (2 * hv)],
        [(g(u0 + hu, v0) - g(u0 - hu, v0)) / (2 * hu), (g(u0, v0 + hv) - g(u0, v0 - hv)) / (2 * hv)],
    ])


def stable_dt(J, Du, Dv, L, safety=0.5):
    """`safety` x the largest forward-Euler step that keeps every decaying linear mode stable."""
    lam_min = -2 * np.abs(L.diagonal()).max()  # Gershgorin bound on the most negative Laplacian eigenvalue
    Lam = np.linspace(lam_min, 0, 400)
    tr = J[0, 0] + J[1, 1] + (Du + Dv) * Lam
    det = (J[0, 0] + Du * Lam) * (J[1, 1] + Dv * Lam) - J[0, 1] * J[1, 0]
    disc = np.sqrt(tr ** 2 / 4 - det + 0j)
    mu = np.concatenate([tr / 2 + disc, tr / 2 - disc])
    decaying = mu[mu.real < 0]
    if decaying.size == 0:
        return safety * 2 / np.abs(mu).max()
    return safety * np.min(-2 * decaying.real / np.abs(decaying) ** 2)


def simulate_turing(f, g, Du, Dv, params=None, *,
                    grid_size=50, T=100.0, dt=None,
                    threshold=1.1, shape=None, periodic=False, laplacian=None,
                    initial=None, guess=(1.0, 1.0), noise=0.01, seed=0,
                    n_frames=100, limits=None, return_grid=True):
    """Simulate a two-species reaction-diffusion system and return snapshots over time.

    Parameters
    ----------
    f, g        reaction terms f(u, v, **params), g(u, v, **params), vectorised over numpy arrays.
    Du, Dv      diffusion coefficients.
    params      dict of extra keyword arguments passed to f and g (None if they take only u, v).
    grid_size   nodes per side of the square lattice.
    T, dt       total time and time step. dt=None picks half the forward-Euler stability limit
                at the steady state (printed).
    threshold   link radius in grid spacings: 1.1 -> 4 neighbours, 1.5 -> 8, 2.1 -> 12.
    shape       None or a shapes.py check(r, coords) to restrict the domain (e.g. shapes.ring_check).
    periodic    wrap the lattice into a torus (ignored if `laplacian` is given).
    laplacian   optional (N, N) Laplacian (dense or sparse) to use instead of the lattice. The output is
                then (n_frames, N) - there's no grid to put it on.
    initial     optional starting state: (u, v) arrays of shape (grid_size, grid_size) or (N,).
                None -> steady state + Gaussian noise of std `noise`.
    guess       starting point for the steady-state solver.
    seed        random seed for the noise.
    n_frames    number of snapshots, evenly spaced over [0, T] (first is the initial state, last is t = T).
    limits      optional (u_min, u_max, v_min, v_max) clipping each step.
    return_grid True -> U, V have shape (n_frames, grid_size, grid_size) with NaN outside the domain;
                False -> (n_frames, N) node vectors.

    Returns
    -------
    t : (n_frames,) snapshot times
    U, V : snapshots of u and v
    """
    params = params or {}
    fu = (lambda u, v: f(u, v, **params)) if params else f
    gv = (lambda u, v: g(u, v, **params)) if params else g

    # network
    if laplacian is not None:
        L = laplacian if hasattr(laplacian, 'tocsr') else np.asarray(laplacian, dtype=float)
        mask, return_grid = None, False
    else:
        L, mask = lattice_laplacian(grid_size, threshold, shape, periodic)
    N = L.shape[0]

    # time step
    u0, v0 = steady_state(fu, gv, guess)
    if dt is None:
        dt = float(stable_dt(jacobian(fu, gv, u0, v0), Du, Dv, L))
        print(f"dt = {dt:.3g} (half the forward-Euler stability limit)")
    n_steps = int(round(T / dt))
    save_at = set(np.round(np.linspace(0, n_steps, n_frames)).astype(int))

    # initial state
    if initial is None:
        rng = np.random.default_rng(seed)
        u = u0 + noise * rng.standard_normal(N)
        v = v0 + noise * rng.standard_normal(N)
    else:
        u, v = (np.asarray(x, dtype=float) for x in initial)
        if mask is not None and u.shape == mask.shape:
            u, v = u[mask], v[mask]
        u, v = u.ravel().copy(), v.ravel().copy()
        if u.size != N:
            raise ValueError(f"initial state has {u.size} nodes, the network has {N}.")

    # integrate
    U_log, V_log, t_log = [], [], []
    for step in range(n_steps + 1):
        if step in save_at:
            U_log.append(u.copy()); V_log.append(v.copy()); t_log.append(step * dt)
        if step == n_steps:
            break
        du = fu(u, v) + Du * (L @ u)
        dv = gv(u, v) + Dv * (L @ v)
        u += dt * du
        v += dt * dv
        if limits is not None:
            np.clip(u, limits[0], limits[1], out=u)
            np.clip(v, limits[2], limits[3], out=v)
        if step % 100 == 0 and not (np.isfinite(u).all() and np.isfinite(v).all()):
            raise RuntimeError(f"Simulation blew up at t = {step * dt:.3g} - reduce dt.")

    t, U, V = np.array(t_log), np.array(U_log), np.array(V_log)
    if return_grid:
        U, V = _to_grid(U, mask), _to_grid(V, mask)
    return t, U, V


def _to_grid(frames, mask):
    out = np.full((len(frames),) + mask.shape, np.nan)
    out[:, mask] = frames
    return out


def demo(show=True):
    """Schnakenberg spots on a 60x60 grid. Returns (t, U, V) like simulate_turing; show=True also plots them.

        from turing_sim import demo
        t, U, V = demo(show=False)   # U[k], V[k]: 60x60 matrices at time t[k]
    """
    # Schnakenberg: f = a - u + u²v, g = b - u²v
    def f(u, v, a, b): return a - u + u ** 2 * v
    def g(u, v, a, b): return b - u ** 2 * v

    # Du, Dv set the wavelength in nodes: the fastest mode has Du*Λ ≈ -0.39 (Λ ~ -(2π/wavelength)²), so
    # Du = 0.8 gives spots ~9 nodes apart. Du = 0.05 would put it at ~2 nodes - a checkerboard that looks like noise.
    t, U, V = simulate_turing(f, g, Du=0.8, Dv=32.0, params=dict(a=0.1, b=0.9),
                              grid_size=60, T=100, n_frames=6)

    if show:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(t), figsize=(3 * len(t), 3))
        for ax, ti, Ui in zip(axes, t, U):
            ax.imshow(Ui, origin='lower', cmap='RdBu_r')
            ax.set_title(f"t = {ti:.0f}")
            ax.axis('off')
        plt.tight_layout()
        plt.show()

    return t, U, V


if __name__ == '__main__':
    t, U, V = demo()