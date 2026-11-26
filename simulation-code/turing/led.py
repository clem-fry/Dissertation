"""Send a run to the 64x32 LED board (sender.py). Default: the main run, u on the left half and v on the right, the
same frames as the animation (cfg.n_frames over cfg.animation_window). full_board=True: a separate run on a 64 x 32
rectangle of nodes, one per LED, showing u only."""
import time
from dataclasses import replace

import numpy as np

from .animate import frame_indices, node_experience
from .core import seed_background, to_grid

BOARD = (64, 32)  # LED columns, rows


def board_laplacian(threshold, W, H):
    """Node positions (x, y; x fastest, y = 1 at the bottom) and the sparse graph Laplacian L = A - D of a W x H
    rectangle, linking every pair closer than `threshold`, as simulation.Node does (1.1 -> 4 neighbours, 1.5 -> 8)."""
    from scipy.sparse import coo_matrix, diags
    x, y = np.meshgrid(np.arange(1, W + 1), np.arange(1, H + 1))
    x, y = x.ravel(), y.ravel()
    n, reach = len(x), int(np.ceil(threshold))
    rows, cols = [], []
    for dx in range(-reach, reach + 1):
        for dy in range(-reach, reach + 1):
            if (dx or dy) and np.hypot(dx, dy) < threshold:
                k = np.where((x + dx >= 1) & (x + dx <= W) & (y + dy >= 1) & (y + dy <= H))[0]
                rows.append(k)
                cols.append(k + dx + dy * W)
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    A = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
    return x, y, (A - diags(np.asarray(A.sum(axis=1)).ravel())).tocsr()


def board_run(s, cycles=None, frames_per_cycle=20):
    """Run s's model, Du, Dv, link radius (cfg.threshold), start, T and dt on a 64 x 32 rectangle of nodes - one per
    LED - and return (u frames as (rows, columns) arrays, top row first, times). Frames: cfg.n_frames over
    cfg.animation_window (cfg.frame_spacing), or with cycles the last `cycles` periods at frames_per_cycle each.
    cfg.shape, missing nodes and the other irregularities are ignored: the board is always a full rectangle."""
    cfg, model, diffusion = s.cfg, s.model, s.diffusion
    W, H = BOARD
    x, y, L = board_laplacian(cfg.threshold, W, H)
    n = len(x)
    # start: the same rule as core.initial_state, on the rectangle
    if cfg.start_seed is not None:
        radius, amplitude, *seed_shape = cfg.start_seed
        background, patch = seed_background(model)
        if amplitude is not None or patch is None:
            amplitude = 0.5 * max(abs(background[0]), 1) if amplitude is None else amplitude
            patch = background + np.array([amplitude, 0.0])
        cx, cy = cfg.seed_centre or ((W + 1) / 2, (H + 1) / 2)
        if seed_shape:
            inside = np.asarray(seed_shape[0](radius, np.column_stack([x - cx + radius, y - cy + radius])), bool)
        else:
            inside = np.hypot(x - cx, y - cy) < radius
        state = np.tile(background + np.array([cfg.start_offset, 0.0]), (n, 1))
        state[inside] = patch
    else:
        rng = np.random.default_rng(cfg.seed)
        state = model['steady_state'] + np.array([cfg.start_offset, 0.0]) + cfg.initial_noise * rng.normal(size=(n, 2))
    u, v = state[:, 0].astype(float), state[:, 1].astype(float)
    dt, n_steps = cfg.dt, s.n_steps
    t = np.arange(1, n_steps + 1) * dt
    lo_u, hi_u, lo_v, hi_v = (-65504, 65504, -65504, 65504) if cfg.limits is None else cfg.limits
    f, g, Du, Dv = model['f'], model['g'], diffusion['Du'], diffusion['Dv']

    def step(u, v):
        du, dv = f(u, v) + Du * (L @ u), g(u, v) + Dv * (L @ v)
        return np.clip(u + dt * np.real(du), lo_u, hi_u), np.clip(v + dt * np.real(dv), lo_v, hi_v)

    if cycles is not None:  # period from the middle LED's u over the second half of a first pass
        trace = np.empty(n_steps)
        centre = (H // 2) * W + W // 2
        uu, vv = u.copy(), v.copy()
        with np.errstate(all='ignore'):
            for k in range(n_steps):
                uu, vv = step(uu, vv)
                trace[k] = uu[centre]
        late = trace[n_steps // 2:]
        mid = (late.max() + late.min()) / 2
        up = np.where((late[:-1] < mid) & (late[1:] >= mid))[0]
        period = np.diff(up).mean() * dt if len(up) >= 3 and np.ptp(late) > 1e-6 else np.nan
        if np.isfinite(period):
            cfg = replace(cfg, animation_window=(t[-1] - cycles * period, t[-1]), frame_spacing='even',
                          n_frames=int(round(cycles * frames_per_cycle)))
            print(f"LED board: period {period:.3g}, showing the last {cycles:g} cycles at {frames_per_cycle} "
                  "frames per cycle")
        else:
            print("LED board: no regular oscillation found, so cycles is ignored - using cfg.n_frames over the run")
    frames = set(frame_indices(cfg, t)[0].tolist())
    images, times = [], []
    with np.errstate(all='ignore'):
        for k in range(n_steps):
            u, v = step(u, v)
            if k in frames:
                images.append(np.flipud(u.reshape(H, W)))  # top row first, as the panel draws it
                times.append(t[k])
    return images, np.array(times)


def show_on_led(s, delay=None, loops=1, brightness=None, cycles=None, frames_per_cycle=20, full_board=False):
    """Play the animation on the LED board. delay: seconds per frame (None -> 1 / cfg.animation_fps).
    loops: times to play it through. brightness: 0-1 (None -> sender.BRIGHTNESS); low values lose shades, as the
    panel only has 16 levels per colour. cycles: for oscillating patterns, show only the last `cycles` periods at
    `frames_per_cycle` frames each (instead of cfg.n_frames over the whole run, which jumps between extremes); the
    period is measured from the run. full_board=True: instead of the main run, run the same model, Du, Dv, start, T
    and dt on a 64 x 32 rectangle of nodes (one per LED; cfg.shape and grid_size are ignored) and show u only.
    If the board isn't plugged in, prints a note and carries on. Returns the frames (PIL images)."""
    import serial
    import sender

    if full_board:
        fields, times = board_run(s, cycles, frames_per_cycle)
        stack = np.array(fields)
        u_range = (np.nanmin(stack), np.nanmax(stack))
        u_range = u_range if u_range[1] > u_range[0] else (u_range[0] - 1e-9, u_range[0] + 1e-9)
        print(f"LED board: 64 × 32 run, {len(fields)} frames from t = {times[0]:.4g} to {times[-1]:.4g}, "
              f"u from {u_range[0]:.3g} to {u_range[1]:.3g}")
        return play(s.cfg, [sender.make_u_frame(u, u_range, brightness) for u in fields], delay, loops)
    s = s.simulated()
    cfg, net, sim = s.cfg, s.net, s.sim
    if cycles is not None:
        period = node_experience(cfg, net, sim)['rhythm']
        if np.isfinite(period):
            window = cycles * period
            cfg = replace(cfg, animation_window=(sim['t'][-1] - window, sim['t'][-1]), frame_spacing='even',
                          n_frames=int(round(cycles * frames_per_cycle)))
            print(f"LED board: period {period:.3g}, showing the last {cycles:g} cycles ({window:.3g} time units) "
                  f"at {frames_per_cycle} frames per cycle")
        else:
            print("LED board: no regular oscillation found, so cycles is ignored - using cfg.n_frames over the run")
    frames = frame_indices(cfg, sim['t'])[0]  # otherwise the same frames as the animation (cfg.frame_spacing etc.)

    U, V = sim['u_log'][:, frames].astype(float), sim['v_log'][:, frames].astype(float)
    u_range = (np.nanmin(U), np.nanmax(U))  # one scale for the whole run, so a shade means the same level throughout
    v_range = (np.nanmin(V), np.nanmax(V))
    u_range = u_range if u_range[1] > u_range[0] else (u_range[0] - 1e-9, u_range[0] + 1e-9)
    v_range = v_range if v_range[1] > v_range[0] else (v_range[0] - 1e-9, v_range[0] + 1e-9)
    # flip rows: the animation draws row 0 at the bottom, the panel at the top
    images = [sender.make_frame(np.flipud(to_grid(U[:, k], net['xy'], cfg.grid_size)),
                                np.flipud(to_grid(V[:, k], net['xy'], cfg.grid_size)), u_range, v_range, brightness)
              for k in range(len(frames))]

    return play(cfg, images, delay, loops)


def play(cfg, images, delay=None, loops=1):
    """Send the images to the board, delay seconds each (None -> 1 / cfg.animation_fps)."""
    import serial
    import sender
    try:
        port_name = sender.find_data_port()
    except RuntimeError as err:
        print(f"LED board: not sent ({err})")
        return images
    delay = 1 / cfg.animation_fps if delay is None else delay
    print(f"LED board: sending {len(images)} frames × {loops} to {port_name}, {delay:.3g} s each")
    with serial.Serial(port_name, timeout=3) as port:
        port.reset_input_buffer()
        for _ in range(loops):
            for image in images:
                sender.send_frame(port, image)
                time.sleep(delay)
    print("LED board: done - the last frame stays on the panel.")
    return images
