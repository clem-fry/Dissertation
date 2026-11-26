"""Old cell 15: what each node experiences over time, and the animation."""
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from scipy import signal

from .core import to_grid


def repeat_time(d, step, tolerance=0.05):
    """Shortest lag at which signal d (1-D, or one row per node -> pooled) repeats: the first autocorrelation
    peak within `tolerance` of the best one, up to half the window. Returns (lag, correlation there)."""
    d = np.atleast_2d(d)
    n = d.shape[1]
    ac = np.fft.irfft(np.abs(np.fft.rfft(d, n=2 * n, axis=1)) ** 2, axis=1)[:, :n].sum(axis=0)
    ac = ac / max(ac[0], 1e-300) * n / (n - np.arange(n))  # normalise, and undo the shrinking overlap
    below = np.where(ac[:n // 2] < 0)[0]  # only look past the first swing to the other side
    lags = signal.find_peaks(ac[:n // 2])[0]
    lags = lags[lags > below[0]] if len(below) else []
    if len(lags) == 0:
        return np.nan, np.nan
    best = ac[lags].max()
    lag = lags[np.argmax(ac[lags] >= best - tolerance)]
    return lag * step, min(ac[lag], 1.0)


def node_experience(cfg, net, sim):
    """Per-node statistics of u over the analysis window (cfg.animation_window, or the second half of the run).
    Moving: the node swings by > 2% of the window's u range (or repeats exactly, however small).
    Periodic: its signal repeats (autocorrelation > 0.8 at its period, at least twice in the window).
    Irregular (e.g. spatiotemporal chaos on big grids) nodes move but don't repeat - time between peaks and
    its spread still describe the rhythm they feel."""
    t, U = sim['t'], sim['u_log']
    t_start, t_end = cfg.animation_window or (t[len(t) // 2], t[-1])
    w = (t >= t_start) & (t <= t_end)
    tw, Uw = t[w], U[:, w].astype(float)
    step, span = tw[1] - tw[0], tw[-1] - tw[0]
    lo, hi = np.nanmin(Uw), np.nanmax(Uw)  # window only, so the start-up transient doesn't set the scale
    mid = (lo + hi) / 2  # 'on' threshold

    detrended = signal.detrend(Uw, axis=1)
    amplitude = (detrended.max(axis=1) - detrended.min(axis=1)) / 2  # half peak-to-peak
    flat = amplitude <= 1e-6 * max(hi - lo, 1e-12)  # constant to float precision
    nan = lambda: np.full(len(Uw), np.nan)
    period, regularity, peaks_per_cycle, peak_interval, interval_spread = nan(), nan(), nan(), nan(), nan()
    for i in np.where(~flat)[0]:
        # period = how long until the signal repeats (autocorrelation), so a big + small bump is one cycle
        period[i], regularity[i] = repeat_time(detrended[i], step)
        # a peak counts if it stands out by 10% of the node's own swing
        peaks = signal.find_peaks(detrended[i], prominence=0.2 * amplitude[i])[0]
        if len(peaks) >= 2:
            intervals = np.diff(tw[peaks])
            peak_interval[i], interval_spread[i] = np.median(intervals), intervals.std() / np.median(intervals)
        if np.isfinite(period[i]):
            peaks_per_cycle[i] = len(peaks) * period[i] / span
    periodic = np.isfinite(period) & (regularity > 0.8)
    moving = periodic | (amplitude > 0.02 * (hi - lo))
    period[~periodic] = peaks_per_cycle[~periodic] = np.nan
    peak_interval[~moving] = interval_spread[~moving] = np.nan

    # Whole-network rhythm: if the pattern repeats, its repeat time; otherwise the typical time between peaks
    network_period, network_regularity = repeat_time(detrended[moving], step) if moving.any() else (np.nan, np.nan)
    if not network_regularity > 0.8:
        network_period = np.nan
    rhythm = network_period if np.isfinite(network_period) else np.nanmedian(peak_interval) if moving.any() else np.nan
    # phase of each node at that rhythm; Kuramoto R: 1 = every node in step, ~0 = phases spread (waves)
    phase = np.where(moving, np.angle(detrended @ np.exp(-2j * np.pi * tw / rhythm)), np.nan)
    synchrony = np.abs(np.exp(1j * phase[moving]).mean()) if moving.any() else np.nan

    # how alike each node's trace is to its neighbours' (correlation, 1 = moves exactly with them)
    z = detrended / np.maximum(detrended.std(axis=1, keepdims=True), 1e-300)
    A = net['network'][0]
    degree = A.sum(axis=0)
    neighbour_corr = np.where(degree > 0, (A * (z @ z.T / len(tw))).sum(axis=1) / np.maximum(degree, 1), np.nan)
    neighbour_corr[flat] = np.nan

    above = U > mid
    return {'window': (tw[0], tw[-1]), 'mid': mid, 'dt': cfg.dt,
            'amplitude': amplitude, 'moving': moving, 'periodic': periodic, 'regularity': regularity,
            'period': period, 'peaks_per_cycle': peaks_per_cycle,
            'peak_interval': peak_interval, 'interval_spread': interval_spread,
            'network_period': network_period, 'rhythm': rhythm,
            'phase': phase, 'synchrony': synchrony, 'neighbour_corr': neighbour_corr,
            'mean': Uw.mean(axis=1), 'time_on': (Uw > mid).mean(axis=1),
            'arrival': np.where(above.any(axis=1), t[above.argmax(axis=1)], np.nan),
            'max_rate': np.abs(np.diff(Uw, axis=1)).max(axis=1) / step,
            'degree': degree}


def summarise_node_experience(exp):
    q = lambda x: np.nanpercentile(x, [25, 50, 75])
    fmt = lambda x: f"{x[1]:.3g}  (IQR {x[0]:.3g}-{x[2]:.3g})"
    moving, periodic = exp['moving'], exp['periodic']
    print(f"Node experience, t = {exp['window'][0]:.4g}-{exp['window'][1]:.4g} ({len(moving)} nodes)")
    print(f"  Moving           {moving.mean():.0%} of nodes  (swing > 2% of the u range)")
    print(f"  Periodic         {periodic.mean():.0%} of nodes  (signal repeats exactly; the rest move irregularly)")
    T = exp['network_period']
    if np.isfinite(T):
        print(f"  Network period   {T:.4g}  (whole pattern repeats) -> frequency {1 / T:.3g} per time unit, "
              f"{T / exp['dt']:.0f} steps per cycle")
    elif moving.any():
        print(f"  Network period   none - the pattern never repeats (irregular, e.g. spatiotemporal chaos)")
    if periodic.any():
        counts = np.round(exp['peaks_per_cycle'][periodic]).astype(int)
        print("  Peaks per cycle  " + ', '.join(f"{c}: {(counts == c).mean():.0%}" for c in np.unique(counts))
              + "  (of periodic nodes; 2+ = a big and a small bump each period)")
    if np.isfinite(exp['peak_interval']).any():
        print(f"  Between peaks    {fmt(q(exp['peak_interval']))}  time units "
              f"(cycle-to-cycle spread {100 * np.nanmedian(exp['interval_spread']):.2g} %, ~0 = clockwork)")
    if moving.any():
        print(f"  Synchrony        R = {exp['synchrony']:.2f}  (at period {exp['rhythm']:.3g}; 1 = all nodes in step, ~0 = waves)")
        print(f"  Neighbour corr.  {fmt(q(exp['neighbour_corr']))}  (1 = moves exactly with its neighbours)")
    print(f"  Amplitude        {fmt(q(exp['amplitude']))}  (half peak-to-peak of u)")
    print(f"  Mean u           {fmt(q(exp['mean']))}")
    print(f"  Time 'on'        {fmt(100 * q(exp['time_on']))} %  (u > {exp['mid']:.3g})")
    if np.isfinite(exp['arrival']).any():
        print(f"  First on at      t = {fmt(q(exp['arrival']))}  ({np.isfinite(exp['arrival']).mean():.0%} of nodes ever on)")
    rate = q(exp['max_rate'])
    print(f"  Max |du/dt|      {fmt(rate)}  -> up to {rate[2] * exp['dt']:.2g} change in u per step")
    print(f"  Neighbours       {exp['degree'].min():.0f}-{exp['degree'].max():.0f}")


def sample_node_indices(cfg, net):
    """cfg.sample_nodes nodes from the centre out to the edge (so a seeded run shows the wave arriving)."""
    distance = np.hypot(*(net['xy'] - (cfg.grid_size + 1) / 2).T)
    order = np.argsort(distance, kind='stable')
    return order[np.unique(np.linspace(0, len(order) - 1, cfg.sample_nodes).astype(int))]


def mark_nodes(ax, net, samples):
    for n, i in enumerate(samples):
        x, y = net['xy'][i] - 1
        ax.plot(x, y, 'o', ms=13, mfc='none', mec=f'C{n}', mew=2)
        ax.text(x, y, str(n + 1), color=f'C{n}', ha='center', va='center', fontsize=7, fontweight='bold')


def plot_node_experience(cfg, model, net, exp, samples):
    maps = [('amplitude', 'Amplitude (½ peak-to-peak)', 'magma', None),
            ('peak_interval', 'Time between peaks', 'viridis', None),
            ('interval_spread', 'Spread of time between peaks\n(0 = clockwork)', 'magma', None),
            ('regularity', 'Regularity (autocorrelation\nat best repeat, > 0.8 = periodic)', 'cividis', (0, 1)),
            ('period', 'Period (periodic nodes only)', 'viridis', None),
            ('peaks_per_cycle', 'Peaks per period', 'cividis', None),
            ('phase', f"Phase at period {exp['rhythm']:.3g}", 'twilight', (-np.pi, np.pi)),
            ('neighbour_corr', 'Correlation with neighbours', 'RdBu_r', (-1, 1)),
            ('time_on', "Fraction of time 'on'", 'Reds', (0, 1)),
            ('arrival', "First time 'on'", 'viridis', None),
            ('max_rate', 'Max |du/dt|', 'magma', None)]
    fig, axes = plt.subplots(3, 4, figsize=(16, 10.5), constrained_layout=True)
    for ax, (key, label, cmap, limits) in zip(axes.flat, maps):
        values = exp[key].astype(float)
        if not np.isfinite(values).any():
            ax.text(0.5, 0.5, f"{label}:\nnone", ha='center', va='center', transform=ax.transAxes)
            ax.set_axis_off()
            continue
        vmin, vmax = limits or np.nanpercentile(values, [2, 98])
        im = ax.imshow(to_grid(values, net['xy'], cfg.grid_size), cmap=cmap, vmin=vmin, vmax=vmax,
                       origin='lower', interpolation='nearest')
        fig.colorbar(im, ax=ax, shrink=0.8)
        ax.set_title(label, fontsize=10)
        ax.set_axis_off()
    mark_nodes(axes.flat[0], net, samples)

    ax = axes.flat[-1]
    if np.isfinite(exp['peak_interval']).any():
        ax.hist(exp['peak_interval'][np.isfinite(exp['peak_interval'])], bins=20, color='tab:purple', alpha=0.8)
        ax.axvline(exp['rhythm'], color='k', ls='--', lw=1,
                   label='network period' if np.isfinite(exp['network_period']) else 'median')
        ax.legend(fontsize=8)
        ax.set_xlabel('time between peaks')
        ax.set_title(f"{exp['moving'].sum()} moving nodes, {exp['periodic'].sum()} periodic", fontsize=10)
    else:
        ax.hist(exp['amplitude'], bins=20, color='0.5')
        ax.set_xlabel('amplitude')
        ax.set_title('Amplitude (no node moves)', fontsize=10)
    ax.set_ylabel('nodes')
    fig.suptitle(f"{model['name']}: what each node experiences, t = {exp['window'][0]:.4g}-{exp['window'][1]:.4g}",
                 fontsize=12)
    plt.show()
    return fig


def frame_indices(cfg, t):
    """(frames, first, last): indices into t of the frames to show - cfg.n_frames over cfg.animation_window, spread
    by cfg.frame_spacing ('even', 'log', or a power p: more frames early for p > 1)."""
    t_start, t_end = cfg.animation_window or (t[0], t[-1])
    first, last = np.searchsorted(t, t_start), np.searchsorted(t, t_end, side='right') - 1
    x = np.linspace(0, 1, cfg.n_frames)
    if cfg.frame_spacing == 'log':  # first gap ~1/1000 of the window, each gap a fixed factor longer than the last
        x = (np.geomspace(1, 1001, cfg.n_frames) - 1) / 1000
    elif cfg.frame_spacing != 'even':
        x = x ** float(cfg.frame_spacing)
    times = t[first] + x * (t[last] - t[first])
    frames = np.unique(np.clip(np.searchsorted(t, times), first, last))
    return frames, first, last


def animate_pattern(cfg, model, net, sim, res, exp, samples):
    u0 = model['steady_state'][0]
    frames, first, last = frame_indices(cfg, sim['t'])
    spacing = (sim['t'][last] - sim['t'][first]) / len(frames)
    if cfg.frame_spacing != 'even':
        gaps = np.diff(sim['t'][frames])
        print(f"Frames spaced '{cfg.frame_spacing}': {gaps[0]:.3g} apart at the start, {gaps[-1]:.3g} at the end")
    print(f"Animation: {len(frames)} frames, one every {spacing:.3g} time units")
    if cfg.frame_spacing == 'even' and np.isfinite(exp['rhythm']) and spacing > exp['rhythm'] / 8:  # frames skip most of each cycle: aliasing
        window = cfg.n_frames * exp['rhythm'] / 20
        print(f"WARNING: the robots oscillate every {exp['rhythm']:.3g} time units but frames are {spacing:.3g} apart, "
              f"so the animation catches each cycle at a random point and looks fast and erratic. For ~20 frames per "
              f"cycle set animation_window=({sim['t'][-1] - window:.4g}, {sim['t'][-1]:.4g}).")
    lim = max(np.nanmax(np.abs(sim['u_log'][:, frames] - u0)), 1e-3 * max(abs(u0), 1))

    fig = plt.figure(figsize=(11, 8), constrained_layout=True)
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1, 1.3], height_ratios=[1.2, 1])
    ax_u, ax_amp = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_nodes = fig.add_subplot(gs[1, :])

    im = ax_u.imshow(to_grid(sim['u_log'][:, frames[0]], net['xy'], cfg.grid_size), cmap='bwr',
                     vmin=u0 - lim, vmax=u0 + lim, origin='lower', interpolation='nearest')
    ax_u.set_axis_off()
    fig.colorbar(im, ax=ax_u, shrink=0.8)
    mark_nodes(ax_u, net, samples)
    title = ax_u.set_title('')

    thin = max(1, len(sim['t']) // 2000)  # plot ≤ ~2000 points per line: looks the same, redraws far faster
    ax_amp.semilogy(sim['t'][::thin], res['amplitude'][::thin], color='k', lw=1.5)
    if cfg.animation_window is not None:
        ax_amp.axvspan(sim['t'][first], sim['t'][last], color='tab:purple', alpha=0.1, label='animated window')
        ax_amp.legend(fontsize=9, loc='lower right')
    dot, = ax_amp.semilogy([], [], 'o', color='tab:purple', ms=8)
    ax_amp.set_xlabel('time')
    ax_amp.set_ylabel('pattern amplitude std(u)')
    moving, periodic = exp['moving'], exp['periodic']
    rhythm = (f"network period ≈ {exp['network_period']:.3g}" if np.isfinite(exp['network_period'])
              else f"no exact repeat, peaks every ≈ {np.nanmedian(exp['peak_interval']):.3g}"
              if np.isfinite(exp['peak_interval']).any() else None)
    note = (f"{rhythm}, node amplitude ≈ {np.median(exp['amplitude'][moving]):.3g}, synchrony R = "
            f"{exp['synchrony']:.2f}  ({moving.mean():.0%} moving, {periodic.mean():.0%} periodic)"
            if rhythm else f"no oscillation ({moving.mean():.0%} of nodes still drifting), "
                           f"amplitude ≈ {np.median(exp['amplitude']):.3g}")
    ax_amp.set_title(f"→ {res['observed'].split(' (')[0]}, {res['shape']['type']}", fontsize=10)

    span = slice(first, last + 1, max(1, (last + 1 - first) // 2000))
    for n, i in enumerate(samples):
        u_i = sim['u_log'][i, span].astype(float)
        label = (f"{n + 1}: {exp['degree'][i]:.0f} nbrs, ±{exp['amplitude'][i]:.2g}"
                 + (f", T {exp['period'][i]:.3g}, {exp['peaks_per_cycle'][i]:.0f} pk/T" if periodic[i]
                    else f", pk ~{exp['peak_interval'][i]:.3g} irreg." if moving[i] else ""))
        ax_nodes.plot(sim['t'][span], u_i, color=f'C{n}', lw=1.2, label=label)
    ax_nodes.axhline(exp['mid'], color='0.6', ls=':', lw=1, label="'on' threshold")
    cursor = ax_nodes.axvline(sim['t'][frames[0]], color='k', lw=1)
    ax_nodes.set_xlim(sim['t'][first], sim['t'][last])
    ax_nodes.set_xlabel('time')
    ax_nodes.set_ylabel('u at node')
    ax_nodes.set_title(note, fontsize=10)
    ax_nodes.legend(fontsize=7, ncol=min(4, len(samples) + 1), loc='upper right')

    def update(k):
        i = frames[k]
        im.set_data(to_grid(sim['u_log'][:, i], net['xy'], cfg.grid_size))
        dot.set_data([sim['t'][i]], [res['amplitude'][i]])
        cursor.set_xdata([sim['t'][i]] * 2)
        title.set_text(f"{model['name']}   t = {sim['t'][i]:.4g}")
        return im, dot, cursor, title

    ani = animation.FuncAnimation(fig, update, frames=len(frames), interval=1000 / cfg.animation_fps,
                                  blit=False, repeat=True)

    if cfg.animation_path is not None:
        writer = 'pillow' if cfg.animation_path.endswith('.gif') else 'ffmpeg'
        ani.save(cfg.animation_path, writer=writer, fps=cfg.animation_fps)
        print(f"Saved animation to {cfg.animation_path}")

    try:  # inline player in the VS Code interactive window / Jupyter
        from IPython import get_ipython
        from IPython.display import HTML, display
        if get_ipython() is not None:
            display(HTML(ani.to_jshtml()))
            plt.close(fig)
            return ani
    except ImportError:
        pass
    plt.show()  # plain `python run_turing.py`: opens a window that plays the animation
    return ani


def show_node_experience(s, plot=True):
    """Prints the node-experience summary (and plots its maps). Returns (experience, sampled nodes, figure)."""
    s = s.simulated()
    experience = node_experience(s.cfg, s.net, s.sim)
    samples = sample_node_indices(s.cfg, s.net)
    summarise_node_experience(experience)
    fig = plot_node_experience(s.cfg, s.model, s.net, experience, samples) if plot else None
    return experience, samples, fig


def show_animation(s, experience=None, samples=None):
    """Animates the main run (saved to cfg.animation_path unless that is None). Pass show_node_experience's
    experience and samples to skip working them out again."""
    s = s.simulated()
    if experience is None:
        experience = node_experience(s.cfg, s.net, s.sim)
    if samples is None:
        samples = sample_node_indices(s.cfg, s.net)
    return animate_pattern(s.cfg, s.model, s.net, s.sim, s.res, experience, samples)


def show_kymograph(s, span=None):
    """u of every robot against time over the last `span` time units (None -> 8 cycles if the robots oscillate,
    otherwise the last fifth of the run), robots in order round the ring / along the line. A travelling wave shows
    as diagonal stripes, robots in step as vertical ones, a still pattern as horizontal ones. Returns the figure."""
    from .core import chain_type
    from .experiments import loop_angle
    s = s.simulated()
    cfg, model, net, sim = s.cfg, s.model, s.net, s.sim
    t, u0 = sim['t'], model['steady_state'][0]
    experience = node_experience(cfg, net, sim)
    rhythm = experience['rhythm']
    if span is None:
        span = 8 * rhythm if np.isfinite(rhythm) else 0.2 * (t[-1] - t[0])
    window = t >= t[-1] - span
    name = getattr(cfg.shape, '__name__', '')
    if chain_type(cfg) or any(word in name for word in ('ring', 'horseshoe', 'circle')):
        order, ylabel = np.argsort(loop_angle(cfg, net['xy'])), 'robot, round the ring\n(bottom → right → top → left)'
    else:
        order, ylabel = np.lexsort((net['xy'][:, 1], net['xy'][:, 0])), 'robot (by x, then y)'
    U = sim['u_log'][order][:, window].astype(float)
    lim = np.abs(U - u0).max() or 1

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, constrained_layout=True,
                                      gridspec_kw={'height_ratios': [1.6, 1]})
    im = top.imshow(U, aspect='auto', origin='lower', cmap='bwr', vmin=u0 - lim, vmax=u0 + lim,
                    extent=[t[window][0], t[window][-1], -0.5, len(order) - 0.5], interpolation='nearest')
    fig.colorbar(im, ax=top, label='u', pad=0.01)
    top.set_ylabel(ylabel)
    picks = np.unique(np.linspace(0, len(order) - 1, 4).astype(int)[:3])  # three robots spread round the ring
    for k in picks:
        bottom.plot(t[window], U[k], lw=1.2, label=f"robot {k + 1}")
    bottom.set_xlabel('time')
    bottom.set_ylabel('u')
    bottom.legend(fontsize=8, loc='upper right')
    rhythm_text = (f"period {rhythm:.3g}, synchrony R = {experience['synchrony']:.2f} (1 = in step, ~0 = wave)"
                   if np.isfinite(rhythm) else 'no regular oscillation')
    fig.suptitle(f"{model['name']}: u of every robot over the last {span:.3g} time units  |  {rhythm_text}", fontsize=11)
    plt.show()
    return fig
