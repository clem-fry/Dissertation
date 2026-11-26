
import time

import numpy as np
import serial
from PIL import Image
from serial.tools import list_ports

SYNC = b"\xA5\x5A"          # must match code.py on the board
N_FRAMES = 80               # snapshots taken from the simulation
FRAME_DELAY = 0.1           # seconds each frame stays on the panel
BRIGHTNESS = 1.0            # 0-1, scales every colour before sending (the panel has no dimmer of its own)

# Colour gradients: (position 0-1, (R, G, B)). Low values on the left, high on the right.
U_GRADIENT = [
    (0.00, (0, 0, 0)),          # black
    (0.35, (0, 20, 120)),       # deep navy
    (0.65, (0, 110, 255)),      # blue
    (0.85, (0, 220, 255)),      # cyan
    (1.00, (220, 255, 255)),    # near white
]
V_GRADIENT = [
    (0.00, (0, 0, 0)),          # black
    (0.35, (110, 10, 0)),       # dark red
    (0.65, (255, 80, 0)),       # orange
    (0.85, (255, 170, 0)),      # amber
    (1.00, (255, 240, 150)),    # pale yellow
]


def find_data_port():
    """Find the board's data serial port (the second of its two ports)."""
    ports = sorted(p.device for p in list_ports.comports() if "usbmodem" in p.device)
    if len(ports) < 2:
        raise RuntimeError(f"Expected two board ports, found {ports}. "
                           "Is the board plugged in, and has it been reset since boot.py was added?")
    return ports[1]


def to_rgb565(image):
    """Turn a 64x32 RGB image into the 4096 bytes the board expects."""
    rgb = np.asarray(image, dtype=np.uint16)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    pixels = ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3)
    return pixels.astype("<u2").tobytes()


def send_frame(port, image):
    port.write(SYNC + to_rgb565(image))
    reply = port.readline().strip()
    if reply != b"OK":
        print("Board replied:", reply or "(nothing)")


def apply_gradient(values, gradient):
    """Map values in 0-1 to RGB colours along a gradient."""
    stops = [p for p, _ in gradient]
    rgb = np.empty(values.shape + (3,), dtype=np.uint8)
    for c in range(3):
        rgb[..., c] = np.interp(values, stops, [col[c] for _, col in gradient])
    return rgb


def shrink(values):
    """Resize a 60x60 field of 0-1 values to 32x32."""
    img = Image.fromarray(values.astype(np.float32)).resize((32, 32), Image.BILINEAR)
    return np.clip(np.array(img), 0.0, 1.0)


def make_frame(u, v, u_range, v_range, brightness=None):
    """Combine one U and one V snapshot into a 64x32 RGB image.

    u_range / v_range are the (min, max) over the whole run, so a shade means
    the same concentration in every frame and you can watch the pattern grow.
    """
    u = (u - u_range[0]) / (u_range[1] - u_range[0])
    v = (v - v_range[0]) / (v_range[1] - v_range[0])

    # Points outside the domain (NaN) become black.
    u = np.nan_to_num(u, nan=0.0)
    v = np.nan_to_num(v, nan=0.0)

    frame = np.zeros((32, 64, 3), dtype=np.uint8)
    frame[:, :32] = apply_gradient(shrink(u), U_GRADIENT)   # U on the left
    frame[:, 32:] = apply_gradient(shrink(v), V_GRADIENT)   # V on the right
    brightness = BRIGHTNESS if brightness is None else brightness
    frame = np.round(frame * np.clip(brightness, 0.0, 1.0)).astype(np.uint8)
    return Image.fromarray(frame)


def make_u_frame(u, u_range, brightness=None):
    """One 32x64 (rows x columns) U snapshot as a full-board RGB image, one cell per LED (no resizing)."""
    u = np.nan_to_num((u - u_range[0]) / (u_range[1] - u_range[0]), nan=0.0)
    frame = apply_gradient(np.clip(u, 0.0, 1.0), U_GRADIENT)
    brightness = BRIGHTNESS if brightness is None else brightness
    return Image.fromarray(np.round(frame * np.clip(brightness, 0.0, 1.0)).astype(np.uint8))


def main():
    from turing_sim import simulate_turing  # only needed here, so `import sender` works without it

    def f(u, v, a, b):
        return a - u + u**2 * v

    def g(u, v, a, b):
        return b - u**2 * v

    t, U, V = simulate_turing(
        f, g,
        Du=0.8,
        Dv=32.0,
        params=dict(a=0.1, b=0.9),
        grid_size=60,
        T=100,
        n_frames=N_FRAMES
    )

    u_range = (np.nanmin(U), np.nanmax(U))
    v_range = (np.nanmin(V), np.nanmax(V))
    frames = [make_frame(U[i], V[i], u_range, v_range) for i in range(len(U))]

    # Preview the final frame on your Mac.
    frames[-1].resize((640, 320), Image.NEAREST).save("turing_preview.png")
    print("Preview saved as turing_preview.png")

    port_name = find_data_port()
    print(f"Sending {len(frames)} frames to {port_name}")
    with serial.Serial(port_name, timeout=3) as port:
        port.reset_input_buffer()
        for frame in frames:
            send_frame(port, frame)
            time.sleep(FRAME_DELAY)
    print("Done - the last frame stays on the panel.")


if __name__ == "__main__":
    main()
