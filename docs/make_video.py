"""Render a side-by-side video: raster-scan AR vs. InterlacedAR decoding.

The same image is revealed on a 16x16 token grid under the two schedules.
Both panels share one clock: one step = one forward pass of the Transformer.
After InterlacedAR finishes (10 steps), the raster side is fast-forwarded so
the viewer sees it complete.

Usage (PowerShell):
    python make_video.py --out assets/video/decode_schedule.mp4
    python make_video.py --stills <some temp dir> --images a.png b.png
"""
import argparse
import math
import os
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ----------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------
N = 16                      # token grid is N x N
BS = 8                      # base interlacing block size (paper default)
L = int(math.log2(BS))
K = 2 * L + 1               # number of levels (7)

FPS = 30
W, H = 1920, 1080
CELL = 40                   # on-screen size of one token
PANEL = N * CELL

STEP_DT = 0.75              # seconds per forward pass while the panels are synchronized
T_SYNC = 10 * STEP_DT       # InterlacedAR is done here
T_FF = 4.0                  # fast-forward time for the remaining raster tokens
T_HOLD = 3.0                # hold both finished images
FADE = 0.4                  # fade in/out of a whole segment
APPEAR_SLOW = 0.35          # fade-in time of a token in the synchronized phase
APPEAR_FAST = 0.12          # fade-in time of a token in the fast-forward phase
RING_TIME = 0.7             # how long a new token keeps its colored outline

INK = (28, 30, 34)
MUTE = (118, 122, 130)
FAINT = (158, 162, 168)
EMPTY = (245, 245, 241)
GRID = (222, 222, 216)
TRACK = (232, 232, 228)
UNGENERATED_ALPHA = 0.5   # opacity of the fill blocks: 0 = blank, 1 = full color
LEVEL_COLORS = ["#2f3b52", "#3b7dd8", "#2aa8a8", "#4caf50", "#e2b100", "#f07c1a", "#d84343"]
RASTER_COLOR = LEVEL_COLORS[0]

PANEL_X = (200, 1080)      # left edge of the two panels
IMG_Y = 190
STEP_Y = 852
BAR_Y = 906
BAR_H = 10
CAPTION_Y = 932
SUMMARY_Y = 996
FOOTER_Y = 1048

FOOTER = "Illustration of the token decoding order on a generated ImageNet sample (16 x 16 tokens, BS = 8)"


def load_font(name, size):
    for path in (os.path.join(r"C:\Windows\Fonts", name),):
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


# ----------------------------------------------------------------------------
# Interlacing schedule
# ----------------------------------------------------------------------------
def _lsb_index(v):
    if v == 0:
        return L
    return min((v & -v).bit_length() - 1, L)


def level_of(x, y):
    """Level of token (x, y). Mirrors the Adam7-style pattern with stride BS."""
    i, j = _lsb_index(x), _lsb_index(y)
    m = min(i, j)
    horizontal = i == m and j > m
    return 2 * (L - m) - (1 if horizontal else 0)


def build_schedule():
    level = np.array([[level_of(x, y) for x in range(N)] for y in range(N)])
    seq = np.zeros((N, N), dtype=np.int64)
    cells_by_level = []
    counter = 0
    for k in range(K):
        cells = [(y, x) for y in range(N) for x in range(N) if level[y, x] == k]
        for y, x in cells:
            seq[y, x] = counter
            counter += 1
        cells_by_level.append(cells)

    # Level 0 is decoded one token at a time; every later level is one parallel step.
    steps = []
    known = np.zeros((N, N), dtype=bool)
    for y, x in cells_by_level[0]:
        after = known.copy()
        after[y, x] = True
        steps.append(dict(cells=[(y, x)], level=0, known_before=known.copy(), known_after=after))
        known = after
    for k in range(1, K):
        after = known.copy()
        for y, x in cells_by_level[k]:
            after[y, x] = True
        steps.append(dict(cells=cells_by_level[k], level=k, known_before=known.copy(), known_after=after))
        known = after
    return seq, steps


def nn_fill(known, seq, token_color):
    """Fill every unknown token with the mean color of the nearest known token in its
    upper-left region (x' <= x and y' <= y); ties are broken by the smaller index."""
    ys, xs = np.nonzero(known)
    ax, ay = xs + 0.5, ys + 0.5
    p = np.arange(N) + 0.5
    upper_left = (ax[None, None, :] <= p[None, :, None]) & (ay[None, None, :] <= p[:, None, None])
    d = ((p[None, :, None] - ax[None, None, :]) ** 2
         + (p[:, None, None] - ay[None, None, :]) ** 2
         + seq[ys, xs][None, None, :] * 1e-6)
    d = np.where(upper_left, d, np.inf)
    idx = d.argmin(axis=2)
    if np.isinf(d.min(axis=2)).any():
        raise ValueError("a token has no generated block in its upper-left region")
    return token_color[ys[idx], xs[idx]].astype(np.uint8)


def ease(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


# ----------------------------------------------------------------------------
# Per-image precomputation
# ----------------------------------------------------------------------------
def grid_base(fill=None):
    """Empty grid, or the faded block-wise fill of ungenerated blocks with the grid on top."""
    base = Image.new("RGB", (PANEL, PANEL), EMPTY)
    if fill is not None:
        blocks = np.repeat(np.repeat(fill, CELL, axis=0), CELL, axis=1)
        # Ungenerated blocks are shown faded, as if drawn over the empty canvas.
        base = Image.blend(base, Image.fromarray(blocks), UNGENERATED_ALPHA)
    d = ImageDraw.Draw(base)
    for i in range(1, N):
        d.line([(i * CELL, 0), (i * CELL, PANEL)], fill=GRID, width=1)
        d.line([(0, i * CELL), (PANEL, i * CELL)], fill=GRID, width=1)
    return base


class Segment:
    def __init__(self, image_path):
        im = np.asarray(Image.open(image_path).convert("RGB").resize((256, 256), Image.LANCZOS))
        self.img = Image.fromarray(im).resize((PANEL, PANEL), Image.LANCZOS)
        token_color = im.reshape(N, 256 // N, N, 256 // N, 3).mean(axis=(1, 3))
        self.seq, self.steps = build_schedule()
        self.empty = grid_base()
        # previews[s]: what the unknown cells look like once step s is complete
        self.previews = [grid_base(nn_fill(s["known_after"], self.seq, token_color)) for s in self.steps]


# ----------------------------------------------------------------------------
# Panel states as a function of time
# ----------------------------------------------------------------------------
def raster_state(seg, t):
    """Returns (alpha grid, cells to outline) for the raster-scan panel."""
    alpha = np.zeros((N, N), dtype=np.float32).ravel()
    if t < T_SYNC:
        for j in range(10):
            alpha[j] = ease((t - j * STEP_DT) / APPEAR_SLOW)
    else:
        alpha[:10] = 1.0
        u = min(1.0, (t - T_SYNC) / T_FF)
        n = min(246, int(246 * u))
        alpha[10:10 + max(0, n - 8)] = 1.0
        for j in range(10 + max(0, n - 8), 10 + n + 1):
            if j < 256:
                start = T_SYNC + (j - 10) / 246 * T_FF
                alpha[j] = ease((t - start) / APPEAR_FAST)
    alpha = alpha.reshape(N, N)

    rings = []
    if t < T_SYNC:
        j = min(9, int(t / STEP_DT))
        age = t - j * STEP_DT
        if 0 <= age < RING_TIME:
            rings = ([(j // N, j % N)], 1 - age / RING_TIME)
    return alpha, rings


def interlaced_state(seg, t):
    """Returns (base image, alpha grid, cells to outline) for the InterlacedAR panel."""
    s = min(9, int(t / STEP_DT))
    # Fill from every block generated up to and including the current step.
    base = seg.previews[s]
    alpha = seg.steps[s]["known_before"].astype(np.float32)
    for r in range(max(0, s - 1), s + 1):
        a = ease((t - r * STEP_DT) / APPEAR_SLOW)
        for y, x in seg.steps[r]["cells"]:
            alpha[y, x] = a
    age = t - s * STEP_DT
    rings = (seg.steps[s]["cells"], seg.steps[s]["level"], 1 - age / RING_TIME) if age < RING_TIME else None
    return base, alpha, rings


def compose(base, img, alpha, rings, color):
    mask = np.repeat(np.repeat((alpha * 255).astype(np.uint8), CELL, 0), CELL, 1)
    panel = Image.composite(img, base, Image.fromarray(mask))
    if rings:
        cells, strength = rings[0], rings[-1]
        overlay = Image.new("RGBA", (PANEL, PANEL), (0, 0, 0, 0))
        d = ImageDraw.Draw(overlay)
        a = int(255 * 230 / 255 * max(0.0, min(1.0, strength)))
        for y, x in cells:
            d.rectangle([x * CELL + 1, y * CELL + 1, (x + 1) * CELL - 2, (y + 1) * CELL - 2],
                        outline=color + (a,), width=3)
        panel = Image.alpha_composite(panel.convert("RGBA"), overlay).convert("RGB")
    return panel


def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


# ----------------------------------------------------------------------------
# Frame
# ----------------------------------------------------------------------------
class Fonts:
    def __init__(self):
        self.title = load_font("segoeuib.ttf", 40)
        self.sub = load_font("segoeui.ttf", 23)
        self.step = load_font("consola.ttf", 30)
        self.caption = load_font("segoeui.ttf", 24)
        self.summary = load_font("seguisb.ttf", 30)
        self.footer = load_font("segoeui.ttf", 18)


def render_frame(seg, t, T, fonts):
    frame = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(frame)

    # --- raster-scan panel ---
    x0 = PANEL_X[0]
    alpha, rings = raster_state(seg, t)
    frame.paste(compose(seg.empty, seg.img, alpha, rings, hex_rgb(RASTER_COLOR)), (x0, IMG_Y))
    n_r = int((alpha > 0).sum())
    d.text((x0, 62), "Raster-scan AR", font=fonts.title, fill=INK)
    d.text((x0, 122), "1 token per forward pass  ·  256 steps", font=fonts.sub, fill=MUTE)
    d.text((x0, STEP_Y), f"step {n_r:03d} / 256", font=fonts.step, fill=INK)
    d.rectangle([x0, BAR_Y, x0 + PANEL, BAR_Y + BAR_H], fill=TRACK)
    d.rectangle([x0, BAR_Y, x0 + round(PANEL * n_r / 256), BAR_Y + BAR_H], fill=hex_rgb(RASTER_COLOR))
    cap_r = "One token per forward pass"
    if t >= T_SYNC:
        cap_r = "Fast-forward to completion" if t < T_SYNC + T_FF else "256 forward passes in total"
    d.text((x0, CAPTION_Y), cap_r, font=fonts.caption, fill=MUTE)

    # --- InterlacedAR panel ---
    x0 = PANEL_X[1]
    base, alpha, rings = interlaced_state(seg, t)
    frame.paste(compose(base, seg.img, alpha, rings, hex_rgb(LEVEL_COLORS[rings[1]]) if rings else None), (x0, IMG_Y))
    s = min(9, int(t / STEP_DT))
    d.text((x0, 62), "InterlacedAR (ours)", font=fonts.title, fill=INK)
    d.text((x0, 122), "Level 0: 4 tokens one by one  ·  Levels 1-6: one parallel pass each  ·  10 steps",
           font=fonts.sub, fill=MUTE)
    d.text((x0, STEP_Y), f"step {s + 1:02d} / 10", font=fonts.step, fill=INK)
    gap, seg_w = 3, (PANEL - 9 * 3) / 10
    for i in range(10):
        xa = x0 + round(i * (seg_w + gap))
        color = TRACK
        if i <= s:
            color = hex_rgb(LEVEL_COLORS[0] if i < 4 else LEVEL_COLORS[i - 3])
        d.rectangle([xa, BAR_Y, round(xa + seg_w), BAR_Y + BAR_H], fill=color)
    step = seg.steps[s]
    if step["level"] == 0:
        cap_i = f"Level 0 · canvas stage · token {s + 1} of 4, one at a time"
    else:
        cap_i = f"Level {step['level']} · {len(step['cells'])} tokens generated in parallel"
    if t >= T_SYNC:
        cap_i = "10 forward passes in total"
    d.text((x0, CAPTION_Y), cap_i, font=fonts.caption, fill=MUTE)

    # --- summary and footer ---
    if t >= T_SYNC + T_FF:
        a = ease((t - T_SYNC - T_FF) / FADE)
        text = "Same 256 tokens  ·  10 forward passes instead of 256  ·  16\u00d7 faster wall-clock sampling"
        overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(overlay).text((W / 2, SUMMARY_Y), text, font=fonts.summary, fill=INK + (int(255 * a),), anchor="ma")
        frame = Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB")
    d = ImageDraw.Draw(frame)
    d.text((W / 2, FOOTER_Y), FOOTER, font=fonts.footer, fill=FAINT, anchor="ma")

    a = min(1.0, t / FADE, (T - t) / FADE)
    return Image.blend(Image.new("RGB", (W, H), "white"), frame, max(0.0, a))


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--images", nargs="+", default=[
        os.path.join(here, "assets", "samples", f"interlacedar_{i:02d}.png") for i in (1, 10, 3, 5)])
    ap.add_argument("--out", default=os.path.join(here, "assets", "video", "decode_schedule.mp4"))
    ap.add_argument("--stills", default=None, help="directory to dump a few key frames of the first image as PNG")
    ap.add_argument("--ffmpeg", default=None)
    args = ap.parse_args()

    ffmpeg = args.ffmpeg
    if ffmpeg is None:
        try:
            import imageio_ffmpeg
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not os.path.exists(ffmpeg):
        raise SystemExit("ffmpeg not found: pass --ffmpeg <path to ffmpeg.exe>")

    fonts = Fonts()
    T = T_SYNC + T_FF + T_HOLD
    frames = int(round(T * FPS))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    proc = subprocess.Popen(
        [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
         "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.out],
        stdin=subprocess.PIPE)

    still_times = [0.6, 2.4, 5.1, 7.3, 9.5, 12.5]
    for path in args.images:
        seg = Segment(path)
        for f in range(frames):
            t = f / FPS
            frame = render_frame(seg, t, T, fonts)
            proc.stdin.write(frame.tobytes())
            if args.stills and path == args.images[0]:
                for st in still_times:
                    if abs(t - st) < 0.5 / FPS:
                        os.makedirs(args.stills, exist_ok=True)
                        frame.save(os.path.join(args.stills, f"t_{st:04.1f}.png"))
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise SystemExit(f"ffmpeg failed with code {proc.returncode}")
    print(f"wrote {args.out} ({len(args.images) * frames} frames, {len(args.images) * T:.1f} s)")


if __name__ == "__main__":
    main()
