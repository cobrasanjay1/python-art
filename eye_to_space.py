#!/usr/bin/env python3
"""
Eye -> Space
A colored-ASCII animation: a human eye opens, looks around, then the camera
dives into the pupil and flies out into a twinkling starfield.

Requirements:  pip install numpy pillow     (tkinter ships with Python)
Run:           python eye_to_space.py
Keys:          Space = pause / resume,  R = restart,  Esc or Q = quit
Preview PNGs:  python eye_to_space.py --preview out_dir      (no window needed)
"""
import math
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ----------------------------------------------------------------- settings
COLS, ROWS = 120, 50          # size of the character grid
FONT_SIZE = 12
FPS = 30

# timeline (seconds)
T_OPEN = 2.3                  # eye finishes opening
T_DIVE0, T_DIVE1 = 5.0, 10.5  # zoom into the pupil
T_HEART0 = T_DIVE0            # heart starts forming as soon as the iris starts enlarging
HEART_FILL = (6.6, 8.0)       # heart dissolves in during this window, then stays
T_FADE0, LOOP = 17.0, 18.7    # fade out, then loop
ZOOM_MAX = 45.0
HEART_SCALE = 0.34            # heart size (fraction of half the window height)

# dark -> dense (on a black background, denser glyph == brighter)
RAMP = " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"
CH = {c: i for i, c in enumerate(RAMP)}
N_RAMP = len(RAMP)


# ------------------------------------------------------------------ helpers
def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    return a + (b - a) * t


def hash2(x, y):
    v = np.sin(x * 127.1 + y * 311.7) * 43758.5453
    return v - np.floor(v)


def vnoise(x, y):
    xi, yi = np.floor(x), np.floor(y)
    xf, yf = x - xi, y - yi
    xf, yf = xf * xf * (3 - 2 * xf), yf * yf * (3 - 2 * yf)
    a, b = hash2(xi, yi), hash2(xi + 1, yi)
    c, d = hash2(xi, yi + 1), hash2(xi + 1, yi + 1)
    return a + (b - a) * xf + (c - a) * yf + (a - b - c + d) * xf * yf


def load_font(size):
    for name in ("DejaVuSansMono.ttf", "Consolas.ttf", "consola.ttf", "Menlo.ttc",
                 "LiberationMono-Regular.ttf", "Courier New.ttf", "cour.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


# ------------------------------------------------------------- glyph atlas
class Atlas:
    """Pre-rasterised glyph masks so a whole frame is composed with numpy."""

    def __init__(self):
        font = load_font(FONT_SIZE)
        self.cw = max(1, int(round(font.getlength("M"))))
        asc, desc = font.getmetrics()
        self.ch = asc + desc
        self.glyphs = np.zeros((N_RAMP, self.ch, self.cw), np.uint8)
        for i, c in enumerate(RAMP):
            im = Image.new("L", (self.cw, self.ch), 0)
            ImageDraw.Draw(im).text((0, 0), c, font=font, fill=255)
            self.glyphs[i] = np.asarray(im)

    def compose(self, idx, rgb):
        """idx: (R,C) glyph indices, rgb: (R,C,3) floats 0..1 -> RGB image."""
        g = self.glyphs[idx].astype(np.uint16)                 # R,C,ch,cw
        col = (np.clip(rgb, 0, 1) * 255).astype(np.uint16)     # R,C,3
        out = np.empty((ROWS, self.ch, COLS, self.cw, 3), np.uint8)
        for k in range(3):
            plane = (g * col[:, :, k, None, None]) // 255      # R,C,ch,cw
            out[..., k] = plane.transpose(0, 2, 1, 3).astype(np.uint8)
        return out.reshape(ROWS * self.ch, COLS * self.cw, 3)


# ------------------------------------------------------------------- stars
class Stars:
    def __init__(self, n=320, seed=7):
        r = np.random.default_rng(seed)
        self.x = r.uniform(-1, 1, n)
        self.y = r.uniform(-1, 1, n)
        self.z0 = r.uniform(0.02, 1.0, n)
        self.tw = r.uniform(0, 6.28, n)
        self.tint = r.integers(0, 3, n)
        self.tints = np.array([(1.0, 1.0, 1.0), (0.80, 0.88, 1.0), (1.0, 0.88, 0.75)])


# ------------------------------------------------------------------- scene
class Scene:
    def __init__(self):
        self.atlas = Atlas()
        a = self.atlas
        self.W, self.H = COLS * a.cw, ROWS * a.ch
        cc, rr = np.meshgrid(np.arange(COLS), np.arange(ROWS))
        self.cc, self.rr = cc, rr
        # normalised coords: y in [-1,1] (down), x scaled so circles stay round
        self.X = ((cc + 0.5) * a.cw - self.W / 2) / (self.H / 2)
        self.Y = ((rr + 0.5) * a.ch - self.H / 2) / (self.H / 2)
        self.stars = Stars()
        self._init_heart()

    # ---------------------------------------------------------------- eye
    def eye_layer(self, zoom, center, look, pupil, open_):
        x = center[0] + self.X / zoom
        y = center[1] + self.Y / zoom
        A = 1.0
        s = np.clip(1 - (x / A) ** 2, 0, 1) ** 0.85
        yu = -open_ * 0.50 * s                    # upper lid edge
        yl = open_ * 0.30 * s                     # lower lid edge
        inside = (y > yu) & (y < yl) & (np.abs(x) < A)

        # ---- skin + brow
        d = np.hypot(x * 0.8, y * 1.1)
        skin = 0.08 + 0.20 * np.exp(-d ** 2 * 0.6)
        skin += 0.10 * (vnoise(x * 14, y * 14) - 0.5)
        crease = np.exp(-((y - (yu - 0.14 * open_ - 0.02)) / 0.025) ** 2) * (s > 0.05)
        skin -= 0.25 * crease
        yb = -0.82 - 0.14 * (x / 1.2) ** 2 + 0.10 * x
        brow = np.exp(-((y - yb) / 0.07) ** 2) * (np.abs(x) < 1.3)
        skin += brow * (0.22 + 0.25 * vnoise(x * 40, y * 7))
        skin_col = np.array([0.62, 0.31, 0.17])      # dim, so the eye pops
        # bright rim along the lids
        rim = (np.exp(-((y - yu) / 0.025) ** 2) + np.exp(-((y - yl) / 0.02) ** 2)) * (s > 0.03) * (open_ > 0.02)
        skin = np.maximum(skin, rim * 0.85)

        # ---- sclera
        up = np.exp(-np.clip(y - yu, 0, None) / 0.09)
        lo = np.exp(-np.clip(yl - y, 0, None) / 0.06)
        sh = (1 - 0.6 * up) * (1 - 0.3 * lo) * (1 - 0.55 * (x / A) ** 2)
        sc_lum = 0.80 * sh
        sc_col = np.array([0.96, 0.84, 0.78])

        # ---- iris
        Ri = 0.38
        dx, dy = x - look[0], y - look[1]
        r = np.hypot(dx, dy) / Ri
        th = np.arctan2(dy, dx)
        warp = vnoise(np.cos(th) * r * 6 + 3, np.sin(th) * r * 6 + 3)
        fiber = 0.5 + 0.5 * np.sin(th * 34 + 4 * warp)
        collar = 0.25 * np.exp(-((r - 0.55) / 0.08) ** 2)
        limbal = 1 - 0.75 * smooth(0.82, 1.0, r)
        ir_lum = (0.38 + 0.42 * fiber + collar) * limbal * (1 - 0.6 * up)
        ir_col = (np.array([1.0, 0.70, 0.25])[None, None, :] * (1 - np.clip(r, 0, 1))[..., None]
                  + np.array([0.60, 0.30, 0.08])[None, None, :] * np.clip(r, 0, 1)[..., None])
        # pupil
        rp = pupil / Ri
        pmask = 1 - smooth(rp - 0.03, rp + 0.03, r)
        ir_lum = ir_lum * (1 - pmask) + 0.02 * pmask
        # catch-lights
        g1 = np.exp(-((x - (look[0] - 0.10)) ** 2 + (y - (look[1] - 0.11)) ** 2) / (2 * 0.035 ** 2))
        g2 = 0.4 * np.exp(-((x - (look[0] + 0.10)) ** 2 + (y - (look[1] + 0.12)) ** 2) / (2 * 0.02 ** 2))
        glint = np.clip(g1 + g2, 0, 1)

        im = 1 - smooth(0.96, 1.02, r)                 # iris mask
        eye_lum = lerp(sc_lum, ir_lum, im)
        eye_col = lerp(sc_col[None, None, :], ir_col, im[..., None])
        eye_lum = np.maximum(eye_lum, glint)
        eye_col = lerp(eye_col, np.ones(3)[None, None, :], glint[..., None])

        lum = np.where(inside, eye_lum, skin)
        col = np.where(inside[..., None], eye_col, skin_col[None, None, :])
        return np.clip(lum, 0, 1), col

    # -------------------------------------------------------------- space
    def space_layer(self, ts, fade, t):
        R, C = ROWS, COLS
        lum = np.zeros((R, C))
        col = np.zeros((R, C, 3))
        ov = -np.ones((R, C), int)
        st = self.stars
        a = self.atlas

        lum = np.zeros((R, C))

        z = np.maximum((st.z0 - 0.09 * ts) % 1.0, 0.03)
        sx, sy = st.x * 0.45 / z, st.y * 0.45 / z
        c = ((self.W / 2 + sx * self.H / 2) / a.cw).astype(int)
        rw = ((self.H / 2 + sy * self.H / 2) / a.ch).astype(int)
        b = (1 - z) ** 1.4 * (0.6 + 0.4 * np.sin(ts * 3 + st.tw)) * fade

        for i in np.argsort(b):
            if not (0 <= c[i] < C and 0 <= rw[i] < R) or b[i] < 0.02:
                continue
            ci, ri, bi = c[i], rw[i], float(b[i])
            tint = st.tints[st.tint[i]]
            lum[ri, ci] = max(lum[ri, ci], bi)
            col[ri, ci] = tint
            if bi > 0.35:
                ov[ri, ci] = CH["*"] if bi > 0.7 else CH["+"]
                L = int(1 + bi * 9)
                for k in range(1, L + 1):
                    v = bi * (1 - k / (L + 1))
                    for rr_, cc_, ch_ in ((ri, ci - k, "-"), (ri, ci + k, "-")):
                        if 0 <= cc_ < C and lum[rr_, cc_] < v:
                            lum[rr_, cc_], col[rr_, cc_], ov[rr_, cc_] = v, tint, CH[ch_]
                    if k <= max(1, L // 2):
                        for rr_, cc_, ch_ in ((ri - k, ci, "|"), (ri + k, ci, "|")):
                            if 0 <= rr_ < R and lum[rr_, cc_] < v:
                                lum[rr_, cc_], col[rr_, cc_], ov[rr_, cc_] = v, tint, CH[ch_]
        return np.clip(lum, 0, 1), col, ov


    # ------------------------------------------------------------- heart
    def _heart_field(self, scale):
        hx = self.X / scale
        hy = -self.Y / scale + 0.13
        return (hx ** 2 + hy ** 2 - 1) ** 3 - hx ** 2 * hy ** 3     # < 0 inside

    def _init_heart(self):
        r = np.random.default_rng(3)
        tr, tc = np.nonzero(self._heart_field(HEART_SCALE) < 0)
        m = min(650, len(tr))
        pick = r.choice(len(tr), m, replace=False)
        self.tx, self.ty = self.X[tr[pick], tc[pick]], self.Y[tr[pick], tc[pick]]
        ang, rad = r.uniform(0, 6.283, m), r.uniform(1.2, 2.4, m)
        self.sx0, self.sy0 = np.cos(ang) * rad * 1.2, np.sin(ang) * rad
        self.p_delay = r.uniform(0, 0.8, m)
        self.p_dur = r.uniform(0.9, 1.5, m)

    def heart_layer(self, t):
        R, C, a = ROWS, COLS, self.atlas
        lum = np.zeros((R, C))
        col = np.zeros((R, C, 3))
        ov = -np.ones((R, C), int)
        if t < T_HEART0:
            return lum, col, ov

        # soft pink glow + scan-lines behind the heart
        fa = float(smooth(HEART_FILL[0], HEART_FILL[1], t))
        glow = np.exp(-((self.X / 0.62) ** 2 + (self.Y / 0.55) ** 2)) * 0.07 * fa
        lum = glow * (0.6 + 0.4 * (self.rr % 2))
        col[:] = (0.95, 0.25, 0.45)

        # particles streaming in from space
        pr = smooth(T_HEART0 + self.p_delay, T_HEART0 + self.p_delay + self.p_dur, t)
        e = pr
        px = lerp(self.sx0, self.tx, e)
        py = lerp(self.sy0, self.ty, e)
        ang = (1 - pr) * 1.2
        qx = px * np.cos(ang) - py * np.sin(ang)
        qy = px * np.sin(ang) + py * np.cos(ang)
        cc = ((qx * self.H / 2 + self.W / 2) / a.cw).astype(int)
        rr = ((qy * self.H / 2 + self.H / 2) / a.ch).astype(int)
        ok = (cc >= 0) & (cc < C) & (rr >= 0) & (rr < R) & (pr > 0)
        cc, rr, pp = cc[ok], rr[ok], pr[ok]
        lum[rr, cc] = 0.35 + 0.65 * pp
        col[rr, cc] = (np.array([1.0, 1.0, 1.0])[None, :] * (1 - pp)[:, None]
                       + np.array([1.0, 0.55, 0.65])[None, :] * pp[:, None])
        ov[rr, cc] = np.where(pp < 0.4, CH["."], np.where(pp < 0.85, CH["+"], CH["*"]))

        # the shaded heart itself (dissolves in and stays)
        if fa > 0:
            f = self._heart_field(HEART_SCALE)
            inside = f < 0
            h = np.clip(-f, 0, 1) ** 0.33
            gy, gx = np.gradient(h)
            nx, ny = -gx / a.cw * 140, -gy / a.ch * 140
            nz = np.ones_like(h)
            nn = np.sqrt(nx * nx + ny * ny + nz * nz)
            nx, ny, nz = nx / nn, ny / nn, nz / nn
            L = np.array([-0.45, -0.55, 0.70]); L /= np.linalg.norm(L)
            Hv = L + np.array([0, 0, 1.0]); Hv /= np.linalg.norm(Hv)
            diff = np.clip(nx * L[0] + ny * L[1] + nz * L[2], 0, 1)
            spec = np.clip(nx * Hv[0] + ny * Hv[1] + nz * Hv[2], 0, 1) ** 25
            hl = np.clip(0.55 + 0.45 * diff + 0.3 * spec, 0, 1) * (0.88 + 0.12 * (self.rr % 2))
            show = inside & (hash2(self.cc * 3.1 + 7, self.rr * 5.3) < fa)
            base = np.array([0.95, 0.20, 0.36])[None, None, :]
            hcol = lerp(base, np.array([1.0, 0.78, 0.84])[None, None, :],
                        np.clip(spec * 1.3, 0, 1)[..., None])
            lum = np.where(show, hl, lum)
            col = np.where(show[..., None], hcol, col)
            ov = np.where(show, -1, ov)
        return np.clip(lum, 0, 1), col, ov

    # -------------------------------------------------------------- frame
    def render(self, t):
        t = t % LOOP
        open_ = smooth(0.3, 2.3, t)
        open_ *= 1 - 0.9 * math.exp(-((t - 4.0) / 0.08) ** 2)        # a blink

        u = float(np.clip((t - T_DIVE0) / (T_DIVE1 - T_DIVE0), 0, 1))
        ease = u * u * (3 - 2 * u)
        zoom = math.exp(ease * math.log(ZOOM_MAX))
        damp = 1 - float(smooth(0, 0.5, u))
        look = np.array([0.18 * math.sin(t * 0.9), 0.04 * math.sin(t * 0.7)]) * damp
        w = float(smooth(0, 0.45, u))
        center = look * w
        pupil = 0.11 + 0.03 * math.sin(t * 2.3) * damp + 0.07 * ease

        lum, col = self.eye_layer(zoom, center, look, pupil, open_)
        idx = None

        space_on = float(smooth(0.55, 0.9, u)) if t < T_DIVE1 else 1.0
        if space_on > 0:
            ts = max(0.0, t - (T_DIVE0 + 0.55 * (T_DIVE1 - T_DIVE0)))
            sl, sc, ov = self.space_layer(ts, space_on, t)
            use = sl > lum
            lum = np.where(use, sl, lum)
            col = np.where(use[..., None], sc, col)
        else:
            ov = -np.ones((ROWS, COLS), int)

        if t >= T_HEART0:
            hl, hc, ho = self.heart_layer(t)
            use = hl > 0.03
            lum = np.where(use, hl, lum)
            col = np.where(use[..., None], hc, col)
            ov = np.where(use, ho, ov)

        # ascii shimmer so the glyphs feel alive
        frame = int(t * 12)
        lum = np.clip(lum + (hash2(self.cc * 7.0 + frame * 17.0, self.rr * 13.0) - 0.5) * 0.06, 0, 1)

        idx = np.clip((lum ** 0.9 * (N_RAMP - 1)).astype(int), 0, N_RAMP - 1)
        idx = np.where(ov >= 0, ov, idx)

        rgb = col * (0.35 + 0.9 * lum)[..., None]
        vig = 1 - 0.35 * np.clip(np.hypot(self.X / 1.4, self.Y) , 0, 1) ** 2
        rgb *= vig[..., None]
        fade = float(smooth(0, 0.4, t)) * (1 - float(smooth(T_FADE0, LOOP - 0.2, t)))
        return self.atlas.compose(idx, rgb * fade)


# --------------------------------------------------------------------- app
def preview(folder):
    import os
    os.makedirs(folder, exist_ok=True)
    sc = Scene()
    for t in (5.3, 5.9, 6.5, 7.1, 7.8, 8.6, 10.0, 14.0):
        Image.fromarray(sc.render(t)).save(f"{folder}/t_{t:05.2f}.png")
    print("saved previews to", folder)


def main():
    import tkinter as tk
    from PIL import ImageTk

    sc = Scene()
    root = tk.Tk()
    root.title("Eye -> Space")
    root.configure(bg="black")
    root.resizable(False, False)
    label = tk.Label(root, bd=0, bg="black")
    label.pack()

    state = {"t0": time.time(), "paused_at": None}

    def tick():
        if state["paused_at"] is None:
            t = time.time() - state["t0"]
            photo = ImageTk.PhotoImage(Image.fromarray(sc.render(t)))
            label.configure(image=photo)
            label.image = photo
        root.after(int(1000 / FPS), tick)

    def toggle(_=None):
        if state["paused_at"] is None:
            state["paused_at"] = time.time()
        else:
            state["t0"] += time.time() - state["paused_at"]
            state["paused_at"] = None

    def restart(_=None):
        state["t0"], state["paused_at"] = time.time(), None

    root.bind("<space>", toggle)
    root.bind("r", restart)
    root.bind("<Escape>", lambda e: root.destroy())
    root.bind("q", lambda e: root.destroy())
    tick()
    root.mainloop()


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--preview":
        preview(sys.argv[2])
    else:
        main()