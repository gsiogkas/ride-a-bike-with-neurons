"""Waypoints for the bicycle to chase: "never fall", as in Cook (2004), Figure 5.

Letters are control points in units of one x-height, joined by a Catmull-Rom
spline and resampled to evenly spaced waypoints.
"""

import math

# Each letter starts near (0, 0.1) and ends at (advance, ~0.1).
LETTERS = {
    "n": ([(0.15, 0.55), (0.42, 0.98), (0.68, 0.75), (0.72, 0.3), (0.92, 0.0),
           (1.12, 0.3), (1.2, 0.75), (1.46, 1.0), (1.7, 0.75), (1.74, 0.3),
           (1.98, 0.0)], 2.3),
    "e": ([(0.45, 0.42), (0.62, 0.78), (0.42, 1.02), (0.16, 0.78),
           (0.14, 0.3), (0.44, 0.0)], 0.85),
    # "v" ends high, so the following "e" has its own entry.
    "v": ([(0.15, 0.6), (0.4, 0.98), (0.64, 0.72), (0.78, 0.25), (1.0, 0.0),
           (1.2, 0.3), (1.28, 0.8), (1.1, 1.12), (0.92, 0.9), (1.15, 0.66),
           (1.5, 0.6)], 1.55),
    "E": ([(0.4, 0.6), (0.6, 0.86), (0.4, 1.08), (0.14, 0.8), (0.14, 0.3),
           (0.44, 0.0)], 0.85),
    "r": ([(0.28, 0.5), (0.4, 0.95), (0.22, 1.22), (0.02, 1.02), (0.22, 0.8),
           (0.62, 0.8), (0.82, 0.55), (0.86, 0.22), (1.1, 0.0)], 1.45),
    "f": ([(0.45, 0.6), (0.7, 1.3), (0.72, 1.85), (0.48, 2.1), (0.28, 1.7),
           (0.22, 0.8), (0.16, -0.3), (0.0, -0.95), (-0.24, -1.02),
           (-0.3, -0.65), (0.05, -0.15), (0.5, 0.15)], 0.75),
    "a": ([(0.6, 0.55), (0.86, 0.92), (0.5, 1.12), (0.06, 0.72), (0.12, 0.2),
           (0.48, 0.0), (0.82, 0.28), (0.94, 0.72), (1.12, 0.92), (1.27, 0.7),
           (1.28, 0.25), (1.5, 0.0)], 1.85),
    "l": ([(0.4, 0.6), (0.64, 1.35), (0.62, 1.9), (0.38, 2.1), (0.18, 1.7),
           (0.14, 0.9), (0.18, 0.25), (0.44, 0.0)], 0.85),
}


def _word(text, x, y):
    pts = []
    for ch in text:
        shape, advance = LETTERS[ch]
        if ch not in "E":
            pts.append((x, y + 0.12))
        pts += [(x + px, y + py) for px, py in shape]
        x += advance
    return pts, x


def _spline(ctrl, n=40):
    """Centripetal Catmull-Rom: passes through every point, no overshoot."""
    first = (2 * ctrl[0][0] - ctrl[1][0], 2 * ctrl[0][1] - ctrl[1][1])
    last = (2 * ctrl[-1][0] - ctrl[-2][0], 2 * ctrl[-1][1] - ctrl[-2][1])
    c = [first] + list(ctrl) + [last]
    out = []

    def mix(a, b, ta, tb, t):
        w = (t - ta) / (tb - ta)
        return (a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w)

    for p0, p1, p2, p3 in zip(c, c[1:], c[2:], c[3:]):
        t0 = 0.0
        t1 = t0 + math.dist(p0, p1)**0.5
        t2 = t1 + math.dist(p1, p2)**0.5
        t3 = t2 + math.dist(p2, p3)**0.5
        for i in range(n):
            t = t1 + (t2 - t1) * i / n
            a1, a2, a3 = (mix(p0, p1, t0, t1, t), mix(p1, p2, t1, t2, t),
                          mix(p2, p3, t2, t3, t))
            b1, b2 = mix(a1, a2, t0, t2, t), mix(a2, a3, t1, t3, t)
            out.append(mix(b1, b2, t1, t2, t))
    out.append(ctrl[-1])
    return out


def resample(points, spacing):
    out, since = [points[0]], 0.0
    for a, b in zip(points, points[1:]):
        seg = math.dist(a, b)
        while seg > 0 and since + seg >= spacing:
            w = (spacing - since) / seg
            a = (a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w)
            out.append(a)
            seg, since = math.dist(a, b), 0.0
        since += seg
    return out


def never_fall(scale=20.0, spacing=3.0):
    """Waypoints in metres. The first one is the origin, heading along +x."""
    top, x = _word("nevEr", 0.0, 0.0)
    # Swing round the end of "never" and sweep back to the start of line two.
    link = [(x + 0.1, 0.05), (x + 0.5, -0.2), (x + 0.45, -0.7),
            (x - 0.2, -1.0), (4.5, -1.1), (2.6, -1.25), (1.0, -1.6),
            (0.35, -2.3), (0.45, -3.1), (0.95, -3.5)]
    bottom, x = _word("fall", 1.4, -3.6)
    flourish = [(x + 0.1, -3.45), (x + 0.7, -3.2), (x + 1.3, -3.4),
                (x + 1.35, -4.0), (x + 0.85, -4.25), (x + 0.5, -3.95),
                (x + 0.8, -3.7)]
    ctrl = [(-0.6, 0.0), (-0.3, 0.0)] + top + link + bottom + flourish
    pts = resample(_spline(ctrl), spacing / scale)
    x0, y0 = pts[0]
    return [((px - x0) * scale, (py - y0) * scale) for px, py in pts]


PATHS = {"never-fall": never_fall}
