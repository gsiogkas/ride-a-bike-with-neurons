"""
Render the bicycle writing "never fall" to an mp4 (1080x1350, for LinkedIn).

    python record_video.py [out.mp4]
    python record_video.py --compare [out.mp4]   # 0 vs 1 vs 2 neurons
    python record_video.py --compare --c1 -0.6   # gentler: 1 neuron finishes

Needs ffmpeg on the PATH and Pillow. Shows the uncontrolled bike falling in
real time, then the two-neuron ride: real time at first, then sped up.
--compare shows the riders at the same moment, each bike next to its trajectory
(drawn over the planned path) and the activations of its neurons.
"""

import argparse
import math
import subprocess

import pybullet as p
from PIL import Image, ImageDraw, ImageFont

import bike_demo as demo
from paths import PATHS

W, H, FPS = 1080, 1350, 30
VIEW_H = 520  # 3D view
MAP_TOP, MAP_H = 730, 620
VIEW_W, MAP_W = 350, 390  # --compare: columns; activations get the rest
TRACE_SECONDS = 20
TORQUE_SCALE = 2.0  # Nm at the edge of a trace
PAPER, INK, GREY = (250, 247, 240), (28, 52, 148), (120, 120, 125)
DARK, RED, DOT = (30, 32, 40), (200, 60, 40), (170, 165, 155)
PLANNED = (240, 196, 120)
DT = 1 / 240
FONT_DIR = "/usr/share/fonts/liberation/LiberationSans-"


def font(size, style="Regular"):
    try:
        return ImageFont.truetype(f"{FONT_DIR}{style}.ttf", size)
    except OSError:  # not installed here: use Pillow's built-in font
        return ImageFont.load_default(size)


F_TITLE, F_TEXT, F_SMALL = font(46, "Bold"), font(30), font(24)
F_NODE, F_TINY = font(26, "Bold"), font(21)


def camera(state, cam_yaw, w=W, h=VIEW_H, distance=3.6, pitch=-14):
    x, y, _ = state["pos"]
    view = p.computeViewMatrixFromYawPitchRoll([x, y, 0.65], distance, cam_yaw,
                                               pitch, 0, 2)
    proj = p.computeProjectionMatrixFOV(38, w / h, 0.1, 150)
    _, _, rgba, _, _ = p.getCameraImage(
        w, h, view, proj, lightDirection=[4, -3, 10],
        renderer=p.ER_TINY_RENDERER)
    return Image.frombytes("RGBA", (w, h), bytes(rgba)).convert("RGB")


class Map:
    """Top-down view, drawn at 2x and shrunk so that lines are smooth."""

    def __init__(self, waypoints, w=W, h=MAP_H, planned_line=False,
                 bounds=None):
        """`bounds`: points that must fit, if not just the waypoints."""
        xs, ys = zip(*(waypoints if bounds is None else bounds))
        margin = 8
        self.w, self.h = w, h
        self.s = 2 * min(w / (max(xs) - min(xs) + 2 * margin),
                         h / (max(ys) - min(ys) + 2 * margin))
        self.cx, self.cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        self.img = Image.new("RGB", (2 * w, 2 * h), PAPER)
        self.draw = ImageDraw.Draw(self.img)
        self.width = 5 if planned_line else 8
        if planned_line:
            self.draw.line([self.xy(q) for q in waypoints], fill=PLANNED,
                           width=14, joint="curve")
        else:
            for q in waypoints:
                self.dot(self.draw, q, 4, DOT)
        self.last = waypoints[0]

    def xy(self, q):
        return (self.w + (q[0] - self.cx) * self.s,
                self.h - (q[1] - self.cy) * self.s)

    def dot(self, draw, q, r, color):
        x, y = self.xy(q)
        draw.ellipse((x - r, y - r, x + r, y + r), fill=color)

    def trail(self, pos):
        if math.dist(pos[:2], self.last) > 0.3:
            self.draw.line([self.xy(self.last), self.xy(pos)], fill=INK,
                           width=self.width)
            self.dot(self.draw, pos, self.width / 2 - 0.5, INK)
            self.last = pos[:2]

    def render(self, pos, crashed=False):
        img = self.img.copy()
        draw = ImageDraw.Draw(img)
        if crashed:
            x, y = self.xy(pos)
            for k in (-1, 1):
                draw.line((x - 20, y - 20 * k, x + 20, y + 20 * k), fill=RED,
                          width=10)
        else:
            self.dot(draw, pos, 13, RED)
        return img.resize((self.w, self.h), Image.LANCZOS)


def node(d, x, y, value, label):
    """A neuron: fills blue for left/negative, red for right/positive."""
    v = max(-1.0, min(1.0, value))
    tint = RED if v > 0 else INK
    fill = tuple(round(a + (b - a) * abs(v)) for a, b in zip(PAPER, tint))
    d.ellipse((x - 34, y - 34, x + 34, y + 34), fill=fill, outline=DARK, width=3)
    d.text((x, y), label, font=F_NODE, fill=DARK if abs(v) < 0.5 else PAPER,
           anchor="mm")


def arrow(d, x0, x1, y):
    d.line((x0, y, x1, y), fill=DARK, width=3)
    d.polygon([(x1, y), (x1 - 12, y - 7), (x1 - 12, y + 7)], fill=DARK)


def compose(view, the_map, state, neurons, speed, caption):
    img = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(img)
    d.text((40, 48), caption, font=F_TITLE, fill=DARK, anchor="lm")
    img.paste(view, (0, 90))
    d.text((W - 24, 116), f"{speed:.0f}x" if speed > 1 else "real time",
           font=F_TEXT, fill=DARK, anchor="rm")
    d.text((24, 116), f"t = {state['t']:.0f} s", font=F_TEXT, fill=DARK,
           anchor="lm")
    y = 672
    if neurons:
        deg = math.degrees
        d.text((30, y - 16), "heading error", font=F_SMALL, fill=GREY, anchor="lm")
        d.text((30, y + 16), f"{deg(state['error']):+.0f}°", font=F_TEXT,
               fill=DARK, anchor="lm")
        arrow(d, 195, 258, y)
        node(d, 296, y, state["lean_d"] / 0.3, "1")
        arrow(d, 334, 560, y)
        d.text((445, y - 22), "desired lean", font=F_SMALL, fill=GREY, anchor="mm")
        d.text((445, y + 24), f"{deg(state['lean_d']):+.0f}°", font=F_TEXT,
               fill=DARK, anchor="mm")
        node(d, 598, y, state["tau"] / 4, "2")
        arrow(d, 636, 850, y)
        d.text((740, y - 22), "torque", font=F_SMALL, fill=GREY, anchor="mm")
        d.text((740, y + 24), f"{state['tau']:+.1f} Nm", font=F_TEXT, fill=DARK,
               anchor="mm")
        d.text((865, y), "handlebar", font=F_TEXT, fill=DARK, anchor="lm")
    else:
        d.text((W / 2, y), "Nobody is steering.", font=F_TEXT, fill=GREY,
               anchor="mm")
    img.paste(the_map, (0, MAP_TOP))
    d.text((W - 24, H - 22),
           "After M. Cook, “It Takes Two Neurons To Ride a Bicycle” (2004)",
           font=F_SMALL, fill=GREY, anchor="rm")
    return img


def open_ffmpeg(out):
    return subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt",
         "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v",
         "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags",
         "+faststart", out], stdin=subprocess.PIPE)


def follow(cam_yaw, state, speed):
    """Follow the bike's heading slowly, so time-lapse doesn't whirl."""
    goal = math.degrees(state["yaw"]) - 55
    delta = (goal - cam_yaw + 180) % 360 - 180
    return cam_yaw + delta * (0.12 if speed > 1 else 0.05)


def middle(waypoints):
    xs, ys = zip(*waypoints)
    return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2


def off_path(state, waypoints):
    """Distance from the planned path, near the current waypoint."""
    x, y, _ = state["pos"]
    i, best = state["index"], math.inf
    near = waypoints[max(0, i - 6):i + 3]
    for (ax, ay), (bx, by) in zip(near, near[1:]):
        dx, dy = bx - ax, by - ay
        w = ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)
        w = max(0.0, min(1.0, w))
        best = min(best, math.hypot(x - ax - w * dx, y - ay - w * dy))
    return best


def trace(d, box, states, now, key, scale, color, rate=240):
    """The last TRACE_SECONDS of one signal; the dashed line is zero."""
    x0, y0, x1, y1 = box
    mid = (y0 + y1) / 2
    d.rectangle(box, fill=(255, 255, 255), outline=DOT)
    for x in range(x0 + 4, x1 - 4, 12):
        d.line((x, mid, x + 5, mid), fill=DOT)
    n = TRACE_SECONDS * rate
    pts = []
    for i in range(max(0, now - n), now + 1, rate // 20):
        v = max(-1.0, min(1.0, states[i][key] / scale))
        pts.append((x1 - (now - i) / n * (x1 - x0),
                    mid - v * ((y1 - y0) / 2 - 4)))
    if len(pts) > 1:
        d.line(pts, fill=color, width=3, joint="curve")


def activations(d, box, neurons, states, now):
    """What goes into the neurons, and what each one puts out."""
    x0, y0, x1, y1 = box
    s, deg = states[now], math.degrees

    def block(top, bottom, label, name, value, key, scale):
        node(d, x0 + 34, top + 34, s[key] / scale, label)
        d.text((x0 + 82, top + 18), name, font=F_SMALL, fill=GREY, anchor="lm")
        d.text((x0 + 82, top + 50), value, font=F_TEXT, fill=DARK, anchor="lm")
        trace(d, (x0, top + 78, x1, bottom), states, now, key, scale, DARK)

    torque = f"{s['tau']:+.1f} Nm"
    if neurons == 0:
        d.text((x0, y0 + 18), "no neurons", font=F_NODE, fill=GREY, anchor="lm")
        d.text((x0, y0 + 52), "handlebar torque: 0 Nm", font=F_SMALL,
               fill=DARK, anchor="lm")
        d.text((x0, y0 + 84), "only the rear wheel is driven", font=F_SMALL,
               fill=DARK, anchor="lm")
        trace(d, (x0, y0 + 110, x1, y0 + 190), states, now, "tau",
              TORQUE_SCALE, GREY)
        return
    d.text((x0, y0 + 12), f"heading error {deg(s['error']):+.0f}°  "
           f"lean {deg(s['lean']):+.0f}°", font=F_TINY, fill=DARK, anchor="lm")
    y0 += 32
    if neurons == 1:
        block(y0, y0 + 190, "1", "handlebar torque", torque, "tau",
              TORQUE_SCALE)
    else:
        half = (y1 - y0 - 10) // 2
        block(y0, y0 + half, "1", "desired lean", f"{deg(s['lean_d']):+.0f}°",
              "lean_d", 0.5)
        block(y0 + half + 10, y1, "2", "handlebar torque", torque, "tau",
              TORQUE_SCALE)


def compare(args):
    waypoints = PATHS["never-fall"](scale=args.letter_size)
    center = middle(waypoints)
    row_h = (H - 84 - 84) // len(args.neurons) - 44
    # Simulate first: knowing when a bike falls lets us slow down for it.
    rides = []
    for neurons in args.neurons:
        planner = demo.WaypointPlanner(waypoints)
        states = list(demo.ride(neurons, planner, center,
                                gains={"c1": args.c1}))
        errors = [off_path(s, waypoints) for s in states[::24]]
        rides.append({
            "neurons": neurons, "states": states, "shown": 0, "yaw": -55.0,
            "fell": not planner.done,
            "map": Map(waypoints, MAP_W, row_h, planned_line=True),
        })
        print(f"{neurons} neuron(s): "
              f"{'finished' if planner.done else 'fell'} at "
              f"{states[-1]['t']:.1f} s, off path: mean "
              f"{sum(errors) / len(errors):.2f} m, max {max(errors):.2f} m")

    falls = [r["states"][-1]["t"] for r in rides if r["fell"]]

    def speed_at(t):
        slow = t < args.realtime or any(-2.5 < t - f < 1.5 for f in falls)
        return 1 if slow else args.speedup

    # One client to draw all, by posing the bike from the recorded states.
    _, bike = demo.setup(gui=False, center=center)
    ffmpeg, frames, step = open_ffmpeg(args.out), 0, 0
    last_step = max(len(r["states"]) for r in rides) - 1
    title = " vs ".join(str(n) for n in args.neurons) + " neurons"
    if args.c1 != -1.0:
        title += ", retuned"
    while True:
        speed = speed_at(step * DT)
        img = Image.new("RGB", (W, H), PAPER)
        d = ImageDraw.Draw(img)
        d.text((24, 42), title, font=F_TITLE, fill=DARK, anchor="lm")
        d.text((W - 24, 42), f"t = {step * DT:.0f} s    "
               + (f"{speed}x" if speed > 1 else "real time"),
               font=F_TEXT, fill=DARK, anchor="rm")
        for row, r in enumerate(rides):
            top = 84 + row * (row_h + 44)
            now = min(step, len(r["states"]) - 1)
            ended = step >= len(r["states"]) - 1
            for s in r["states"][r["shown"]:now + 1]:
                r["map"].trail(s["pos"])
            r["shown"] = now + 1
            state = r["states"][now]
            if not ended:
                r["yaw"] = follow(r["yaw"], state, speed)
            p.resetBasePositionAndOrientation(bike, *state["base"])
            for j, angle in enumerate(state["joints"]):
                p.resetJointState(bike, j, angle)
            y = top + 40
            img.paste(camera(state, r["yaw"], VIEW_W, row_h, 4.6), (0, y))
            img.paste(r["map"].render(state["pos"], ended and r["fell"]),
                      (VIEW_W, y))
            activations(d, (VIEW_W + MAP_W + 10, y, W - 20, y + row_h - 8),
                        r["neurons"], r["states"], now)
            n = r["neurons"]
            d.line((0, top, W, top), fill=DOT)
            d.text((24, top + 21), f"{n} neuron{'' if n == 1 else 's'}",
                   font=F_NODE, fill=DARK, anchor="lm")
            if ended:
                note = "fell" if r["fell"] else "finished"
                note += f" at {state['t']:.0f} s"
            else:
                note = f"off path: {off_path(state, waypoints):.1f} m"
            d.text((VIEW_W + MAP_W - 10, top + 21), note, font=F_NODE,
                   anchor="rm", fill=RED if ended and r["fell"] else DARK)
            d.text((VIEW_W + MAP_W + 10, top + 21),
                   f"activations, last {TRACE_SECONDS} s" if n else "",
                   font=F_SMALL, fill=GREY, anchor="lm")
        y = H - 58
        d.line((24, y, 64, y), fill=PLANNED, width=8)
        d.text((74, y), "planned", font=F_SMALL, fill=DARK, anchor="lm")
        d.line((190, y, 230, y), fill=INK, width=4)
        d.text((240, y), "ridden", font=F_SMALL, fill=DARK, anchor="lm")
        d.text((W - 24, y), args.note, font=F_SMALL, fill=DARK, anchor="rm")
        d.text((W - 24, H - 24),
               "After M. Cook, “It Takes Two Neurons To Ride a Bicycle” (2004)",
               font=F_SMALL, fill=GREY, anchor="rm")
        repeat = 2 * FPS if step == last_step else 1
        for _ in range(repeat):
            ffmpeg.stdin.write(img.tobytes())
        frames += repeat
        if step == last_step:
            break
        step = min(last_step, step + round(240 / FPS) * speed)
    p.disconnect()
    finish(ffmpeg, args.out, frames)


def finish(ffmpeg, out, frames):
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise SystemExit("ffmpeg failed")
    print(f"Wrote {out}: {frames / FPS:.1f} s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?")
    ap.add_argument("--speedup", type=int, default=14)
    ap.add_argument("--realtime", type=float, default=3.0,
                    help="seconds shown in real time first")
    ap.add_argument("--compare", action="store_true",
                    help="several riders at once, with paths and activations")
    ap.add_argument("--neurons", type=int, nargs="+", choices=(0, 1, 2),
                    default=[0, 1, 2], help="--compare: which riders")
    ap.add_argument("--letter-size", type=float, default=14.0,
                    help="--compare: height of a small letter, in metres")
    ap.add_argument("--c1", type=float, default=-1.0,
                    help="--compare: heading gain, the same for every rider")
    ap.add_argument("--note", help="--compare: text at the bottom")
    args = ap.parse_args()
    retuned = args.c1 != -1.0
    args.note = args.note or (
        f"Same gains for all. Gentler heading gain: {abs(args.c1):g}, not 1."
        if retuned else "Same gains. Retuned, 1 neuron can finish too.")
    args.out = args.out or ("_vs_".join(map(str, args.neurons))
                            + ("_retuned" if retuned else "") + ".mp4"
                            if args.compare
                            else "never_fall.mp4")
    if args.compare:
        return compare(args)

    waypoints = PATHS["never-fall"]()
    center = middle(waypoints)
    ffmpeg = open_ffmpeg(args.out)
    frames = 0

    def emit(img, repeat=1):
        nonlocal frames
        for _ in range(repeat):
            ffmpeg.stdin.write(img.tobytes())
        frames += repeat

    for neurons, caption in ((0, "0 neurons"), (2, "2 neurons")):
        the_map = Map(waypoints)
        next_step, cam_yaw, img = 0, -55.0, None
        for step, state in enumerate(
                demo.ride(neurons, demo.WaypointPlanner(waypoints), center)):
            the_map.trail(state["pos"])
            if step < next_step:
                continue
            speed = 1 if state["t"] < args.realtime else args.speedup
            next_step = step + round(240 / FPS) * speed
            cam_yaw = follow(cam_yaw, state, speed)
            img = compose(camera(state, cam_yaw), the_map.render(state["pos"]),
                          state, neurons, speed, caption)
            emit(img)
        if neurons == 0:
            emit(img, FPS // 2)
        else:
            emit(img, 2 * FPS)
        print(f"{caption}: {state['t']:.1f} s simulated")

    finish(ffmpeg, args.out, frames)


if __name__ == "__main__":
    main()
