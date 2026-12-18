"""
Render the car from car_demo.py in the style of record_video.py --compare.

    python record_car_video.py [out.mp4]

One test drive, three ways to work out where the car went. Each row shows the
car where the estimate puts it, the estimated path over the real one, and what
the neurons contribute. The drive shown is the one closest to the median errors.
"""

import argparse
import math

import numpy as np
import pybullet as p
import pybullet_data
from PIL import Image, ImageDraw

import car_demo as car
import record_video as rv
from paths import resample

RATE = 60  # states per second, interpolated from the 20 Hz drive
BLUE, ORANGE, TYRE = (0.11, 0.2, 0.58, 1), (0.95, 0.6, 0.15, 1), (0.1, 0.1, 0.1, 1)
GLASS = (0.75, 0.85, 0.92, 1)
GHOST_GAP = 4.0  # m; show the real car too once the estimate is this far off
STRIP = 160  # pieces of real path drawn on the road around the car
HIDDEN = (0, 0, -100)


def estimates(train, tests):
    """Picks a typical drive. Returns its signals for each way to estimate."""
    scratch, _, fix = car.train_neurons(train)

    def rows(v, w):
        x, base = car.features(v, w), car.physics(v, w)
        alone = [car.neurons(q, x) for q in scratch.reshape(2, -1)]
        change = [car.neurons(q, x) for q in fix.reshape(2, -1)]
        return [("0 neurons: physics only", base, []),
                ("2 neurons, no physics", sum(alone), np.degrees(alone)),
                ("physics + 2 neurons", base * (1 + sum(change)),
                 100 * np.array(change))]

    def truth(v, w):
        return car.path(v, car.true_yaw_rate(v, car.steering_curve(w)))

    errors = np.array([[car.gaps(truth(v, w), car.path(v, rate))[0]
                        for _, rate, _ in rows(v, w)] for v, w in tests])
    typical = np.median(errors, axis=0)
    pick = int(np.abs(np.log(errors / typical)).sum(axis=1).argmin())
    print(f"Median path errors {np.round(typical, 1)} m; showing drive "
          f"{pick + 1} with {np.round(errors[pick], 1)} m")
    v, w = tests[pick]
    return v, w, truth(v, w), rows(v, w)


def to_states(v, w, result, rate, contributions):
    """Interpolates one estimate to RATE, as a list of dicts."""
    positions, heading = result
    t = np.arange(len(v)) * car.DT
    fine = np.arange(0, t[-1], 1 / RATE)
    columns = {"x": positions[:, 0], "y": positions[:, 1], "yaw": heading,
               "v": v, "wheel": w, "rate": np.degrees(rate)}
    columns.update({f"n{i + 1}": c for i, c in enumerate(contributions)})
    columns = {k: np.interp(fine, t, c).tolist() for k, c in columns.items()}
    states = [dict(zip(columns, values)) for values in zip(*columns.values())]
    for s in states:
        s["pos"] = (s["x"], s["y"], 0.0)
    return states


class Car:
    """A car made of boxes and cylinders, with front wheels that steer."""

    def __init__(self, color):
        def box(half, rgba):
            return p.createVisualShape(p.GEOM_BOX, halfExtents=half,
                                       rgbaColor=rgba)

        tyre = p.createVisualShape(p.GEOM_CYLINDER, radius=0.34, length=0.24,
                                   rgbaColor=TYRE)
        # (shape, position from the rear axle, is a wheel, steers)
        specs = [(box([2.1, 0.88, 0.27], color), (1.35, 0, 0.62), 0, 0),
                 (box([1.05, 0.76, 0.25], GLASS), (1.1, 0, 1.12), 0, 0),
                 (box([0.95, 0.78, 0.04], color), (1.1, 0, 1.4), 0, 0)]
        specs += [(tyre, (x, y, 0.34), 1, x > 0)
                  for x in (0, car.WHEELBASE) for y in (-0.82, 0.82)]
        self.parts = [(p.createMultiBody(0, -1, shape), *rest)
                      for shape, *rest in specs]

    def place(self, x, y, yaw, road_angle):
        c, s = math.cos(yaw), math.sin(yaw)
        for body, (px, py, pz), wheel, steers in self.parts:
            turn = yaw + (road_angle if steers else 0)
            p.resetBasePositionAndOrientation(
                body, (x + c * px - s * py, y + s * px + c * py, pz),
                p.getQuaternionFromEuler((math.pi / 2 if wheel else 0, 0, turn)))

    def hide(self):
        for body, *_ in self.parts:
            p.resetBasePositionAndOrientation(body, HIDDEN, (0, 0, 0, 1))


class Scene:
    def __init__(self, real_path):
        p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        self.ground = p.loadURDF("plane100.urdf")
        self.estimate, self.real = Car(BLUE), Car(ORANGE)
        # The real path as short pieces, reused for whatever is in view.
        q = np.array(resample(real_path, 1.5) + [real_path[-1]])
        self.middle = (q[1:] + q[:-1]) / 2
        step = q[1:] - q[:-1]
        self.angle = np.arctan2(step[:, 1], step[:, 0])
        shape = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.85, 0.3, 0.01],
                                    rgbaColor=ORANGE)
        self.strip = [p.createMultiBody(0, -1, shape) for _ in range(STRIP)]

    def render(self, state, real, cam_yaw, w, h):
        x, y = state["x"], state["y"]
        road = float(car.steering_curve(state["wheel"]))
        p.resetBasePositionAndOrientation(
            self.ground, (20 * round(x / 20), 20 * round(y / 20), 0),
            (0, 0, 0, 1))
        self.estimate.place(x, y, state["yaw"], road)
        if math.hypot(x - real["x"], y - real["y"]) > GHOST_GAP:
            self.real.place(real["x"], real["y"], real["yaw"], road)
        else:
            self.real.hide()
        near = np.argsort(np.hypot(*(self.middle - (x, y)).T))[:STRIP]
        for body, i in zip(self.strip, near):
            p.resetBasePositionAndOrientation(
                body, (*self.middle[i], 0.02),
                p.getQuaternionFromEuler((0, 0, self.angle[i])))
        c, s = math.cos(state["yaw"]), math.sin(state["yaw"])
        look = dict(state, pos=(x + 1.3 * c, y + 1.3 * s, 0))
        return rv.camera(look, cam_yaw, w, h, distance=12, pitch=-22)


def activations(d, box, states, now, scales, unit):
    x0, y0, x1, y1 = box
    s = states[now]
    d.text((x0, y0 + 12), f"speed {3.6 * s['v']:.0f} km/h  "
           f"wheel {s['wheel']:+.0f}°", font=rv.F_TINY, fill=rv.DARK, anchor="lm")
    y0 += 32
    if not scales:
        d.text((x0, y0 + 18), "no neurons", font=rv.F_NODE, fill=rv.GREY,
               anchor="lm")
        d.text((x0, y0 + 52), f"turning {s['rate']:+.0f} °/s", font=rv.F_TEXT,
               fill=rv.DARK, anchor="lm")
        rv.trace(d, (x0, y0 + 78, x1, y0 + 190), states, now, "rate", 40,
                 rv.GREY, RATE)
        return
    half = (y1 - y0 - 10) // 2
    for i, scale in enumerate(scales):
        key, top = f"n{i + 1}", y0 + i * (half + 10)
        rv.node(d, x0 + 34, top + 34, s[key] / scale, str(i + 1))
        name, suffix = unit
        d.text((x0 + 82, top + 18), name, font=rv.F_SMALL, fill=rv.GREY,
               anchor="lm")
        d.text((x0 + 82, top + 50), f"{s[key]:+.0f}{suffix}", font=rv.F_TEXT,
               fill=rv.DARK, anchor="lm")
        rv.trace(d, (x0, top + 78, x1, top + half), states, now, key, scale,
                 rv.DARK, RATE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="car_demo.mp4")
    ap.add_argument("--speedup", type=int, default=5)
    ap.add_argument("--realtime", type=float, default=3.0)
    args = ap.parse_args()

    v, w, truth, rows = estimates(*car.drives())
    real = to_states(v, w, truth, np.zeros_like(v), [])
    real_path = truth[0][::6].tolist() + [truth[0][-1].tolist()]
    row_h = (rv.H - 84 - 84) // len(rows) - 44
    results = [car.path(v, rate) for _, rate, _ in rows]
    bounds = np.concatenate([truth[0]] + [r[0] for r in results]).tolist()
    views = []
    for (name, rate, parts), result in zip(rows, results):
        views.append({
            "name": name, "yaw": -55.0, "shown": 0,
            "states": to_states(v, w, result, rate, parts),
            "scales": [np.abs(c).max() for c in parts],
            "unit": (("adds to turning", " °/s") if "no physics" in name
                     else ("changes turning by", " %")),
            "map": rv.Map(real_path, rv.MAP_W, row_h, planned_line=True,
                          bounds=bounds),
        })
    scene = Scene(real_path)
    ffmpeg, frames, step, last = rv.open_ffmpeg(args.out), 0, 0, len(real) - 1
    while True:
        speed = 1 if step / RATE < args.realtime else args.speedup
        img = Image.new("RGB", (rv.W, rv.H), rv.PAPER)
        d = ImageDraw.Draw(img)
        d.text((24, 42), "Where did the car go?", font=rv.F_TITLE, fill=rv.DARK,
               anchor="lm")
        d.text((rv.W - 24, 42), f"t = {step / RATE:.0f} s    "
               + (f"{speed}x" if speed > 1 else "real time"),
               font=rv.F_TEXT, fill=rv.DARK, anchor="rm")
        for i, r in enumerate(views):
            top = 84 + i * (row_h + 44)
            y, state = top + 40, r["states"][step]
            for s in r["states"][r["shown"]:step + 1]:
                r["map"].trail(s["pos"])
            r["shown"] = step + 1
            r["yaw"] = rv.follow(r["yaw"], state, speed)
            img.paste(scene.render(state, real[step], r["yaw"], rv.VIEW_W,
                                   row_h), (0, y))
            img.paste(r["map"].render(state["pos"]), (rv.VIEW_W, y))
            left = rv.VIEW_W + rv.MAP_W + 10
            activations(d, (left, y, rv.W - 20, y + row_h - 8), r["states"],
                        step, r["scales"], r["unit"])
            d.line((0, top, rv.W, top), fill=rv.DOT)
            d.text((24, top + 21), r["name"], font=rv.F_NODE, fill=rv.DARK,
                   anchor="lm")
            off = math.dist(state["pos"], real[step]["pos"])
            d.text((left - 20, top + 21), f"off by {off:.0f} m",
                   font=rv.F_NODE, anchor="rm",
                   fill=rv.RED if off > 20 else rv.DARK)
            d.text((left, top + 21), f"last {rv.TRACE_SECONDS} s",
                   font=rv.F_SMALL, fill=rv.GREY, anchor="lm")
        y = rv.H - 58
        d.line((24, y, 64, y), fill=rv.PLANNED, width=8)
        d.text((74, y), "real path", font=rv.F_SMALL, fill=rv.DARK, anchor="lm")
        d.line((200, y, 240, y), fill=rv.INK, width=4)
        d.text((250, y), "estimated", font=rv.F_SMALL, fill=rv.DARK, anchor="lm")
        d.text((rv.W - 24, y), "Same drive, same speed and steering signals.",
               font=rv.F_SMALL, fill=rv.DARK, anchor="rm")
        d.text((rv.W - 24, rv.H - 24), "Simulated car with invented tyre slip. "
               "Neurons trained on a different drive.", font=rv.F_SMALL,
               fill=rv.GREY, anchor="rm")
        repeat = 2 * rv.FPS if step == last else 1
        for _ in range(repeat):
            ffmpeg.stdin.write(img.tobytes())
        frames += repeat
        if step == last:
            break
        step = min(last, step + RATE // rv.FPS * speed)
    p.disconnect()
    rv.finish(ffmpeg, args.out, frames)


if __name__ == "__main__":
    main()
