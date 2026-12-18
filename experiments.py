"""
Measure how well 0, 1 and 2 neurons ride. Prints the tables in README.md.

    python experiments.py            # everything, about 10 minutes
    python experiments.py speed turn # only some: speed turn layout noise gains
                                     # retune limit countersteer reach
"""

import argparse
import contextlib
import io
from multiprocessing import Pool

import bike_demo as demo
from paths import never_fall

LAYOUT_SIZES = [12 + 0.5 * i for i in range(17)]  # 12 to 20 m
SPACINGS = [2.0, 2.5, 3.0, 3.5, 4.0]
NOISE = [(0.0005, 0.0001), (0.005, 0.0005), (0.02, 0.002)]  # heading, lean
GAINS = [(c1, c2, c3) for c1 in (-0.4, -0.6, -0.8, -1.0, -1.3)
         for c2, c3 in ((5, 5), (10, 5), (10, 10), (10, 20), (20, 20), (5, 10))]


class HeadingStep:
    """Ride straight for 5 s, then ask for a new heading."""

    def __init__(self, angle):
        self.angle, self.calls = angle, 0

    def desired_heading(self, pos):
        self.calls += 1
        return self.angle if self.calls > 5 * 240 else 0.0


def heading_ride(job):
    neurons, speed, angle, seconds = job
    with contextlib.redirect_stdout(io.StringIO()):
        n = sum(1 for _ in demo.ride(neurons, HeadingStep(angle),
                                     wheel_speed=speed, max_time=seconds))
    return n >= int(seconds * 240), n / 240


def path_ride(job):
    neurons, size, spacing, kwargs = job
    planner = demo.WaypointPlanner(never_fall(size, spacing))
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in demo.ride(neurons, planner, **kwargs):
            pass
    return planner.done


def outcome(result):
    ok, seconds = result
    return "ok" if ok else f"fell at {seconds:.1f} s"


def table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|" + " --- |" * len(header))
    for row in rows:
        print("| " + " | ".join(str(c) for c in row) + " |", flush=True)


def speed(pool):
    print("\n### Riding straight for 20 s, by rear wheel speed\n")
    speeds = [2, 3, 4, 5, 7, 10, 15]
    res = pool.map(heading_ride, [(n, w, 0.0, 20.0) for w in speeds
                                  for n in (0, 1, 2)], 1)
    table(["wheel speed (rad/s)", "0 neurons", "1 neuron", "2 neurons"],
          [[w] + [outcome(x) for x in res[3 * i:3 * i + 3]]
           for i, w in enumerate(speeds)])


def turn(pool):
    print("\n### One sudden change of heading, at 5 s\n")
    degrees = [30, 60, 90, 120, 150, 180]
    res = pool.map(heading_ride, [(n, 5.0, d * demo.math.pi / 180, 25.0)
                                  for d in degrees for n in (1, 2)], 1)
    table(["turn", "1 neuron", "2 neurons"],
          [[f"{d} deg"] + [outcome(x) for x in res[2 * i:2 * i + 2]]
           for i, d in enumerate(degrees)])


def layout(pool):
    print("\n### Finished rides by letter size, over "
          f"{len(SPACINGS)} waypoint spacings ({SPACINGS[0]}-{SPACINGS[-1]} m)\n")
    res = iter(pool.map(path_ride, [(n, s, g, {}) for s in LAYOUT_SIZES
                                    for n in (1, 2) for g in SPACINGS], 1))
    rows, total = [], [0, 0]
    for s in LAYOUT_SIZES:
        row = [s]
        for k in range(2):
            ok = sum(next(res) for _ in SPACINGS)
            total[k] += ok
            row.append(f"{ok}/{len(SPACINGS)}")
        rows.append(row)
    n = len(SPACINGS) * len(LAYOUT_SIZES)
    rows.append(["**total**"] + [f"**{t}/{n}**" for t in total])
    table(["letter size (m)", "1 neuron", "2 neurons"], rows)


def noise(pool, rides=20):
    print(f"\n### Finished rides with sensor noise ({rides} per noise level, "
          f"{len(NOISE)} levels)\n")
    sizes = [14, 15, 16, 17, 18, 20]
    jobs = [(n, s, 3.0, dict(heading_noise=h, lean_noise=l, seed=seed))
            for s in sizes for n in (1, 2) for h, l in NOISE
            for seed in range(rides)]
    res, k = pool.map(path_ride, jobs, 1), rides * len(NOISE)
    table(["letter size (m)", "1 neuron", "2 neurons"],
          [[s] + [f"{sum(res[(2 * i + j) * k:(2 * i + j + 1) * k])}/{k}"
                  for j in (0, 1)] for i, s in enumerate(sizes)])


def gains(pool):
    print(f"\n### Gain settings that finish, out of {len(GAINS)}\n")
    sizes, k = [14, 16, 18, 20], len(GAINS)
    jobs = [(n, s, 3.0, dict(gains=dict(c1=a, c2=b, c3=c)))
            for s in sizes for n in (1, 2) for a, b, c in GAINS]
    res = pool.map(path_ride, jobs, 1)
    table(["letter size (m)", "1 neuron", "2 neurons"],
          [[s] + [f"{sum(res[(2 * i + j) * k:(2 * i + j + 1) * k])}/{k}"
                  for j in (0, 1)] for i, s in enumerate(sizes)])
    best = [g for g, ok in zip(GAINS, res[:k]) if ok]
    print(f"\n1 neuron finishes 14 m with (c1, c2, c3) = {best}")


def retune(pool, rides=20):
    print("\n### Softer heading gain: finished rides\n")
    c1s, rows = [-0.5, -0.6, -0.7, -1.0], []
    for c1 in c1s:
        row = [c1]
        for n in (1, 2):
            g = dict(gains=dict(c1=c1))
            jobs = [(n, s, d, g) for s in LAYOUT_SIZES for d in SPACINGS]
            row.append(f"{sum(pool.map(path_ride, jobs, 1))}/{len(jobs)}")
            jobs = [(n, 14, 3.0, dict(g, heading_noise=h, lean_noise=l, seed=i))
                    for h, l in NOISE for i in range(rides)]
            row.append(f"{sum(pool.map(path_ride, jobs, 1))}/{len(jobs)}")
        rows.append(row)
    table(["c1", "1 neuron, layouts", "1 neuron, 14 m + noise",
           "2 neurons, layouts", "2 neurons, 14 m + noise"], rows)


def asked_lean(neurons, c1, degrees):
    """Lean (deg) the controller asks for at a given heading error."""
    x = abs(c1) * demo.math.radians(degrees)
    return demo.math.degrees(
        demo.sigmoid(x) - 0.5 if neurons == 2 else 0.25 * x)


def turn_ride(job):
    neurons, c1, degrees = job
    with contextlib.redirect_stdout(io.StringIO()):
        n = sum(1 for _ in demo.ride(
            neurons, HeadingStep(demo.math.radians(degrees)),
            gains=dict(c1=c1), max_time=25.0))
    return n >= 25 * 240


def limit(pool):
    print("\n### The first sudden turn that ends in a fall, and the lean it asks "
          "for\n")
    rows, turns = [], list(range(30, 180, 3)) + [179]
    for n in (1, 2):
        for c1 in (-0.6, -0.8, -1.0, -1.3, -1.6, -2.0):
            ok = pool.map(turn_ride, [(n, c1, d) for d in turns], 1)
            k = ok.index(False) if False in ok else None
            rows.append([n, c1] + (
                ["none", f"(max {asked_lean(n, c1, 179):.1f} deg)"]
                if k is None else
                [f"{turns[k]} deg", f"{asked_lean(n, c1, turns[k]):.1f} deg"]))
    table(["neurons", "c1", "first fall", "lean asked for"], rows)


def countersteer(pool):
    print("\n### Two neurons asked to turn 30 deg left (left is +; a left lean "
          "is -)\n")
    states = list(demo.ride(2, HeadingStep(demo.math.radians(30)), max_time=7))
    deg = demo.math.degrees
    rows = []
    for after in (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0):
        s = states[1200 + round(after * 240)]
        rows.append([after, f"{s['tau']:+.1f}", f"{deg(s['joints'][0]):+.1f}",
                     f"{deg(s['lean']):+.1f}", f"{deg(s['yaw']):+.1f}"])
    table(["s after request", "torque (Nm)", "handlebar (deg)", "lean (deg)",
           "heading (deg)"], rows)


def reach_ride(job):
    neurons, size, reach = job
    planner = demo.WaypointPlanner(never_fall(size), reach)
    last, skip, error = 1, 0, 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        for s in demo.ride(neurons, planner):
            if s["index"] - last > skip:
                skip, error = s["index"] - last, abs(s["error"])
            last = s["index"]
    return planner.done, skip, demo.math.degrees(error)


def reach(pool):
    print("\n### Planner reach, and the largest jump in waypoints\n")
    jobs = [(n, size, d) for size in (14, 15) for d in (2.5, 3.0, 3.5, 4.0)
            for n in (1, 2)]
    res, rows = pool.map(reach_ride, jobs, 1), []
    for i in range(0, len(jobs), 2):
        cells = []
        for done, skip, error in res[i:i + 2]:
            cells.append(("finished" if done else "fell")
                         + (f" (jumped {skip}, to {error:.0f} deg)"
                            if skip > 2 else ""))
        rows.append([jobs[i][1], jobs[i][2]] + cells)
    table(["letter size (m)", "reach (m)", "1 neuron", "2 neurons"], rows)


TESTS = {f.__name__: f
         for f in (speed, turn, layout, noise, gains, retune, limit,
                   countersteer, reach)}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tests", nargs="*", default=[], metavar="test",
                    help=" ".join(TESTS))
    names = ap.parse_args().tests or list(TESTS)
    if set(names) - set(TESTS):
        ap.error(f"choose from: {' '.join(TESTS)}")
    with Pool() as pool:
        for name in names:
            TESTS[name](pool)
