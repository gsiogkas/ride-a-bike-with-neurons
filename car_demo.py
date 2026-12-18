"""
PS: can one or two neurons also replace a car's "bicycle model"?

    python car_demo.py [out.png]

A car seen as two wheels never leans, and here nothing is being controlled: the
task is to work out where the car went from its speed and steering wheel angle.
The car, its steering curve and its tyre slip are all invented for this demo.

  Part 1: replace the steering curve (wheel angle -> road angle) with neurons.
  Part 2: the real car slips, the model does not. Let two neurons learn the yaw
          rate from scratch, or only the correction to the physics.
"""

import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DT = 0.05
WHEELBASE = 2.7  # m
FULL_LOCK = 450.0  # deg at the steering wheel
UNDERSTEER_SPEED = 25.0  # m/s; at this speed the car turns half as much
GYRO_NOISE = 0.01  # rad/s
TEST_DRIVES = 20  # tables give the median; the picture shows the first


def steering_curve(wheel_deg):
    """Invented: 18:1 around the centre, more direct towards full lock."""
    x = wheel_deg / FULL_LOCK
    return np.radians(wheel_deg / 18.0 * (1 + 0.4 * x * x))


def physics_yaw_rate(speed, road_angle):
    """Textbook kinematic single-track car, speed at the rear axle."""
    return speed * np.tan(road_angle) / WHEELBASE


def true_yaw_rate(speed, road_angle):
    """The same car with steady-state understeer."""
    return physics_yaw_rate(speed, road_angle) / (
        1 + (speed / UNDERSTEER_SPEED)**2)


def random_drive(seconds, seed):
    """Smooth random speed and steering, within 4 m/s^2 of side force."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, seconds, DT)

    def smooth(period):
        knots = np.arange(0, seconds + 2 * period, period)
        return np.interp(t, knots, rng.uniform(-1, 1, len(knots)))

    speed = 13 + 11 * smooth(15.0)
    wheel = FULL_LOCK * smooth(4.0)
    for _ in range(40):  # ease off the steering until the corner is sane
        side = np.abs(speed * true_yaw_rate(speed, steering_curve(wheel)))
        wheel = np.where(side > 4.0, wheel * 0.9, wheel)
    return speed, wheel


def drives():
    """The training drive, and the unseen test drives."""
    return random_drive(600, seed=1), [random_drive(120, seed=2 + i)
                                       for i in range(TEST_DRIVES)]


def path(speed, yaw_rate):
    heading = np.cumsum(yaw_rate) * DT
    middle = heading - yaw_rate * DT / 2
    return np.stack([np.cumsum(speed * np.cos(middle)) * DT,
                     np.cumsum(speed * np.sin(middle)) * DT], axis=1), heading


def neurons(params, inputs):
    """One layer of tanh neurons, summed. inputs: (samples, features)."""
    w = params.reshape(-1, inputs.shape[1] + 1)  # output weight, input weights
    return np.tanh(inputs @ w[:, 1:].T) @ w[:, 0]


def fit(n, inputs, predict, target, restarts=20):
    """Levenberg-Marquardt from several random starts; keeps the best."""
    rng, best = np.random.default_rng(0), (np.inf, None)
    size = n * (inputs.shape[1] + 1)
    for _ in range(restarts):
        q, damping = rng.normal(0, 1, size), 1e-2
        err = predict(neurons(q, inputs)) - target
        for _ in range(200):
            jac = np.stack([
                (predict(neurons(q + 1e-6 * e, inputs)) - target - err) / 1e-6
                for e in np.eye(size)], axis=1)
            a = jac.T @ jac
            step = np.linalg.solve(a + damping * (np.diag(np.diag(a))
                                                  + 1e-9 * np.eye(size)),
                                   -jac.T @ err)
            new = predict(neurons(q + step, inputs)) - target
            if new @ new < err @ err:
                done = err @ err - new @ new < 1e-10 * (err @ err)
                q, err, damping = q + step, new, damping / 3
                if done:
                    break
            else:
                damping *= 4
                if damping > 1e12:
                    break
        if err @ err < best[0]:
            best = err @ err, q
    return best[1]


def gaps(reference, other):
    """Largest distance apart, and largest heading difference in degrees."""
    distance = np.linalg.norm(reference[0] - other[0], axis=1).max()
    return distance, np.degrees(np.abs(reference[1] - other[1]).max())


def part_one(tests):
    grid = np.linspace(-FULL_LOCK, FULL_LOCK, 601)
    curve = steering_curve(grid)
    references = [path(v, physics_yaw_rate(v, steering_curve(w)))
                  for v, w in tests]
    print("\n### Replacing the steering curve\n")
    print("| replacement | worst road angle error | path gap, median drive | "
          "worst drive |")
    print("| --- | --- | --- | --- |")
    shown = {"steering curve": references[0][0]}
    for n in (1, 2):
        q = fit(n, grid[:, None] / FULL_LOCK, lambda y: y, curve)
        worst = np.degrees(np.abs(
            neurons(q, grid[:, None] / FULL_LOCK) - curve).max())
        results = [path(v, physics_yaw_rate(
            v, neurons(q, w[:, None] / FULL_LOCK))) for v, w in tests]
        name = f"{n} neuron{'s' if n > 1 else ''}"
        shown[name] = results[0][0]
        gap = [gaps(a, b)[0] for a, b in zip(references, results)]
        print(f"| {name} | {worst:.2f} deg | {np.median(gap):.1f} m | "
              f"{max(gap):.1f} m |")
    return shown


def features(speed, wheel):
    return np.stack([speed / 25, wheel / FULL_LOCK, np.ones_like(speed)],
                    axis=1)


def physics(speed, wheel):
    return physics_yaw_rate(speed, steering_curve(wheel))


def train_neurons(train):
    """Fits (2 neurons from scratch, 1 correcting, 2 correcting physics)."""
    noise = np.random.default_rng(1).normal(0, GYRO_NOISE, len(train[0]))
    measured = true_yaw_rate(train[0], steering_curve(train[1])) + noise
    base, x = physics(*train), features(*train)
    scratch = fit(2, x, lambda y: y, measured)
    return (scratch, *(fit(n, x, lambda y: base * (1 + y), measured)
                       for n in (1, 2)))


def part_two(train, tests):
    scratch, fix1, fix2 = train_neurons(train)
    models = {
        "physics only": physics,
        "2 neurons, no physics": lambda v, w: neurons(scratch, features(v, w)),
        "physics + 1 neuron": lambda v, w: physics(v, w) * (
            1 + neurons(fix1, features(v, w))),
        "physics + 2 neurons": lambda v, w: physics(v, w) * (
            1 + neurons(fix2, features(v, w))),
    }
    truths = [path(v, true_yaw_rate(v, steering_curve(w))) for v, w in tests]
    print("\n### A car that slips, on drives it was not trained on\n")
    print("| model | heading error, median drive | path error, median drive | "
          "worst drive |")
    print("| --- | --- | --- | --- |")
    shown = {"real car": truths[0][0]}
    for name, model in models.items():
        results = [path(v, model(v, w)) for v, w in tests]
        shown[name] = results[0][0]
        distance, heading = np.array(
            [gaps(a, b) for a, b in zip(truths, results)]).T
        print(f"| {name} | {np.median(heading):.1f} deg | "
              f"{np.median(distance):.1f} m | {distance.max():.1f} m |")
    return shown


PAPER, DARK, GREY = (250, 247, 240), (30, 32, 40), (120, 120, 125)
REFERENCE = (240, 196, 120)
COLORS = [(200, 60, 40), (28, 52, 148), (40, 130, 90)]


def font(size, style="Regular"):
    try:
        return ImageFont.truetype(
            f"/usr/share/fonts/liberation/LiberationSans-{style}.ttf", size)
    except OSError:
        return ImageFont.load_default(size)


def panel(title, paths, size=1600):
    """Paths from above; the first is the reference, drawn wide underneath."""
    img = Image.new("RGB", (size, size), PAPER)
    d = ImageDraw.Draw(img)
    d.text((60, 50), title, font=font(54, "Bold"), fill=DARK)
    points = np.concatenate(list(paths.values()))
    low, high = points.min(axis=0), points.max(axis=0)
    top, margin = 150 + 64 * len(paths), 70
    scale = min((size - 2 * margin) / (high[0] - low[0]),
                (size - top - 2 * margin) / (high[1] - low[1]))
    origin = ((size - (high[0] - low[0]) * scale) / 2,
              top + (size - top + (high[1] - low[1]) * scale) / 2)
    for i, (name, q) in enumerate(paths.items()):
        color, width = (REFERENCE, 20) if i == 0 else (COLORS[i - 1], 6)
        d.line([(origin[0] + (a - low[0]) * scale,
                 origin[1] - (b - low[1]) * scale) for a, b in q[::4]],
               fill=color, width=width, joint="curve")
        y = 160 + 64 * i
        d.line((64, y, 150, y), fill=color, width=width)
        d.text((175, y), name, font=font(42), fill=DARK, anchor="lm")
    return img


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "car_demo.png"
    train, tests = drives()
    lengths = [v.sum() * DT for v, _ in tests]
    print(f"{TEST_DRIVES} test drives of 120 s, {min(lengths):.0f} to "
          f"{max(lengths):.0f} m")
    one = part_one(tests)
    two = part_two(train, tests)
    two.pop("physics + 1 neuron")
    img = Image.new("RGB", (3200, 1600), PAPER)
    img.paste(panel("Replacing the steering curve", one), (0, 0))
    img.paste(panel("Learning the tyre slip", two), (1600, 0))
    img.resize((1600, 800), Image.LANCZOS).save(out)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
