# How many neurons does it take to ride a bicycle?

Matthew Cook showed in 2004 that
[two neurons can ride a simulated bicycle](https://fermatslibrary.com/s/it-takes-two-neurons-to-ride-a-bicycle).
In 2023, [Valentin N. Hartmann replicated it in PyBullet](https://vhartmann.com/two-neurons-bike/).

**Hartmann's write-up inspired this project.** It showed that PyBullet's bicycle can
be made to ride properly, spotted that its wheels sit off centre, and had the
two-neuron controller following waypoints. The first version here started from
[that code](https://github.com/vhartman/two_neurons_bike); the simulation setup has
since been rewritten. New here are the "never fall" path, the 0, 1 and 2 neuron
comparison, the tests and the videos.

The question here comes from Cook's first footnote: would one neuron do?

Cook later answered it. Cook's
[publications page](https://www.paradise.caltech.edu/cook/papers/) says the controller was reduced "to just one neuron, and then to an
even simpler plain linear feedback system". I found no details of that work, so this repo
reproduces the idea independently and measures what the second neuron adds.

[![0, 1 and 2 neurons trying to write "never fall"](preview.gif)](0_vs_1_vs_2.mp4)

Each bicycle is asked to write "never fall" by chasing waypoints, as in the
paper's Figure 5. All three have the same speed and the same gains. Click for the
full video. With a gentler heading gain,
[one neuron finishes too](0_vs_1_vs_2_retuned.mp4).

**Short answer:** two neurons are enough, but not strictly necessary. One neuron
can balance and steer too, if it is tuned gently. The second lets the bicycle
steer harder, and so follow the path more closely, without falling.

## The controller

```
neuron 1:  desired lean = sigmoid(c1 * heading error) - 0.5
neuron 2:  torque       = c2 * (desired lean - lean) - c3 * lean rate
```

Neuron 1 turns "I should be heading that way" into "I should be leaning this
much". Neuron 2 turns the lean error into handlebar torque. In control terms this
is a heading loop around a PD loop on lean. Nothing is learned: the three
constants are set by hand (`c1 = -1`, `c2 = c3 = 10`).

| Neurons | What steers the bicycle |
| --- | --- |
| 0 | Nothing. The handlebar is free; only the rear wheel is driven. |
| 1 | Neuron 1's sigmoid is removed, so both equations collapse into one weighted sum. |
| 2 | Cook's network, as above. |

The one-neuron version uses the sigmoid's slope at zero, so for small heading
errors it is the same controller. The difference appears on large errors, where
the sigmoid caps how far the bicycle tries to lean and the single neuron does not.

### What is not counted as a neuron

- A planner picks the desired heading: aim at a waypoint, and within 4 m of it aim
  at the next one. It does not look ahead.
- A motor holds the rear wheel at constant speed (about 2.8 m/s).
- The handlebar torque is limited to 10 Nm.
- The controller is given exact heading and lean, except in the noise test.

## Run it

Needs Python 3 and, for videos, `ffmpeg`. If there is no PyBullet wheel for your
Python version, it is compiled during the install, which needs a C++ compiler.

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python bike_demo.py                                  # ride a square
python bike_demo.py --path never-fall                # write, with a live map
python bike_demo.py --path never-fall --letter-size 14 --neurons 1
python record_video.py --compare                     # 0_vs_1_vs_2.mp4
python record_video.py --compare --c1 -0.6           # 0_vs_1_vs_2_retuned.mp4
python record_video.py                               # never_fall.mp4
python experiments.py                                # the tables below (about 10 min)
```

PyBullet ships its bicycle with both wheels half a tyre width off centre. The demo
measures the wheel mesh, works out the shift (28 mm) and loads a corrected copy. The
installed package is not changed.

## Tests

`experiments.py` regenerates the tables in this section and the next. Every ride is a headless
simulation at 240 steps per second. A ride fails when the bicycle leans more than
1.2 rad (69°). "Letter size" is the height of a small letter: smaller letters mean
tighter turns.

### Can it stay up?

Riding straight for 20 s:

| Rear wheel speed (rad/s) | 0 neurons | 1 neuron | 2 neurons |
| --- | --- | --- | --- |
| 2 | fell at 2.1 s | fell at 5.7 s | fell at 5.7 s |
| 3 to 15 | fell at about 2 s | ok | ok |

One neuron is enough to balance. Neither controller copes when riding too slowly,
a limit the paper also reports.

### How sharply can it turn?

One sudden change of heading, 5 s into the ride:

| Turn | 1 neuron | 2 neurons |
| --- | --- | --- |
| 30°, 60°, 90° | ok | ok |
| 120° | fell | ok |
| 150° | fell | ok |
| 180° | fell | fell |

This is the sigmoid's contribution: it stops the bicycle from asking for a lean it
cannot recover from.

### Can it write?

Rides that finished, for 17 letter sizes and 5 waypoint spacings (2 to 4 m):

| Letter size | 1 neuron | 2 neurons |
| --- | --- | --- |
| 12 to 15.5 m | 0/40 | 29/40 |
| 16 to 18 m | 14/25 | 25/25 |
| 18.5 to 20 m | 20/20 | 20/20 |
| **All** | **34/85** | **74/85** |

### Is that luck?

The same ride with noise on the sensed heading and lean: 20 random rides at each
of 3 noise levels (up to 0.02 rad on heading and 0.002 rad on lean), with waypoints
3 m apart.

| Letter size | 1 neuron | 2 neurons |
| --- | --- | --- |
| 14 m | 0/60 | 60/60 |
| 15 m | 0/60 | **3/60** |
| 16 m | 6/60 | 60/60 |
| 17 m | 15/60 | 60/60 |
| 18 m | 60/60 | 60/60 |
| 20 m | 60/60 | 60/60 |

The 15 m row is real, and a useful warning: a single letter size proves little. The
cause is the planner, [explained below](#why-does-it-fall-at-the-v).

### Is one neuron just badly tuned?

Partly. Out of 30 combinations of `c1`, `c2` and `c3`, this many finish:

| Letter size | 1 neuron | 2 neurons |
| --- | --- | --- |
| 14 m | 4/30 | 10/30 |
| 16 m | 8/30 | 16/30 |
| 18 m | 10/30 | 14/30 |
| 20 m | 11/30 | 15/30 |

The heading gain `c1` matters most. Changing only that, over the 85 layouts and the
60 noisy 14 m rides used above:

| `c1` | 1 neuron, layouts | 1 neuron, noise | 2 neurons, layouts | 2 neurons, noise |
| --- | --- | --- | --- | --- |
| -0.5 | 83/85 | 60/60 | 81/85 | 60/60 |
| -0.6 | 81/85 | 60/60 | 84/85 | 60/60 |
| -0.7 | 69/85 | 60/60 | 83/85 | 60/60 |
| -1.0 (default) | 34/85 | 0/60 | 74/85 | 60/60 |

So at `c1 = -0.6` one neuron is about as reliable as two. A gentler gain never asks
for a dangerous lean on this path, which leaves the sigmoid little to do.

The price is accuracy. In the 14 m videos, two neurons stray 0.6 m from the path on
average with `c1 = -1`, but 1.4 m with `c1 = -0.6`. One neuron, at the only one of
those two settings where it finishes, strays 1.3 m.

## Why it works

### Why control lean?

Because lean is what turns a bicycle. In a steady turn, physics gives:

```
turning rate = (g / speed) * tan(lean)
```

Fitted to the 14 m rides, the factor is 3.3 per second, close to the 3.6 that `g /
speed` predicts. The controller never sees this formula. It only relies on "more
lean, more turn", which is why rough gains work.

This splits a hard problem into two easy ones: choose a lean from the heading error,
then hold that lean. Each is one weighted sum.

### Why does it steer the wrong way first?

Asked to turn 30° left, the two-neuron bicycle does this:

| Time after request | Handlebar | Lean | Heading |
| --- | --- | --- | --- |
| 0.1 s | 2° right | 0° | 1° left |
| 0.3 s | **4° right** | 1° left | 0° |
| 0.5 s | 1° left | 3° left | 1° right |
| 1.0 s | 11° left | 5° left | 6° left |

It steers right to move the wheels out from under itself, falls gently to the left,
then steers into the fall. This is countersteering, which real riders also do. Nobody
programmed it. It comes from neuron 2 pushing the handlebar to change the lean, not
to point the wheel.

### Why does it fall?

It asks for too much lean. Below is the smallest sudden turn that causes a fall (3°
steps), and the lean the controller asks for at that moment:

| `c1` | 1 neuron falls at | asking for | 2 neurons fall at | asking for |
| --- | --- | --- | --- | --- |
| -0.6 | 177° | 27° | never | at most 21° |
| -0.8 | 135° | 27° | never | at most 24° |
| -1.0 | 111° | 28° | 159° | 25° |
| -1.3 | 90° | 29° | 132° | 26° |
| -1.6 | 72° | 29° | 111° | 26° |
| -2.0 | 57° | 29° | 87° | 26° |

The turn that causes a fall varies from 57° to 177°, but the lean asked for is always
about 25 to 29°. That one limit explains most of the results here:

- **The sigmoid helps** because it flattens out. For the same heading error it asks
  for less lean than a straight line does.
- **A gentle gain helps one neuron** because it keeps the straight line under the
  limit too. At `c1 = -0.6`, only a near U-turn asks for too much.
- **Two neurons can still fall**, because this sigmoid flattens out at 28.6°, just
  above the limit. A lower ceiling should remove that failure; it is not tested here.

### Why does it fall at the "v"?

The planner sets a trap there. It moves on to the next waypoint when the bicycle is
within 4 m, but at 14 m letters the small loop on the "v" fits inside that distance.
So it skips 5 waypoints at once, and the target is suddenly 120° off to the side.

One neuron answers by asking for over 30° of lean, and falls a second later. Two
neurons ask for less, and recover.

At 15 m the jump is worse, 159°, and both fall. A shorter reach avoids the jump:

| Letter size | Reach | 1 neuron | 2 neurons |
| --- | --- | --- | --- |
| 14 m | 2.5 m | fell | fell |
| 14 m | 3 or 3.5 m | fell | finished |
| 14 m | 4 m | fell | finished |
| 15 m | 2.5, 3 or 3.5 m | fell | finished |
| 15 m | 4 m | fell | fell |

So the 15 m failure belongs to the planner, not to the two neurons. One neuron falls
at every reach tested: at this gain, the loops are too tight for it even without a jump.

### Why not always use a gentle gain?

Because it corrects slowly. For small errors, heading error shrinks with a time
constant of about `1 / (3.3 * 0.25 * |c1|)` seconds:

| `c1` | Time constant | Distance covered meanwhile |
| --- | --- | --- |
| -1.0 | 1.2 s | 3.4 m |
| -0.6 | 2.0 s | 5.7 m |

Features smaller than that distance get rounded off, which is why the gentle rides
look looser. The trade is neat writing against safety, and the sigmoid improves it:
firm on small errors, careful on large ones.

### What carries over

- **Pick the right variable.** Most of the work here was done by choosing to control
  lean. After that, the controller is almost trivial.
- **Limit what you ask for.** The second neuron's value is not extra computation but
  a ceiling on its request.
- **Check the layer above.** A perfectly good controller fell because its planner
  asked for something abrupt.
- **Vary the test.** One setting said "one neuron fails" and one letter size said
  "two neurons fail". Neither was the whole story.

## What this does and does not show

- It supports the paper's claim that two simple neurons suffice, in simulation.
- It does not show that two are required. In this simulation they are not, which
  agrees with Cook's later one-neuron result.
- The ingredients are not new: steering through lean, countersteering and limiting a
  command are established ideas in bicycle control.
- It says nothing about real bicycles: there is no rider, no actuator delay and no
  rough ground, and the sensing is close to ideal.

## Files

| File | Purpose |
| --- | --- |
| `bike_demo.py` | Controllers, waypoint planner, simulation and live demo |
| `paths.py` | The "never fall" waypoints |
| `record_video.py` | Renders the videos |
| `experiments.py` | Runs the tests above |
| `car_demo.py` | The car in the PS below |
| `record_car_video.py` | Renders the car video |

## Credits

- M. Cook, *It Takes Two Neurons To Ride a Bicycle* (2004):
  [annotated copy on Fermat's Library](https://fermatslibrary.com/s/it-takes-two-neurons-to-ride-a-bicycle)
- V. N. Hartmann, [Replicating "It Takes Two Neurons To Ride a
  Bicycle"](https://vhartmann.com/two-neurons-bike/) (2023) and
  [its code](https://github.com/vhartman/two_neurons_bike): the inspiration and first
  starting point, including the off-centre wheels and the centred sigmoid.
- Bicycle model from `pybullet_data`.

## PS: what about a car's "bicycle model"?

Engineers also use the name "bicycle model" for a car simplified to two wheels. It is
a different problem. That bicycle never leans and cannot fall, and here nothing is
being controlled: the task is to **estimate** where the car went from its speed and
steering wheel angle. So, can a neuron or two replace that?

```
python car_demo.py           # prints the tables, writes car_demo.png (under a minute)
python record_car_video.py   # car_demo.mp4 (a few minutes)
```

[![Three ways to estimate where the car went](car_preview.gif)](car_demo.mp4)

One drive, three estimates. Orange is where the car really went, on the map and on
the road; the blue car is where each estimate puts it. Click for the full video. It
shows the drive closest to the median errors below, not the best one.

The car is invented: textbook equations, a made-up steering curve and made-up tyre
slip. Tables cover 20 random two-minute drives. Gaps are the largest distance from
the reference path at any moment.

### Replacing the steering curve: two neurons

Many cars steer more directly the further you turn the wheel. Neurons were fitted to
such a curve, from wheel angle to road angle:

| Replacement | Worst angle error | Path gap, median drive | Worst drive |
| --- | --- | --- | --- |
| 1 neuron | 3.98° | 311 m | 815 m |
| 2 neurons | 0.07° | 5 m | 21 m |

![Estimated paths on another drive](car_demo.png)

A single tanh neuron can only flatten out, and this curve does the opposite, so the
best it can do is a straight line. Two can combine into the right bend. Note the
contrast with the bicycle, where flattening out was exactly what helped.

### Replacing the physics: better not

Now the real car slips in fast corners and the simple model does not know it. The
neurons learn from a separate ten-minute drive with a noisy yaw rate sensor:

| Model | Heading error, median drive | Path error, median drive | Worst drive |
| --- | --- | --- | --- |
| Physics only | 96° | 343 m | 1272 m |
| 2 neurons, no physics | 14° | 65 m | 381 m |
| Physics + 1 neuron | 4° | 17 m | 76 m |
| **Physics + 2 neurons** | **0.6°** | **3 m** | **11 m** |

Two neurons alone beat physics that ignores slip. But the same two neurons do about
20 times better when they only learn what the physics gets wrong. Turning rate is
speed times curvature, a product, which a sum of neurons can only approximate. Adding
up heading into a path is plain geometry, so there is nothing to learn there.

The activations show why. Without physics, the two neurons push hard against each
other (-114 and +133 °/s at the end of the video) to leave a small difference. With
physics they only trim the turning rate by a percentage, and that percentage follows
speed, which is what slip depends on here. Nobody told them that.

The slip here is strong, smooth and steady, which makes it easy to learn. Real tyres,
road banking and sensor drift are not so kind, so read this as an illustration, not a
benchmark.

The lesson matches the bicycle's: keep the structure you already know, and spend the
neurons on the part you do not.
