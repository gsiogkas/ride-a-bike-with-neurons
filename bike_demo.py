"""
Two-Neuron Bicycle Controller
Cook (2004), "It takes two neurons to ride a bicycle".

Inspired by Valentin N. Hartmann's PyBullet replication (2023), where the first
version of this demo started:
https://vhartmann.com/two-neurons-bike/
https://github.com/vhartman/two_neurons_bike

Usage:
    python bike_demo.py                      # GUI, ride a square
    python bike_demo.py --path never-fall    # GUI, write "never fall" (Fig. 5)
    python bike_demo.py --path never-fall --neurons 1   # or 0
    python bike_demo.py --headless           # no GUI, fast (for testing)

record_video.py renders rides to mp4; experiments.py measures them.
"""

import argparse
import functools
import math
import os
import random
import re
import struct
import tempfile
import time
from xml.etree import ElementTree

import pybullet as p
import pybullet_data

from paths import PATHS

GRAVITY = 10.0  # m/s^2
HANDLEBAR, FRONT_WHEEL, REAR_WHEEL = 0, 1, 2  # joints of the bicycle

# ─── Bicycle model ─────────────────────────────────────────────────────────────


def mesh_middle(path):
    """Middle of a binary STL's bounding box, as (x, y, z)."""
    with open(path, "rb") as f:
        data = f.read()
    count = struct.unpack_from("<I", data, 80)[0]
    low, high = [math.inf] * 3, [-math.inf] * 3
    for i in range(count):
        # 84-byte header; each 50-byte triangle is a normal, then 3 corners.
        corners = struct.unpack_from("<9f", data, 84 + 50 * i + 12)
        for k, value in enumerate(corners):
            low[k % 3] = min(low[k % 3], value)
            high[k % 3] = max(high[k % 3], value)
    return [(a + b) / 2 for a, b in zip(low, high)]


@functools.lru_cache(maxsize=None)
def centred_bike_urdf():
    """
    PyBullet's bicycle, with its wheels centred on the frame.

    The wheel mesh starts at its own origin and extends to one side along the
    axle, so as shipped both wheels sit half a tyre width off centre and the
    bicycle drops to that side. The fix is to shift them back by the distance
    from the mesh's origin to its middle. The axle is the mesh's z axis, which
    the model's quarter turn about x maps to -y, hence a shift along +y.
    """
    folder = os.path.join(pybullet_data.getDataPath(), "bicycle")
    with open(os.path.join(folder, "bike.urdf")) as f:
        # The file declares XML version 0.0, which parsers reject.
        robot = ElementTree.fromstring(re.sub(r"<\?xml.*?\?>", "", f.read()))
    for mesh in robot.iter("mesh"):
        mesh.set("filename", os.path.join(folder, mesh.get("filename")))
    for link in robot.iter("link"):
        if link.get("name") in ("frontWheelLink", "backWheelLink"):
            offset = mesh_middle(link.find("collision/geometry/mesh")
                                 .get("filename"))[2]
            for origin in link.iter("origin"):
                origin.set("xyz", f"0 {offset:.6f} 0")
    return ElementTree.tostring(robot, encoding="unicode")


def load_bike():
    """Loads the corrected model without touching the installed package."""
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "bike.urdf")
        with open(path, "w") as f:
            f.write(centred_bike_urdf())
        return p.loadURDF(path)


# ─── Controller ────────────────────────────────────────────────────────────────


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def wrap_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def two_neuron_controller(theta_desired,
                          theta,
                          gamma,
                          gamma_dot,
                          c1=-1.0,
                          c2=10.0,
                          c3=10.0):
    """
    Neuron 1: heading error  -> desired lean  (bounded to +/-0.5 rad by sigmoid)
    Neuron 2: lean error     -> handlebar torque (PD on lean angle)
    """
    # Wrap the heading *error*, so crossing +/-pi doesn't flip the sign.
    heading_error = wrap_angle(theta_desired - theta)
    gamma_desired = sigmoid(c1 * heading_error) - 0.5
    tau_h = c2 * (gamma_desired - gamma) - c3 * gamma_dot
    return tau_h


def one_neuron_controller(theta_desired,
                          theta,
                          gamma,
                          gamma_dot,
                          c1=-1.0,
                          c2=10.0,
                          c3=10.0):
    """
    The same network with neuron 1's threshold removed, so both collapse into
    one weighted sum (the torque limit is then its only threshold). The slope
    matches the sigmoid's at zero: identical for small heading errors, but
    nothing bounds the lean it asks for on large ones.
    """
    heading_error = wrap_angle(theta_desired - theta)
    return c2 * (0.25 * c1 * heading_error - gamma) - c3 * gamma_dot


def no_controller(theta_desired, theta, gamma, gamma_dot, **gains):
    return 0.0


CONTROLLERS = {
    0: no_controller,
    1: one_neuron_controller,
    2: two_neuron_controller,
}


class WaypointPlanner:
    """Cook's Figure 5 rule: aim at a waypoint; once close, aim at the next."""

    def __init__(self, waypoints, reach=4.0):
        self.waypoints = waypoints
        self.reach = reach
        self.index = 1  # waypoint 0 is the start

    @property
    def done(self):
        return self.index >= len(self.waypoints)

    def desired_heading(self, pos):
        """Heading to the current waypoint, or None once all are reached."""
        while not self.done and math.dist(
                pos[:2], self.waypoints[self.index]) < self.reach:
            self.index += 1
        if self.done:
            return None
        wx, wy = self.waypoints[self.index]
        return math.atan2(wy - pos[1], wx - pos[0])


# ─── Setup ─────────────────────────────────────────────────────────────────────


def set_surface(body, link):
    """Same grip for tyres and road, and no artificial air drag."""
    p.changeDynamics(body, link, lateralFriction=1.0, linearDamping=0,
                     angularDamping=0)


def setup(gui=True, center=(0, 0)):
    """
    A road and a bicycle, not yet placed: call BikeFrame.reset next.
    `center` is where to put the visible 200 x 200 m ground tile.
    """
    client = p.connect(p.GUI if gui else p.DIRECT)
    p.setPhysicsEngineParameter(fixedTimeStep=1 / 240)
    p.setGravity(0, 0, -GRAVITY)

    # The tile's collision box ends 100 m out, and long rides go past that.
    # Keep it for looks only, and ride on an infinite plane.
    tile = p.loadURDF(os.path.join(pybullet_data.getDataPath(),
                                   "plane100.urdf"), [*center, 0])
    p.setCollisionFilterGroupMask(tile, -1, 0, 0)
    road = p.createMultiBody(0, p.createCollisionShape(p.GEOM_PLANE))
    set_surface(road, -1)

    bike = load_bike()
    for wheel in (FRONT_WHEEL, REAR_WHEEL):
        set_surface(bike, wheel)
    # Some damping on the steering joint keeps the handlebar from chattering.
    p.changeDynamics(bike, HANDLEBAR, jointDamping=1.0)
    return client, bike


class BikeFrame:
    """
    ★ KEY FIX: the bike's base link has <inertial rpy="1.57 0 0">, and PyBullet's
    get/resetBasePositionAndOrientation work in the *centre-of-mass* frame, not
    the URDF link frame. An upright bike therefore reports roll = +1.57 rad.
    Without converting, "lean 0.01 rad" actually lays the bike on its side, and
    the controller balances the wrong angle. This class converts between frames.
    """

    def __init__(self, bike):
        self.bike = bike
        info = p.getDynamicsInfo(bike, -1)
        self.inertial_pos, self.inertial_orn = info[3], info[4]
        self.inv_pos, self.inv_orn = p.invertTransform(self.inertial_pos,
                                                       self.inertial_orn)

    def reset(self, pos, rpy):
        com_pos, com_orn = p.multiplyTransforms(pos,
                                                p.getQuaternionFromEuler(rpy),
                                                self.inertial_pos,
                                                self.inertial_orn)
        p.resetBasePositionAndOrientation(self.bike, com_pos, com_orn)

    def pose(self):
        """Returns (position, roll, yaw) of the URDF frame (x forward, z up)."""
        com_pos, com_orn = p.getBasePositionAndOrientation(self.bike)
        pos, orn = p.multiplyTransforms(com_pos, com_orn, self.inv_pos,
                                        self.inv_orn)
        m = p.getMatrixFromQuaternion(orn)
        roll = math.atan2(m[7], m[8])
        yaw = math.atan2(m[3], m[0])
        return pos, roll, yaw


def release_motors(bike):
    """Disable the default velocity motors so torque control works."""
    for j in range(p.getNumJoints(bike)):
        p.setJointMotorControl2(bike,
                                j,
                                p.VELOCITY_CONTROL,
                                targetVelocity=0,
                                force=0)


def draw_waypoints(waypoints):
    p.addUserDebugPoints([[x, y, 0.05] for x, y in waypoints],
                         [[0.1, 0.1, 0.1]] * len(waypoints),
                         pointSize=5)


def ride(neurons, planner, center=(0, 0), wheel_speed=5.0, gains=None,
         heading_noise=0.0, lean_noise=0.0, seed=0, max_time=900.0):
    """
    Headless ride. Yields the state after every physics step, and stops when
    the planner is done, the bike has fallen, or time is up. Noise is the
    standard deviation (rad) of what the controller senses, not of the bike.
    """
    dt, tau_limit = 1 / 240, 10.0
    rng, gains = random.Random(seed), gains or {}
    controller = CONTROLLERS[neurons]
    _, bike = setup(gui=False, center=center)
    try:
        frame = BikeFrame(bike)
        release_motors(bike)
        frame.reset([0, 0, 1.2], [0.01, 0, 0])
        prev = 0.01
        for step in range(int(max_time / dt)):
            pos, gamma, theta = frame.pose()
            target = planner.desired_heading(pos)
            if target is None or abs(gamma) > 1.2:
                return
            rate, prev = (gamma - prev) / dt, gamma
            tau = controller(target, theta + rng.gauss(0, heading_noise),
                             gamma + rng.gauss(0, lean_noise), rate, **gains)
            tau = max(-tau_limit, min(tau_limit, tau))
            p.setJointMotorControl2(bike, 0, p.TORQUE_CONTROL, force=tau)
            p.setJointMotorControl2(bike, 2, p.VELOCITY_CONTROL,
                                    targetVelocity=wheel_speed, force=20)
            p.stepSimulation()
            error = wrap_angle(target - theta)
            yield {
                "t": step * dt, "pos": pos, "lean": gamma, "yaw": theta,
                "error": error, "tau": tau,
                "lean_d": sigmoid(gains.get("c1", -1.0) * error) - 0.5,
                "index": getattr(planner, "index", 0),
                "base": p.getBasePositionAndOrientation(bike),
                "joints": [p.getJointState(bike, j)[0]
                           for j in range(p.getNumJoints(bike))],
            }
    finally:
        p.disconnect()


class MapWindow:
    """Live top-down map beside the 3D view: planned path and ridden path."""

    def __init__(self, waypoints, title, width=720):
        import tkinter as tk
        self.error = tk.TclError
        xs, ys = zip(*waypoints)
        margin = 8
        self.s = width / (max(xs) - min(xs) + 2 * margin)
        self.x0, self.y1 = min(xs) - margin, max(ys) + margin
        height = round((max(ys) - min(ys) + 2 * margin) * self.s)
        self.root = tk.Tk()
        self.root.title(title)
        self.canvas = tk.Canvas(self.root, width=width, height=height,
                                bg="#faf7f0", highlightthickness=0)
        self.canvas.pack()
        self.canvas.create_line([self.xy(q) for q in waypoints],
                                fill="#f0c478", width=7)
        self.canvas.create_text(12, height - 14, anchor="w", fill="#1e2028",
                                text="orange: planned    blue: ridden")
        self.bike = self.canvas.create_oval(0, 0, 0, 0, fill="#c83c28", width=0)
        self.last = waypoints[0]
        self.open = True

    def xy(self, q):
        return (q[0] - self.x0) * self.s, (self.y1 - q[1]) * self.s

    def update(self, pos):
        if not self.open:
            return
        try:
            x, y = self.xy(pos)
            if math.dist(pos[:2], self.last) > 0.3:
                self.canvas.create_line(*self.xy(self.last), x, y,
                                        fill="#1c3494", width=2)
                self.last = pos[:2]
            self.canvas.coords(self.bike, x - 5, y - 5, x + 5, y + 5)
            self.canvas.tag_raise(self.bike)
            self.root.update()
        except self.error:  # the user closed the map; keep riding
            self.open = False


# ─── Main ──────────────────────────────────────────────────────────────────────


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--duration",
                    type=float,
                    help="simulated seconds (default: 120, or 900 with --path)")
    ap.add_argument("--path", choices=sorted(PATHS), help="waypoints to chase")
    ap.add_argument("--neurons", type=int, choices=sorted(CONTROLLERS),
                    default=2)
    ap.add_argument("--letter-size", type=float, default=20.0,
                    help="height of a small letter in metres, with --path")
    ap.add_argument("--speedup",
                    type=float,
                    help="playback speed (default: 1, or 4 with --path)")
    args = ap.parse_args()
    duration = args.duration or (900.0 if args.path else 120.0)
    speedup = args.speedup or (4.0 if args.path else 1.0)
    controller = CONTROLLERS[args.neurons]

    planner, center, map_window = None, (0, 0), None
    if args.path:
        planner = WaypointPlanner(PATHS[args.path](scale=args.letter_size))
        xs, ys = zip(*planner.waypoints)
        center = ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)

    client, bike = setup(gui=not args.headless, center=center)
    frame = BikeFrame(bike)
    release_motors(bike)
    if planner and not args.headless:
        draw_waypoints(planner.waypoints)
        try:
            map_window = MapWindow(planner.waypoints,
                                   f"Trajectory: {args.neurons} neuron(s)")
        except Exception as e:  # no tkinter, or no display for it
            print(f"No map window: {e}")

    lean_init = 0.01
    frame.reset([0, 0, 1.2], [lean_init, 0, 0])

    wheel_speed = 5.0  # rad/s on the rear wheel (~2.8 m/s)
    TAU_LIMIT = 10.0
    dt = 1.0 / 240.0
    TURN_EVERY = 10.0  # s; turn left 90 deg each time -> ride a square
    theta_desired = 0.0
    prev_gamma = lean_init
    trail_end = (0, 0, 0.03)
    draw_every = max(1, round(4 * speedup))  # ~60 fps
    next_frame = time.perf_counter()

    print(f"{args.neurons}-neuron bicycle demo. Ctrl+C to stop.")
    print(f"  {'t':>5}  {'roll':>7}  {'yaw':>7}  {'target':>7}  "
          f"{'tau':>7}  {'steer':>7}")

    try:
        for step in range(int(240 * duration)):
            t = step * dt
            pos, roll, yaw = frame.pose()

            gamma = roll
            theta = yaw
            gamma_dot = (gamma - prev_gamma) / dt
            prev_gamma = gamma

            if planner:
                heading = planner.desired_heading(pos)
                if heading is None:
                    print(f"\nReached all {len(planner.waypoints)} waypoints "
                          f"in {t:.0f}s without falling.")
                    break
                theta_desired = heading

            tau_h = controller(theta_desired, theta, gamma, gamma_dot)
            tau_h = max(-TAU_LIMIT, min(TAU_LIMIT, tau_h))

            p.setJointMotorControl2(bike, 0, p.TORQUE_CONTROL, force=tau_h)
            p.setJointMotorControl2(bike,
                                    2,
                                    p.VELOCITY_CONTROL,
                                    targetVelocity=wheel_speed,
                                    force=20)

            p.stepSimulation()

            if not args.headless and step % draw_every == 0:
                if planner and math.dist(pos[:2], trail_end[:2]) > 0.5:
                    here = (pos[0], pos[1], 0.03)
                    p.addUserDebugLine(trail_end, here, [0.1, 0.25, 0.8], 3)
                    trail_end = here
                if map_window:
                    map_window.update(pos)
                p.resetDebugVisualizerCamera(4.0, math.degrees(yaw) - 90, -20,
                                             pos)
                next_frame += draw_every * dt / speedup
                time.sleep(max(0.0, next_frame - time.perf_counter()))

            if step % 240 == 0:
                steer = p.getJointState(bike, 0)[0]
                print(f"  {t:5.1f}  {roll:7.3f}  {yaw:7.3f}  "
                      f"{wrap_angle(theta_desired):7.3f}  "
                      f"{tau_h:7.2f}  {steer:7.3f}")

            if not planner and step > 0 and step % int(240 * TURN_EVERY) == 0:
                theta_desired = wrap_angle(theta_desired + math.pi / 2)
                print(f"  [t={t:.0f}s] theta_desired -> {theta_desired:.3f} rad")

            if abs(roll) > 1.2:
                print(f"\nBike fell over at t={t:.2f}s (roll={roll:.3f} rad)")
                break
        else:
            print("\nFinished without falling.")

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        p.disconnect()


if __name__ == "__main__":
    main()
