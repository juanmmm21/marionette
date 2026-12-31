"""Pregunta a MuJoCo lo mismo que a este motor y escribe las diferencias en docs/mujoco.md.

La dinámica sin contactos tiene que coincidir hasta el redondeo: si no, acaba con error. Los contactos se
modelan de otra manera en cada motor, así que solo se publica dónde acaban las cosas (ADR 0003 y 0012).
"""

import json
import math
import subprocess
import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "docs" / "mujoco.md"

# Los dos leen el mismo URDF y hacen cuentas con unas quince cifras. MuJoCo guarda cada inercia girada a sus
# ejes principales, y en eso y en resolver el sistema se van unas cuantas.
ROUNDING = 1e-9

# El contacto de MuJoCo es un muelle, y no admite que tarde menos de dos pasos. Con dos justos, una caja que
# resbala por una cuesta empieza a dar saltos; con cuatro ya no.
STIFF_SOLREF = "0.004 1"
STIFF_SOLIMP = "0.99 0.999 0.0001 0.5 2"


def ours() -> dict:
    command = ["cargo", "run", "--quiet", "--release", "-p", "mn-physics", "--example", "oracle"]
    done = subprocess.run(command, cwd=ROOT, check=True, stdout=subprocess.PIPE)
    return json.loads(done.stdout)


def rotation(quaternion: list[float]) -> np.ndarray:
    matrix = np.zeros(9)
    mujoco.mju_quat2Mat(matrix, np.array(quaternion))
    return matrix.reshape(3, 3)


def configure(option, timestep: float) -> None:
    option.timestep = timestep
    option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    option.fricmix = mujoco.mjtFricMix.mjFRICMIX_GEOMETRIC
    option.impratio = 100.0


class Robot:
    """Un robot de robots/ leído por MuJoCo, con sus coordenadas puestas en nuestro orden."""

    def __init__(self, name: str, joints: list[str], floating: bool, timestep: float, targets=None):
        path = ROOT / "robots" / f"{name}.urdf"
        tree = ElementTree.parse(path).getroot()
        spec = mujoco.MjSpec.from_file(str(path))
        spec.compiler.fusestatic = False
        configure(spec.option, timestep)
        if floating:
            spec.worldbody.first_body().add_freejoint()
        self.add_contacts(spec, tree)
        self.add_motors(spec, tree, targets or {})
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.floating = floating
        ids = [self.model.joint(joint).id for joint in joints]
        self.positions = [self.model.jnt_qposadr[i] for i in ids]
        self.velocities = [self.model.jnt_dofadr[i] for i in ids]

    @staticmethod
    def add_contacts(spec, tree) -> None:
        # De un URDF, MuJoCo no lee el rozamiento.
        for link in tree.iter("link"):
            given = link.find("contact/lateral_friction")
            friction = 0.8 if given is None else float(given.get("value"))
            body = spec.body(link.get("name"))
            for geom in body.geoms if body is not None else []:
                geom.friction[0] = friction
        floor = spec.worldbody.add_geom()
        floor.type = mujoco.mjtGeom.mjGEOM_PLANE
        floor.size = [0, 0, 1]
        floor.friction[0] = 0.8
        for geom in spec.geoms:
            geom.solref[:] = [float(x) for x in STIFF_SOLREF.split()]
            geom.solimp[:] = [float(x) for x in STIFF_SOLIMP.split()]

    @staticmethod
    def add_motors(spec, tree, targets: dict[str, float]) -> None:
        for joint in tree.iter("joint"):
            motor = joint.find("motor")
            if motor is None:
                continue
            name = joint.get("name")
            spec.joint(name).armature = float(motor.get("rotor_inertia"))
            if name not in targets:
                continue
            stiffness, damping = float(motor.get("stiffness")), float(motor.get("damping"))
            effort = float(joint.find("limit").get("effort"))
            actuator = spec.add_actuator()
            actuator.name = name
            actuator.target = name
            actuator.trntype = mujoco.mjtTrn.mjTRN_JOINT
            actuator.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            actuator.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            actuator.gainprm[0] = stiffness
            actuator.biasprm[:3] = [0.0, -stiffness, -damping]
            actuator.forcelimited = True
            actuator.forcerange = [-effort, effort]

    def place(self, state: dict) -> None:
        if self.floating:
            base = state["base"]
            self.data.qpos[:3] = base["position"]
            self.data.qpos[3:7] = base["orientation"]
            # Su velocidad lineal va en los ejes del mundo, y la nuestra en los de la base.
            self.data.qvel[:3] = rotation(base["orientation"]) @ base["linear"]
            self.data.qvel[3:6] = base["angular"]
        self.data.qpos[self.positions] = state["positions"]
        self.data.qvel[self.velocities] = state["velocities"]


def difference(mine: np.ndarray, theirs: np.ndarray) -> float:
    return float(np.abs(mine - theirs).max() / np.abs(theirs).max())


def compare_dynamics(scene: dict, timestep: float) -> tuple[float, float]:
    """Lo más que se separan, en proporción, la matriz de masas y las aceleraciones."""
    floating = scene["samples"][0]["state"]["base"] is not None
    robot = Robot(scene["robot"], scene["joints"], floating, timestep)
    model, data = robot.model, robot.data
    # El rotor no es parte del robot en estas cuentas, ni lo que frena.
    model.dof_armature[:] = 0.0
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_DAMPER)
    worst_mass = worst_acceleration = 0.0
    for sample in scene["samples"]:
        state = sample["state"]
        robot.place(state)
        data.qfrc_applied[robot.velocities] = sample["efforts"]
        mujoco.mj_forward(model, data)

        size = model.nv
        full = np.zeros((size, size))
        mujoco.mj_fullM(model, data, full)
        # De nuestras velocidades a las suyas.
        change = np.zeros((size, size))
        lead = 6 if floating else 0
        accelerations = np.zeros(size)
        if floating:
            turn = rotation(state["base"]["orientation"])
            change[0:3, 3:6] = turn
            change[3:6, 0:3] = np.eye(3)
            angular, linear = np.array(state["base"]["angular"]), np.array(state["base"]["linear"])
            accelerations[0:3] = turn @ (np.array(sample["linear"]) + np.cross(angular, linear))
            accelerations[3:6] = sample["angular"]
        for coordinate, velocity in enumerate(robot.velocities):
            change[velocity, lead + coordinate] = 1.0
            accelerations[velocity] = sample["joints"][coordinate]
        worst_mass = max(worst_mass, difference(np.array(sample["mass"]), change.T @ full @ change))
        worst_acceleration = max(worst_acceleration, difference(accelerations, data.qacc))
    return worst_mass, worst_acceleration


def numbers(values) -> str:
    return " ".join(repr(float(value)) for value in values)


def run_loose(scene: dict, timestep: float) -> list[np.ndarray]:
    """Dónde acaba cada objeto suelto: posición y matriz de giro."""
    bodies = []
    for body in scene["bodies"]:
        start = body["start"]
        bodies.append(
            f'<body pos="{numbers(start["position"])}" quat="{numbers(start["orientation"])}"><freejoint/>'
            f'<inertial pos="0 0 0" mass="{body["mass"]!r}" diaginertia="{numbers(body["moments"])}"/>'
            f'<geom type="{body["kind"]}" size="{numbers(body["size"])}" friction="{body["friction"]!r}"/></body>'
        )
    text = (
        f'<mujoco><option gravity="{numbers(scene["gravity"])}"/>'
        f'<default><geom solref="{STIFF_SOLREF}" solimp="{STIFF_SOLIMP}"/></default>'
        f'<worldbody><geom type="plane" size="0 0 1" friction="1"/>{"".join(bodies)}</worldbody></mujoco>'
    )
    model = mujoco.MjModel.from_xml_string(text)
    configure(model.opt, timestep)
    data = mujoco.MjData(model)
    for index, body in enumerate(scene["bodies"]):
        start = body["start"]
        data.qvel[6 * index : 6 * index + 3] = rotation(start["orientation"]) @ start["linear"]
        data.qvel[6 * index + 3 : 6 * index + 6] = start["angular"]
    for _ in range(round(scene["seconds"] / timestep)):
        mujoco.mj_step(model, data)
    return [(data.qpos[7 * i : 7 * i + 3].copy(), rotation(data.qpos[7 * i + 3 : 7 * i + 7])) for i in range(len(bodies))]


def run_robot(scene: dict, timestep: float) -> dict:
    robot = Robot(scene["robot"], scene["joints"], scene["start"]["base"] is not None, timestep, scene["targets"])
    robot.place(scene["start"])
    model, data = robot.model, robot.data
    for joint, angle in scene["targets"].items():
        data.ctrl[model.actuator(joint).id] = angle
    for _ in range(round(scene["seconds"] / timestep)):
        mujoco.mj_step(model, data)
    return {
        "positions": data.qpos[robot.positions].copy(),
        "base": data.qpos[:3].copy() if robot.floating else None,
        "turn": rotation(data.qpos[3:7]) if robot.floating else None,
    }


TITLES = {
    "slide": "A box slides down a slope of 35 degrees, friction 0.5",
    "brake": "A box at 2 m/s brakes on level ground, friction 0.4",
    "roll": "A ball rolls down a slope of 20 degrees",
    "skid": "A ball at 2 m/s skids until it rolls, friction 0.3",
    "tower": "Five boxes stay stacked: height of the last one",
    "fall": "A tilted box falls and comes to rest",
    "topple": "A leaning capsule topples",
    "arm holds": "The arm holds a pose for 2 s",
    "quadruped stands": "The quadruped drops 2 cm and stands for 2 s",
    "quadruped pushed": "The same, on the ground and pushed sideways at 0.6 m/s",
    "quadruped collapses": "The quadruped collapses without its motors, after 2 s",
    "hopper lands": "The hopper drops 5 cm and lands, after 0.4 s",
}


def degrees_between(one: np.ndarray, other: np.ndarray) -> float:
    # El seno y el coseno a la vez: el arcocoseno solo no distingue ángulos pequeños.
    turn = one.T @ other
    sine = 0.5 * np.linalg.norm([turn[2, 1] - turn[1, 2], turn[0, 2] - turn[2, 0], turn[1, 0] - turn[0, 1]])
    return math.degrees(math.atan2(sine, 0.5 * (np.trace(turn) - 1.0)))


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def millimetres(one, other) -> float:
    return 1000.0 * float(np.linalg.norm(np.array(one) - np.array(other)))


def loose_row(scene: dict, timestep: float) -> tuple[list[str], list[str] | None]:
    theirs = run_loose(scene, timestep)
    mine = [(body["end"]["position"], rotation(body["end"]["orientation"])) for body in scene["bodies"]]
    apart = max(millimetres(a[0], b[0]) for a, b in zip(mine, theirs, strict=True))
    turned = max(degrees_between(a[1], b[1]) for a, b in zip(mine, theirs, strict=True))
    title = TITLES[scene["name"]]
    exact = None
    if scene["exact"] is not None:
        axis = 2 if scene["name"] == "tower" else 0
        values = [scene["exact"], mine[-1][0][axis], theirs[-1][0][axis]]
        exact = [title, *(f"{value:.4f} m" for value in values)]
    return [title, f"{apart:.2f} mm", f"{turned:.2f}°", "–"], exact


def robot_row(scene: dict, timestep: float) -> list[str]:
    theirs, end = run_robot(scene, timestep), scene["end"]
    # Las que deslizan van aparte: sus diferencias son longitudes.
    turning, sliding = [0.0], [0.0]
    sliders = {"left_grip", "right_grip", "forward", "lift"}
    for joint, a, b in zip(scene["joints"], end["positions"], theirs["positions"], strict=True):
        (sliding if joint in sliders else turning).append(abs(a - b))
    apart, turned = 1000.0 * max(sliding), "–"
    if end["base"] is not None:
        apart = millimetres(end["base"]["position"], theirs["base"])
        turned = f"{degrees_between(rotation(end['base']['orientation']), theirs['turn']):.2f}°"
    return [TITLES[scene["name"]], f"{apart:.2f} mm", turned, f"{math.degrees(max(turning)):.2f}°"]


def main() -> int:
    data = ours()
    timestep = data["timestep"]
    dynamics, wrong = [], []
    for scene in data["dynamics"]:
        mass, acceleration = compare_dynamics(scene, timestep)
        dynamics.append([scene["robot"], f"{mass:.0e}", f"{acceleration:.0e}"])
        # Al revés, para que un NaN también cuente como fallo.
        if not (mass < ROUNDING and acceleration < ROUNDING):
            wrong.append(f"{scene['robot']}: mass matrix {mass:.1e}, acceleration {acceleration:.1e}")
    exact, ends = [], []
    for scene in data["loose"]:
        row, closed_form = loose_row(scene, timestep)
        ends.append(row)
        if closed_form is not None:
            exact.append(closed_form)
    ends.extend(robot_row(scene, timestep) for scene in data["robots"])
    if wrong:
        print("The dynamics disagree:", *wrong, sep="\n  ", file=sys.stderr)
        return 1

    count = len(data["dynamics"][0]["samples"])
    REPORT.write_text(
        f"""# Compared with MuJoCo

Written by `tools/oracle/compare.py` with MuJoCo {mujoco.__version__}. Do not edit by hand.

```bash
python3 -m venv tools/oracle/.venv
tools/oracle/.venv/bin/pip install -r tools/oracle/requirements.txt
tools/oracle/.venv/bin/python tools/oracle/compare.py
```

## Dynamics

Both engines read the same URDF files. Largest relative difference over {count} random poses, velocities and
efforts per robot, with nothing touching or braking it. The script fails above {ROUNDING:.0e}.

{table(["Robot", "Mass matrix", "Accelerations"], dynamics)}

## Contacts with a known answer

{table(["Scene", "Exact", "marionette", "MuJoCo"], exact)}

The millimetre that a box is off comes from the step: a body whose speed changes steadily is off by half a step at the
speed it gained or lost.

## Where things end up

How far apart the two engines leave the same scene. For robots, position and tilt are those of the trunk; if the
base is bolted, the position is that of the sliding joint that differs most.

{table(["Scene", "Position", "Tilt", "Worst joint"], ends)}

## What is different on purpose

- Contacts here do not give way. In MuJoCo they are springs. They are set to respond in 4 ms, `solref` = `{STIFF_SOLREF}`
  and `solimp` = `{STIFF_SOLIMP}`, far stiffer than its defaults. At 2 ms, the least it allows with this step, the box
  on the slope starts to jump, so that setting was discarded.
- Both use steps of {1000 * timestep:g} ms. MuJoCo runs with elliptic cones, `impratio` 100 and the geometric mean of
  the two friction coefficients, which is the rule here.
- Motors have no delay in these scenes. Here their effort also falls with speed; in MuJoCo it only has a maximum.
- Joint friction and stops are exact here and slightly soft in MuJoCo.
"""
    )
    print(f"Written {REPORT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
