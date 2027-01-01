# marionette

**A robot simulator written from scratch in Rust: the physics, the training and the networks. Robots learn on their own to walk, hop and handle things, and then do it in the browser, where anybody can push them.**

**Try it live at [mrtz.app/marionette](https://mrtz.app/marionette/)**: nothing to install, and everything runs in your browser. The page speaks English and Spanish.

![The quadruped walking in the page, with a pad to steer it and a selector of how long it has practised](docs/screenshots/walk.png)

No physics engine and no machine-learning library are used. MuJoCo appears only as an outside opinion: it reads the same robot files, and the equations of motion agree to 13 digits.

---

## What it does

- **Simulates articulated robots** read from URDF files: joints with stops and dry friction, motors that weaken as they turn faster and answer late, boxes, capsules and spheres that collide, slide, roll and stack.
- **Teaches them** with its own PPO. A robot is told what to do, never how. The quadruped learns in about twenty minutes on a desktop processor, in some two thousand simulators at once.
- **Examines them** with robots that are never the same twice, and with an auditor that looks for cheating.
- **Shows them in the browser**, running the same engine compiled to WebAssembly. You can steer them, shove them, drag them by a leg, take the cube from their hand, cut the power, or take them to the Moon.

## What the robots can do

Each one takes 500 exams it has never seen. Masses, motor strength, stiffness, friction and load change every time.

| Task | Passes | 1.5 times as varied | 1.9 times as varied |
| :--- | ---: | ---: | ---: |
| Quadruped: walk where it is told while being shoved | 96.6 % | 93.0 % | 88.6 % |
| Hopper: hop at the speed it is told | 99.2 % | 96.2 % | 89.8 % |
| Arm: take its hand to a point and stay | 98.4 % | 98.0 % | 95.2 % |
| Arm: put a loose cube on a pedestal | 99.4 % | 99.2 % | 98.8 % |

An exam is strict: to walk is to match an order of speed and turn that changes halfway, while being shoved twice, and still be on its feet after ten seconds. To pick is to find a loose cube, hold it by friction alone, leave it on a pedestal and let go. The whole table, with what the auditor saw, is in [docs/robots.md](docs/robots.md).

![The same robot, five seconds after starting: on its knees without practice, up after 14 simulated hours, and walking after 9 days](docs/screenshots/before-after.png)

The same quadruped, five seconds after starting: without practice, after 14 simulated hours and after 9 simulated days.

![The arm carrying the pink cube to its pedestal](docs/screenshots/pick.png)

## Why trust it

A policy looks for reward, not for walking. If a simulator gives away energy when a foot sinks into the floor, training finds it and the result looks like a gait. So:

- **The answer comes first from paper.** Pendulums, slopes, rolling balls and stacks are compared with their exact solutions.
- **Then from arguments that do not depend on the code.** Forward and inverse dynamics undo each other on thousands of random robots, and energy errors shrink as the step does.
- **Then from MuJoCo.** Every scene compared ends within three millimetres of it. The comparison is written by a script: [docs/mujoco.md](docs/mujoco.md).
- **An auditor watches every exam**, step by step: energy that no motor paid for, shapes that sink into each other, motors that give more than they can. It found a real bug in the contact solver, which [ADR 0020](docs/decisions/0020-moving-honestly.md) tells. When it saw the arm squeeze the cube a little too hard, the exams were repeated in a finer simulator to make sure that the arm was not living on it ([ADR 0022](docs/decisions/0022-picking-things-up.md)).
- **The trainer is tested alone** on a pendulum and a cart with a pole, with several seeds, so that a robot that does not learn is never blamed on the wrong part.

Trained robots live in the repository and take a short exam in every test run. If a change in the physics spoils them, it shows.

## How it works

```text
 URDF ──> mn-model ──> mn-physics ──> mn-learn ──> policies/*.json
          a tree of     2 ms steps     thousands         │
          links         of everything  of copies         │
                            │              │             ▼
                            └── mn-wasm ───┴──> the page, with Three.js
```

1. **Dynamics** use Featherstone's algorithms on joint coordinates, so joints cannot come apart. A step costs time proportional to the number of links.
2. **Motors, friction, stops and contacts are laws of the same step**, solved together by projected Gauss-Seidel on impulses. Friction is a true cone. Nothing is a stiff spring, so nothing explodes.
3. **Each copy of a task has its own random numbers**, so a training gives the same result with any number of threads, and one that is killed halfway goes on to exactly the same end.
4. **The page runs the task the robot was trained in**, one physics step at a time, and draws what collides.

A GPU engine was considered and measured against: even infinitely fast physics would only have made the longest training 2.3 times shorter. Vectorising two loops of the networks gave a good part of that for free ([ADR 0024](docs/decisions/0024-no-gpu.md)).

## Layout

| Path | What it holds |
| :--- | :--- |
| `crates/mn-math` | Spatial algebra: six-component vectors, inertias, rotations |
| `crates/mn-model` | The robot as a tree of links, and the URDF reader |
| `crates/mn-physics` | Dynamics, collisions, contacts and motors. No clock, no files, no randomness |
| `crates/mn-learn` | Tasks, networks with their derivatives, Adam and PPO |
| `crates/mn-wasm` | The stage that the page moves |
| `crates/marionette` | The command line |
| `web` | The page, in TypeScript |
| `robots` | The three robots, in URDF |
| `trainings`, `policies` | How each robot was taught, and what it learned |
| `tools` | The comparison with MuJoCo and the exams |
| `docs/decisions` | Why it is built this way, one decision per file |

## Install

It needs Rust 1.100 or later and, on x86, a processor from 2013 or later. The page also needs Node 22.12 or later and [wasm-pack](https://github.com/drager/wasm-pack).

```bash
git clone https://github.com/juanmmm21/marionette.git && cd marionette
cargo build --release

rustup target add wasm32-unknown-unknown
cd web && npm ci && npm run wasm && npm run dev
```

## Use

Examine a trained robot:

```console
$ target/release/marionette eval policies/walk.json
episodes  100
reward    630.41 on average, from 212.40 to 682.81
length    487.6 steps on average
solved    94/100
audit     0.007 J out of nowhere at most, with 65.9 J of work per episode
          0.00 mm of overlap, 7.5e-5 N m over what a motor can give
```

`--variety 1.5` makes robots half as different again from each other.

Teach one, stop whenever you like and go on later:

```bash
export PATH="$PWD/target/release:$PATH"
marionette train trainings/hop.toml --out runs/hop --minutes 1
marionette resume runs/hop
marionette eval runs/hop
```

A training is a short file. Everything that is left out has a default:

```toml
task = "hop"        # pendulum, cart-pole, reach, hop, walk or pick
copies = 1024       # simulators at once
iterations = 400
save_every = 20

[trainer]
hidden = [128, 128]
```

The folder keeps the settings, a curve in CSV, the last checkpoint and the policy. The page reads what a robot knew at several moments from one small file per task, which also carries its marks:

```bash
marionette pack early.json later.json last.json --out web/public/levels/hop.bin
```

### As a library

```rust
use mn_model::{Base, Model, Plane, UrdfOptions, read_urdf};
use mn_math::Vec3;
use mn_physics::{Settings, World};

let options = UrdfOptions { base: Base::Floating, friction: 0.8 };
let urdf = read_urdf(include_str!("../robots/quadruped.urdf"), options)?;

let mut world = World::new(Settings::new(0.001))?;
world.set_gravity(Vec3::Z * -9.81)?;
world.add_plane(Plane::GROUND, 0.8)?;
let robot = world.add_robot(Model::new(&urdf.spec)?);
world.robot_mut(robot).fit(&urdf.drives)?;

for _ in 0..1000 {
    world.step()?;
}
```

A new thing to learn is a type that implements `Environment`: what it sees, what it does, what it earns and when it went well.

## Development

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
tools/exams.sh                          # 6,000 exams, writes docs/robots.md

cd web
npm run format && npm test
npm run build && npm run e2e            # Playwright, needs `npx playwright install chromium`
```

## Troubleshooting

- **`Illegal instruction` on an old processor.** Remove the line of `.cargo/config.toml` and build again. Results are the same, more slowly.
- **`already has a training: resume it, or choose another folder`.** `train` never writes over a previous run. Use `resume`, or another `--out`.
- **The robot in the page moves at random and there are no levels to choose.** The file in `web/public/levels` did not arrive. Outside of `npm run dev`, serve the whole of `web/dist`, not only its `index.html`.
- **A URDF is rejected.** Joints that cannot be simulated here are errors, not warnings, and the message names the link. Meshes are replaced or skipped, and `notes` says which.

## License

[MIT](LICENSE)
