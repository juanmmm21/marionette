//! Lo que este motor dice de unos robots y unas escenas, en JSON, para que `tools/oracle` se lo pregunte
//! también a `MuJoCo`. Cada escena lleva sus datos de partida: allí no se repite ninguno a mano.

use std::error::Error;

use mn_math::{MotionVec, RigidInertia, SymMat3, Transform, UnitQuat, Vec3};
use mn_model::{
    Base, Collider, Drive, LinkSpec, Model, ModelSpec, Plane, Shape, Urdf, UrdfOptions, read_urdf,
};
use mn_physics::{
    Acceleration, Command, Dynamics, FloatingBase, JointPhysics, Loads, MassMatrix, RobotId,
    Settings, State, World,
};

type Outcome<T> = Result<T, Box<dyn Error>>;

const ARM: (&str, &str) = ("arm", include_str!("../../../robots/arm.urdf"));
const HOPPER: (&str, &str) = ("hopper", include_str!("../../../robots/hopper.urdf"));
const QUADRUPED: (&str, &str) = ("quadruped", include_str!("../../../robots/quadruped.urdf"));

const GRAVITY: f64 = 9.81;
const TIMESTEP: f64 = 1e-3;
const FRICTION: f64 = 0.8;

fn main() -> Outcome<()> {
    let bolted = Base::Fixed(Transform::IDENTITY);
    let dynamics = [
        dynamics(ARM, bolted)?,
        dynamics(HOPPER, bolted)?,
        dynamics(QUADRUPED, Base::Floating)?,
    ];
    println!(
        r#"{{"timestep":{TIMESTEP:?},"dynamics":[{}],"loose":[{}],"robots":[{}]}}"#,
        dynamics.join(","),
        loose_scenes()?.join(","),
        robot_scenes()?.join(",")
    );
    Ok(())
}

fn list(v: Vec3) -> [f64; 3] {
    [v.x, v.y, v.z]
}

/// `SplitMix64`: las posturas tienen que ser las mismas cada vez.
struct Random(u64);

impl Random {
    fn within(&mut self, limit: f64) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        limit * (2.0 * ((z >> 11) as f64 / (1u64 << 53) as f64) - 1.0)
    }

    fn vector(&mut self, limit: f64) -> Vec3 {
        Vec3::new(self.within(limit), self.within(limit), self.within(limit))
    }
}

fn read(text: &str, base: Base) -> Outcome<Urdf> {
    let options = UrdfOptions {
        base,
        friction: FRICTION,
    };
    Ok(read_urdf(text, options)?)
}

fn base_json(base: Option<FloatingBase>) -> String {
    base.map_or("null".to_owned(), |base| {
        format!(
            r#"{{"position":{:?},"orientation":{:?},"angular":{:?},"linear":{:?}}}"#,
            list(base.position),
            base.orientation.components(),
            list(base.velocity.angular),
            list(base.velocity.linear)
        )
    })
}

fn state_json(state: &State) -> String {
    format!(
        r#"{{"base":{},"positions":{:?},"velocities":{:?}}}"#,
        base_json(state.base),
        state.positions,
        state.velocities
    )
}

/// Los nombres de las articulaciones que se mueven, por coordenada.
fn joints(model: &Model) -> Vec<&str> {
    let joints = model.links().iter().filter_map(|link| link.joint.as_ref());
    joints
        .filter(|joint| joint.coordinate.is_some())
        .map(|joint| joint.name.as_str())
        .collect()
}

/// Matriz de masas y aceleraciones en posturas al azar, sin nada que toque ni frene al robot.
fn dynamics((name, text): (&str, &str), base: Base) -> Outcome<String> {
    let mut dynamics = Dynamics::new(Model::new(&read(text, base)?.spec)?);
    let model = dynamics.model().clone();
    let mut random = Random(1);
    let mut samples = Vec::new();
    for _ in 0..100 {
        let mut state = State::new(&model);
        if let Some(base) = &mut state.base {
            base.orientation = UnitQuat::from_rotation_vector(random.vector(1.8));
            base.position = random.vector(2.0);
            base.velocity = MotionVec {
                angular: random.vector(5.0),
                linear: random.vector(3.0),
            };
        }
        state.positions.fill_with(|| random.within(3.0));
        state.velocities.fill_with(|| random.within(5.0));
        let mut efforts = vec![0.0; model.coordinate_count()];
        efforts.fill_with(|| random.within(2.0));

        let mut matrix = MassMatrix::new(&model);
        dynamics.mass_matrix(&state, &mut matrix)?;
        let rows: Vec<&[f64]> = (0..matrix.size()).map(|row| matrix.row(row)).collect();
        let mut acceleration = Acceleration::new(&model);
        let loads = Loads::new(&model, Vec3::Z * -GRAVITY);
        dynamics.forward(&state, &loads, &efforts, &mut acceleration)?;
        samples.push(format!(
            r#"{{"state":{},"efforts":{efforts:?},"mass":{rows:?},"angular":{:?},"linear":{:?},"joints":{:?}}}"#,
            state_json(&state),
            list(acceleration.base.angular),
            list(acceleration.base.linear),
            acceleration.joints
        ));
    }
    Ok(format!(
        r#"{{"robot":"{name}","joints":{:?},"samples":[{}]}}"#,
        joints(&model),
        samples.join(",")
    ))
}

/// Un objeto suelto y macizo.
struct Body {
    shape: Shape,
    mass: f64,
    friction: f64,
    start: FloatingBase,
}

impl Body {
    fn at(shape: Shape, mass: f64, friction: f64, position: Vec3) -> Self {
        Self {
            shape,
            mass,
            friction,
            start: FloatingBase {
                position,
                ..FloatingBase::AT_REST
            },
        }
    }

    fn moments(&self) -> [f64; 3] {
        match self.shape {
            Shape::Sphere { radius } => [0.4 * self.mass * radius * radius; 3],
            Shape::Box { half_size: h } => {
                let side = |a: f64, b: f64| self.mass / 3.0 * (a * a + b * b);
                [side(h.y, h.z), side(h.x, h.z), side(h.x, h.y)]
            }
            Shape::Capsule {
                radius: r,
                half_length: l,
            } => {
                let (rod, ends) = (2.0 * l, 4.0 / 3.0 * r);
                let (rod_mass, ends_mass) = (
                    self.mass * rod / (rod + ends),
                    self.mass * ends / (rod + ends),
                );
                let across = rod_mass * (rod * rod / 12.0 + r * r / 4.0)
                    + ends_mass * (0.4 * r * r + l * l + 0.75 * l * r);
                let along = rod_mass * r * r / 2.0 + ends_mass * 0.4 * r * r;
                [across, across, along]
            }
        }
    }

    fn model(&self) -> Outcome<Model> {
        let [x, y, z] = self.moments();
        Ok(Model::new(&ModelSpec {
            name: "object".to_owned(),
            base: Base::Floating,
            links: vec![LinkSpec {
                name: "object".to_owned(),
                inertia: RigidInertia::new(self.mass, Vec3::ZERO, SymMat3::diagonal(x, y, z))?,
                colliders: vec![Collider {
                    shape: self.shape,
                    pose: Transform::IDENTITY,
                    friction: self.friction,
                }],
            }],
            joints: Vec::new(),
        })?)
    }

    fn json(&self, end: Option<FloatingBase>) -> String {
        let (kind, size) = match self.shape {
            Shape::Sphere { radius } => ("sphere", vec![radius]),
            Shape::Capsule {
                radius,
                half_length,
            } => ("capsule", vec![radius, half_length]),
            Shape::Box { half_size } => ("box", list(half_size).to_vec()),
        };
        format!(
            r#"{{"kind":"{kind}","size":{size:?},"mass":{:?},"moments":{:?},"friction":{:?},"start":{},"end":{}}}"#,
            self.mass,
            self.moments(),
            self.friction,
            base_json(Some(self.start)),
            base_json(end)
        )
    }
}

fn loose(
    name: &str,
    gravity: Vec3,
    seconds: f64,
    exact: Option<f64>,
    bodies: &[Body],
) -> Outcome<String> {
    let mut world = World::new(Settings::new(TIMESTEP))?;
    world.set_gravity(gravity)?;
    world.add_plane(Plane::GROUND, 1.0)?;
    let mut ids = Vec::new();
    for body in bodies {
        let id = world.add_robot(body.model()?);
        world.robot_mut(id).state_mut().base = Some(body.start);
        ids.push(id);
    }
    run(&mut world, seconds)?;
    let bodies: Vec<String> = bodies
        .iter()
        .zip(ids)
        .map(|(body, id)| body.json(world.robot(id).state().base))
        .collect();
    let exact = exact.map_or("null".to_owned(), |exact| format!("{exact:?}"));
    Ok(format!(
        r#"{{"name":"{name}","gravity":{:?},"seconds":{seconds:?},"exact":{exact},"bodies":[{}]}}"#,
        list(gravity),
        bodies.join(",")
    ))
}

fn run(world: &mut World, seconds: f64) -> Outcome<()> {
    for _ in 0..(seconds / TIMESTEP).round() as usize {
        world.step()?;
    }
    Ok(())
}

/// En una cuesta, mirada con la cuesta horizontal: lo que se inclina es la gravedad.
fn slope(degrees: f64) -> Vec3 {
    let (sin, cos) = degrees.to_radians().sin_cos();
    Vec3::new(sin, 0.0, -cos) * GRAVITY
}

fn loose_scenes() -> Outcome<Vec<String>> {
    let level = Vec3::Z * -GRAVITY;
    let cube = Shape::Box {
        half_size: Vec3::new(0.1, 0.1, 0.1),
    };
    // El suelo tiene un coeficiente de uno, y el del par es la media geométrica.
    let mu = |pair: f64| pair * pair;

    let steep = slope(35.0);
    let sliding = steep.x + 0.5 * steep.z;
    let mut braking = Body::at(cube, 1.0, mu(0.4), Vec3::Z * 0.1);
    braking.start.velocity.linear = Vec3::X * 2.0;
    let gentle = slope(20.0);
    let ball = Shape::Sphere { radius: 0.1 };
    let mut falling = Body::at(
        Shape::Box {
            half_size: Vec3::new(0.05, 0.1, 0.2),
        },
        1.0,
        mu(0.6),
        Vec3::Z * 0.4,
    );
    falling.start.orientation = UnitQuat::from_rotation_vector(Vec3::Y * 0.5);
    let mut skidding = Body::at(ball, 1.0, mu(0.3), Vec3::Z * 0.1);
    skidding.start.velocity.linear = Vec3::X * 2.0;
    let capsule = Shape::Capsule {
        radius: 0.05,
        half_length: 0.15,
    };
    let mut toppling = Body::at(capsule, 1.0, mu(0.5), Vec3::Z * 0.2);
    toppling.start.orientation = UnitQuat::from_rotation_vector(Vec3::Y * 0.1);
    let tower: Vec<Body> = (0..5)
        .map(|level| {
            let height = 0.1 + 0.2 * f64::from(level);
            Body::at(cube, 1.0, 0.6, Vec3::Z * height)
        })
        .collect();
    // Resbala hasta que rueda, con 5/7 de su velocidad, y sigue así.
    let slowing = 0.3 * GRAVITY;
    let until = 2.0 * 2.0 / (7.0 * slowing);
    let skid = 2.0 * until - 0.5 * slowing * until * until + (1.0 - until) * 2.0 * 5.0 / 7.0;

    Ok(vec![
        loose(
            "slide",
            steep,
            1.0,
            Some(0.5 * sliding),
            &[Body::at(cube, 1.0, mu(0.5), Vec3::Z * 0.1)],
        )?,
        loose(
            "brake",
            level,
            1.0,
            Some(2.0 * 2.0 / (2.0 * 0.4 * GRAVITY)),
            &[braking],
        )?,
        loose(
            "roll",
            gentle,
            1.0,
            Some(5.0 / 14.0 * gentle.x),
            &[Body::at(ball, 1.0, mu(0.8), Vec3::Z * 0.1)],
        )?,
        loose("skid", level, 1.0, Some(skid), &[skidding])?,
        loose("tower", level, 2.0, Some(0.9), &tower)?,
        loose("fall", level, 3.0, None, &[falling])?,
        loose("topple", level, 1.0, None, &[toppling])?,
    ])
}

/// Una escena con un robot: cómo empieza, qué se le pide y cómo acaba.
struct Scene {
    name: &'static str,
    robot: (&'static str, &'static str),
    base: Base,
    start: Option<FloatingBase>,
    /// Lo que se le añade a la postura de partida, por articulación.
    lifted: Option<(&'static str, f64)>,
    /// Terminaciones de nombre y ángulos.
    pose: &'static [(&'static str, f64)],
    powered: bool,
    seconds: f64,
}

/// Sin retraso en los motores, que `MuJoCo` no tiene de la misma forma.
fn without_delay(drive: &Drive) -> JointPhysics {
    let mut physics = JointPhysics::from(drive);
    if let Some(motor) = &mut physics.motor {
        motor.delay = 0.0;
    }
    physics
}

impl Scene {
    fn json(&self) -> Outcome<String> {
        let urdf = read(self.robot.1, self.base)?;
        let mut world = World::new(Settings::new(TIMESTEP))?;
        world.set_gravity(Vec3::Z * -GRAVITY)?;
        world.add_plane(Plane::GROUND, FRICTION)?;
        let id = world.add_robot(Model::new(&urdf.spec)?);
        let targets = self.prepare(&mut world, id, &urdf.drives)?;
        let start = state_json(world.robot(id).state());
        run(&mut world, self.seconds)?;
        let holding: f64 = world.contacts().map(|contact| contact.force.z).sum();
        Ok(format!(
            r#"{{"name":"{}","robot":"{}","joints":{:?},"seconds":{:?},"targets":{targets},"start":{start},"end":{},"holding":{holding:?}}}"#,
            self.name,
            self.robot.0,
            joints(world.robot(id).model()),
            self.seconds,
            state_json(world.robot(id).state())
        ))
    }

    /// Coloca el robot y manda sus motores. Devuelve lo que se le pide a cada articulación que tiene uno.
    fn prepare(&self, world: &mut World, id: RobotId, drives: &[Drive]) -> Outcome<String> {
        let robot = world.robot_mut(id);
        if self.start.is_some() {
            robot.state_mut().base = self.start;
        }
        let mut targets = Vec::new();
        for drive in drives {
            let Some(link) = robot.model().find_joint(&drive.joint) else {
                return Err(format!("{} is not a joint", drive.joint).into());
            };
            let joint = robot.model().links()[link.index()].joint.as_ref();
            let Some(coordinate) = joint.and_then(|joint| joint.coordinate) else {
                continue;
            };
            let angle = self
                .pose
                .iter()
                .find(|(ending, _)| drive.joint.ends_with(ending))
                .map_or(0.0, |&(_, angle)| angle);
            let lift = self
                .lifted
                .filter(|(joint, _)| drive.joint == *joint)
                .map_or(0.0, |(_, lift)| lift);
            robot.state_mut().positions[coordinate] = angle + lift;
            let physics = without_delay(drive);
            robot.set_joint(link, physics)?;
            if self.powered && physics.motor.is_some() {
                robot.command(link, Command::Position(angle))?;
                targets.push(format!(r#""{}":{angle:?}"#, drive.joint));
            }
        }
        Ok(format!("{{{}}}", targets.join(",")))
    }
}

fn robot_scenes() -> Outcome<Vec<String>> {
    const BENT: &[(&str, f64)] = &[("flexion", 0.7), ("knee", -1.4)];
    let bolted = Base::Fixed(Transform::IDENTITY);
    let at = |height: f64| FloatingBase {
        position: Vec3::Z * height,
        ..FloatingBase::AT_REST
    };
    let bent_height = 0.24 * 0.7f64.cos() + 0.015;
    let mut pushed = at(bent_height);
    pushed.velocity.linear = Vec3::new(0.0, 0.6, 0.0);
    let scene = |name, robot, base| Scene {
        name,
        robot,
        base,
        start: None,
        lifted: None,
        pose: BENT,
        powered: true,
        seconds: 2.0,
    };
    [
        Scene {
            pose: &[
                ("shoulder", 0.9),
                ("elbow", 1.0),
                ("wrist", 0.8),
                ("grip", 0.01),
            ],
            ..scene("arm holds", ARM, bolted)
        },
        Scene {
            start: Some(at(bent_height + 0.02)),
            ..scene("quadruped stands", QUADRUPED, Base::Floating)
        },
        Scene {
            start: Some(pushed),
            ..scene("quadruped pushed", QUADRUPED, Base::Floating)
        },
        Scene {
            start: Some(at(0.23)),
            powered: false,
            ..scene("quadruped collapses", QUADRUPED, Base::Floating)
        },
        Scene {
            lifted: Some(("lift", 0.32 * 0.4f64.cos() + 0.015 + 0.05)),
            pose: &[("hip", -0.4), ("knee", 0.8), ("ankle", -0.4)],
            seconds: 0.4,
            ..scene("hopper lands", HOPPER, bolted)
        },
    ]
    .iter()
    .map(Scene::json)
    .collect()
}
