use mn_math::{Rotation, Transform, UnitVec3, Vec3};
use mn_model::{
    Base, JointKind, LinkId, Model, ModelError, Plane, Shape, UrdfError, UrdfOptions, read_urdf,
};
use mn_physics::{
    Command, FloatingBase, JointPhysics, Robot, RobotId, Settings, State, World, WorldError,
};
use thiserror::Error;

/// Segundos que dura un paso. El reloj de la página decide cuántos tocan, nunca lo que duran.
pub const TIMESTEP: f64 = 1e-3;
const GRAVITY: f64 = 9.81;
const FRICTION: f64 = 0.8;

/// Un robot y cómo empieza.
#[derive(Debug, Clone, Copy)]
pub struct Entry {
    pub name: &'static str,
    urdf: &'static str,
    /// La altura a la que empieza, si va suelto.
    floats_at: Option<f64>,
    /// Los ángulos a los que se le pide estar, por la terminación del nombre de la articulación.
    pose: &'static [(&'static str, f64)],
    /// Lo que empieza en otro sitio y no tiene motor que lo lleve.
    start: &'static [(&'static str, f64)],
}

/// Los de `robots/`.
pub const ROBOTS: [Entry; 3] = [
    Entry {
        name: "quadruped",
        urdf: include_str!("../../../robots/quadruped.urdf"),
        floats_at: Some(0.25),
        pose: &[("flexion", 0.7), ("knee", -1.4)],
        start: &[],
    },
    Entry {
        name: "arm",
        urdf: include_str!("../../../robots/arm.urdf"),
        floats_at: None,
        pose: &[
            ("shoulder", 0.9),
            ("elbow", 1.0),
            ("wrist", 0.8),
            ("grip", 0.01),
        ],
        start: &[],
    },
    Entry {
        name: "hopper",
        urdf: include_str!("../../../robots/hopper.urdf"),
        floats_at: None,
        pose: &[("hip", -0.4), ("knee", 0.8), ("ankle", -0.4)],
        start: &[("lift", 0.36)],
    },
];

#[derive(Debug, Error)]
pub enum StageError {
    #[error("there is no robot called \"{0}\"")]
    UnknownRobot(String),
    #[error(transparent)]
    Urdf(#[from] UrdfError),
    #[error(transparent)]
    Model(#[from] ModelError),
    #[error(transparent)]
    World(#[from] WorldError),
}

/// Algo que se dibuja, pegado a un eslabón.
#[derive(Debug, Clone, Copy)]
struct Piece {
    link: LinkId,
    pose: Transform,
    /// Tipo y medidas, como salen en [`Stage::shapes`].
    look: [f32; 4],
}

/// Un robot en un suelo, con sus motores y una postura en la que empezar.
#[derive(Debug, Clone)]
pub struct Stage {
    world: World,
    robot: RobotId,
    home: State,
    /// Lo que se le pide a cada motor cuando están encendidos.
    targets: Vec<(LinkId, f64)>,
    powered: bool,
    pieces: Vec<Piece>,
    /// Los pasos que llevaba el mundo cuando empezó de nuevo.
    since: u64,
}

impl Stage {
    /// # Errors
    ///
    /// Si no hay ningún robot que se llame así.
    pub fn new(name: &str) -> Result<Self, StageError> {
        let entry = ROBOTS
            .iter()
            .find(|entry| entry.name == name)
            .ok_or_else(|| StageError::UnknownRobot(name.to_owned()))?;
        let urdf = read_urdf(
            entry.urdf,
            UrdfOptions {
                base: match entry.floats_at {
                    Some(_) => Base::Floating,
                    None => Base::Fixed(Transform::IDENTITY),
                },
                friction: FRICTION,
            },
        )?;
        let mut world = World::new(Settings::new(TIMESTEP))?;
        world.set_gravity(Vec3::Z * -GRAVITY)?;
        world.add_plane(Plane::GROUND, FRICTION)?;
        let id = world.add_robot(Model::new(&urdf.spec)?);
        let robot = world.robot_mut(id);
        robot.fit(&urdf.drives)?;

        let mut home = State::new(robot.model());
        home.base = entry.floats_at.map(|height| FloatingBase {
            position: Vec3::Z * height,
            ..FloatingBase::AT_REST
        });
        let mut targets = Vec::new();
        for (link, joint) in robot.model().link_ids().zip(robot.model().links()) {
            let Some(joint) = &joint.joint else { continue };
            let Some(coordinate) = joint.coordinate else {
                continue;
            };
            let named = |list: &[(&str, f64)]| {
                let found = list.iter().find(|(ending, _)| joint.name.ends_with(ending));
                found.map(|&(_, value)| value)
            };
            let angle = named(entry.pose).unwrap_or(0.0);
            home.positions[coordinate] = named(entry.start).unwrap_or(angle);
            let drive = urdf.drives.iter().find(|drive| drive.joint == joint.name);
            if drive.is_some_and(|drive| JointPhysics::from(drive).motor.is_some()) {
                targets.push((link, angle));
            }
        }
        let mut stage = Self {
            pieces: pieces(robot, &targets),
            world,
            robot: id,
            home,
            targets,
            powered: true,
            since: 0,
        };
        stage.reset()?;
        Ok(stage)
    }

    #[must_use]
    pub fn robot(&self) -> &Robot {
        self.world.robot(self.robot)
    }

    /// Cuatro números por forma: el tipo (0 esfera, 1 cápsula, 2 caja, 3 articulación) y sus medidas.
    #[must_use]
    pub fn shapes(&self) -> Vec<f32> {
        self.pieces.iter().flat_map(|piece| piece.look).collect()
    }

    /// Doce números por forma, en el mismo orden: las tres columnas de su giro y su posición.
    #[must_use]
    pub fn poses(&self) -> Vec<f32> {
        let robot = self.robot();
        self.pieces
            .iter()
            .flat_map(|piece| {
                let pose = robot.link_pose(piece.link) * piece.pose;
                [
                    pose.rotation * Vec3::X,
                    pose.rotation * Vec3::Y,
                    pose.rotation * Vec3::Z,
                    pose.translation,
                ]
            })
            .flat_map(|column| [column.x as f32, column.y as f32, column.z as f32])
            .collect()
    }

    /// # Errors
    ///
    /// Si el robot deja de tener sentido. Se queda como estaba antes del paso que falla.
    pub fn step(&mut self, count: u32) -> Result<(), StageError> {
        for _ in 0..count {
            self.world.step()?;
        }
        Ok(())
    }

    /// Vuelve al principio. Los motores siguen como estaban.
    ///
    /// # Errors
    ///
    /// No debería: el robot ya aceptó las mismas órdenes al crearlo.
    pub fn reset(&mut self) -> Result<(), StageError> {
        let robot = self.world.robot_mut(self.robot);
        robot.reset();
        robot.state_mut().clone_from(&self.home);
        self.since = self.world.steps();
        self.set_powered(self.powered)
    }

    /// Enciende o apaga todos los motores.
    ///
    /// # Errors
    ///
    /// No debería: el robot ya aceptó las mismas órdenes al crearlo.
    pub fn set_powered(&mut self, powered: bool) -> Result<(), StageError> {
        self.powered = powered;
        let robot = self.world.robot_mut(self.robot);
        for &(link, angle) in &self.targets {
            let command = if powered {
                Command::Position(angle)
            } else {
                Command::Off
            };
            robot.command(link, command)?;
        }
        Ok(())
    }

    /// Segundos desde el principio.
    #[must_use]
    pub fn time(&self) -> f64 {
        (self.world.steps() - self.since) as f64 * TIMESTEP
    }
}

/// Lo que choca, y un disco en cada articulación con motor.
fn pieces(robot: &Robot, targets: &[(LinkId, f64)]) -> Vec<Piece> {
    let mut pieces = Vec::new();
    for (id, link) in robot.model().link_ids().zip(robot.model().links()) {
        for collider in &link.colliders {
            let look = match collider.shape {
                Shape::Sphere { radius } => [0.0, radius as f32, 0.0, 0.0],
                Shape::Capsule {
                    radius,
                    half_length,
                } => [1.0, radius as f32, half_length as f32, 0.0],
                Shape::Box { half_size } => [
                    2.0,
                    half_size.x as f32,
                    half_size.y as f32,
                    half_size.z as f32,
                ],
            };
            pieces.push(Piece {
                link: id,
                pose: collider.pose,
                look,
            });
        }
        let kind = link.joint.as_ref().map(|joint| joint.kind);
        let (Some(JointKind::Revolute { axis, .. }), Some(collider)) =
            (kind, link.colliders.first())
        else {
            continue;
        };
        if targets.iter().all(|&(driven, _)| driven != id) {
            continue;
        }
        // Tan gorda como lo que mueve, y asomando un poco por los lados para que se vea.
        let size = match collider.shape {
            Shape::Sphere { radius } | Shape::Capsule { radius, .. } => radius,
            Shape::Box { half_size } => half_size.x.min(half_size.y).min(half_size.z),
        };
        pieces.push(Piece {
            link: id,
            pose: Transform::new(from_z_to(axis), Vec3::ZERO),
            look: [3.0, 0.8 * size as f32, 1.12 * size as f32, 0.0],
        });
    }
    pieces
}

/// El giro más corto que lleva Z a `axis`.
fn from_z_to(axis: UnitVec3) -> Rotation {
    let direction = axis.get();
    // Si ya van a la par no hay giro que dar: un disco es igual del derecho que del revés.
    UnitVec3::new(Vec3::Z.cross(direction)).map_or(Rotation::IDENTITY, |around| {
        Rotation::from_axis_angle(around, direction.z.clamp(-1.0, 1.0).acos())
    })
}
