use mn_math::{ForceVec, Rotation, Transform, UnitVec3, Vec3};
use mn_model::{
    Base, JointKind, LinkId, Model, ModelError, Plane, Shape, UrdfError, UrdfOptions, read_urdf,
};
use mn_physics::{
    Command, FloatingBase, JointPhysics, PlaneId, Pull, Robot, RobotId, Settings, State, World,
    WorldError,
};
use thiserror::Error;

/// Segundos que dura un paso. El reloj de la página decide cuántos tocan, nunca lo que duran.
pub const TIMESTEP: f64 = 1e-3;
/// Metros por segundo al cuadrado, los de la Tierra.
pub const GRAVITY: f64 = 9.81;
/// El del suelo y el de los eslabones que no digan otra cosa.
pub const FRICTION: f64 = 0.8;

/// Lo deprisa que el muelle de la mano lleva a un robot entero a su sitio, en radianes por segundo.
const HAND_SPEED: f64 = 12.0;
/// Lo más que tira la mano, en pesos del robot.
const HAND_LIMIT: f64 = 4.0;
/// Lo que cambia un empujón la velocidad del robot entero, en metros por segundo.
const SHOVE: f64 = 0.6;
/// Lo que dura.
const SHOVE_STEPS: u32 = 40;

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

/// Un empujón a medias.
#[derive(Debug, Clone, Copy)]
struct Shove {
    link: LinkId,
    /// En el marco del eslabón, para que siga dando en el mismo sitio.
    point: Vec3,
    /// En los ejes del mundo.
    force: Vec3,
    left: u32,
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
    floor: PlaneId,
    /// Kilos del robot entero.
    mass: f64,
    pull: Option<Pull>,
    shove: Option<Shove>,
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
        let floor = world.add_plane(Plane::GROUND, FRICTION)?;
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
            mass: robot
                .model()
                .links()
                .iter()
                .map(|link| link.inertia.mass())
                .sum(),
            floor,
            pull: None,
            shove: None,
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
            self.apply_shove();
            self.world.step()?;
        }
        Ok(())
    }

    fn apply_shove(&mut self) {
        let robot = self.world.robot_mut(self.robot);
        robot.external_mut().fill(ForceVec::ZERO);
        let Some(shove) = &mut self.shove else { return };
        let to_link = robot.link_pose(shove.link).rotation.inverse();
        robot.external_mut()[shove.link.index()] =
            ForceVec::at_point(to_link * shove.force, shove.point);
        shove.left -= 1;
        if shove.left == 0 {
            self.shove = None;
        }
    }

    /// Agarra la forma `piece` por un punto del mundo. Devuelve `false` si no hay tal forma.
    ///
    /// # Errors
    ///
    /// Si el punto no es finito.
    pub fn grab(&mut self, piece: usize, point: Vec3) -> Result<bool, StageError> {
        let Some(piece) = self.pieces.get(piece) else {
            return Ok(false);
        };
        let pull = Pull {
            link: piece.link,
            point: self.robot().link_pose(piece.link).point_to_child(point),
            target: point,
            stiffness: self.mass * HAND_SPEED * HAND_SPEED,
            damping: 2.0 * self.mass * HAND_SPEED,
            limit: HAND_LIMIT * self.mass * GRAVITY,
        };
        self.set_pull(Some(pull))?;
        Ok(true)
    }

    /// Lleva la mano a otro punto del mundo. Si no hay nada agarrado, no hace nada.
    ///
    /// # Errors
    ///
    /// Si el punto no es finito.
    pub fn drag(&mut self, target: Vec3) -> Result<(), StageError> {
        self.set_pull(self.pull.map(|pull| Pull { target, ..pull }))
    }

    /// Suelta lo que haya agarrado.
    ///
    /// # Errors
    ///
    /// No debería: soltar siempre se puede.
    pub fn release(&mut self) -> Result<(), StageError> {
        self.set_pull(None)
    }

    fn set_pull(&mut self, pull: Option<Pull>) -> Result<(), StageError> {
        self.world.robot_mut(self.robot).set_pull(pull)?;
        self.pull = pull;
        Ok(())
    }

    /// Dónde está ahora el punto agarrado, si lo hay.
    #[must_use]
    pub fn grabbed(&self) -> Option<Vec3> {
        let pull = self.pull?;
        Some(
            self.robot()
                .link_pose(pull.link)
                .point_to_parent(pull.point),
        )
    }

    /// Da un empujón a la forma `piece` en un punto del mundo. De `direction` solo cuenta hacia dónde va.
    /// Devuelve `false` si no hay tal forma o la dirección no es ninguna.
    pub fn shove(&mut self, piece: usize, point: Vec3, direction: Vec3) -> bool {
        let (Some(piece), Ok(direction)) = (self.pieces.get(piece), UnitVec3::new(direction))
        else {
            return false;
        };
        if !point.is_finite() {
            return false;
        }
        let seconds = f64::from(SHOVE_STEPS) * TIMESTEP;
        self.shove = Some(Shove {
            link: piece.link,
            point: self.robot().link_pose(piece.link).point_to_child(point),
            force: direction.get() * (self.mass * SHOVE / seconds),
            left: SHOVE_STEPS,
        });
        true
    }

    /// Seis números por contacto que empuja: el punto y la fuerza, en pesos del robot en la Tierra. La
    /// fuerza es la que recibe el robot.
    #[must_use]
    pub fn contacts(&self) -> Vec<f32> {
        let weight = self.mass * GRAVITY;
        self.world
            .contacts()
            .filter(|contact| contact.force.norm() > 1e-6 * weight)
            .flat_map(|contact| {
                // La fuerza es la que recibe el primero. Con el suelo, el robot siempre lo es.
                let (point, force) = (contact.contact.point, contact.force * weight.recip());
                [point.x, point.y, point.z, force.x, force.y, force.z]
            })
            .map(|x| x as f32)
            .collect()
    }

    /// Metros por segundo al cuadrado, hacia abajo.
    ///
    /// # Errors
    ///
    /// Si no es un número finito.
    pub fn set_gravity(&mut self, gravity: f64) -> Result<(), StageError> {
        Ok(self.world.set_gravity(Vec3::Z * -gravity)?)
    }

    /// El rozamiento del suelo. El de cada contacto es la media geométrica con el del robot.
    ///
    /// # Errors
    ///
    /// Si es negativo o no es finito.
    pub fn set_friction(&mut self, friction: f64) -> Result<(), StageError> {
        Ok(self.world.set_plane_friction(self.floor, friction)?)
    }

    /// Vuelve al principio y suelta el robot. Los motores, la gravedad y el suelo siguen como estaban.
    ///
    /// # Errors
    ///
    /// No debería: el robot ya aceptó las mismas órdenes al crearlo.
    pub fn reset(&mut self) -> Result<(), StageError> {
        let robot = self.world.robot_mut(self.robot);
        robot.reset();
        robot.state_mut().clone_from(&self.home);
        self.pull = None;
        self.shove = None;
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
