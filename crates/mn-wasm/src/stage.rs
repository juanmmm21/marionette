use mn_learn::tasks::{
    Exhibit, Hit, Hop, Pick, Reach, STEPS_PER_ACTION, Start, TIMESTEP, TaskError, Variety, Walk,
};
use mn_learn::{End, Level, LevelError, Random, Tape, unpack};
use mn_math::{Rotation, Transform, UnitVec3, Vec3};
use mn_model::{JointKind, LinkId, Shape};
use mn_physics::{Pull, Robot, RobotId, WorldError};
use thiserror::Error;

/// Metros por segundo al cuadrado, los de la Tierra.
pub const GRAVITY: f64 = 9.81;
/// El del suelo. El de cada contacto es la media geométrica con el de lo que lo toca.
pub const FRICTION: f64 = 0.8;
/// Lo que se le pide al principio a los que van a algún sitio: metros y radianes por segundo.
pub const ORDER: (f64, f64) = (0.4, 0.3);

/// Lo deprisa que el muelle de la mano lleva a un robot entero a su sitio, en radianes por segundo.
const HAND_SPEED: f64 = 12.0;
/// Lo más que tira la mano, en pesos de lo que agarra.
const HAND_LIMIT: f64 = 4.0;
/// Lo que cambia un empujón la velocidad de lo que lo recibe, en metros por segundo.
const SHOVE: f64 = 0.6;
/// Los pasos que dura: cuatro centésimas.
const SHOVE_STEPS: u32 = 20;
/// Acciones que pasa en el suelo antes de volver a empezar: algo más de un segundo.
const FALLEN: u32 = 60;
/// Las que se queda con lo conseguido antes de ponerse con otra cosa.
const PROUD: u32 = 40;
/// Las que lo intenta antes de dejarlo: diez segundos.
const PATIENCE: u32 = 500;
/// Metros de la bola que marca un sitio.
const MARKER: f64 = 0.014;

/// Lo que sabe hacer cada robot.
pub const TASKS: [&str; 4] = ["walk", "hop", "reach", "pick"];

#[derive(Debug, Error)]
pub enum StageError {
    #[error("no robot has learned to \"{0}\"")]
    UnknownTask(String),
    #[error("level {0} has not been taught")]
    NoSuchLevel(usize),
    #[error("these levels are of another robot")]
    Misfit,
    #[error(transparent)]
    Levels(#[from] LevelError),
    #[error(transparent)]
    Task(#[from] TaskError),
    #[error(transparent)]
    World(#[from] WorldError),
}

/// Quién decide lo que hacen los motores.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mind {
    /// Nadie: se queda en la postura de la que parten las acciones.
    Still,
    /// El azar, que es con lo que empieza todo entrenamiento.
    Chance,
    /// Lo aprendido hasta un nivel, contando desde cero.
    Learned(usize),
}

/// A qué va pegado lo que se dibuja.
#[derive(Debug, Clone, Copy)]
enum Holder {
    Link(RobotId, LinkId),
    Scenery,
    /// Lo que busca el robot, si es un punto.
    Target,
}

/// De qué hace lo que se dibuja. La página le da un color a cada uno.
#[derive(Debug, Clone, Copy)]
enum Role {
    Body = 0,
    Joint = 1,
    Thing = 2,
    Scenery = 3,
    Target = 4,
}

#[derive(Debug, Clone, Copy)]
struct Piece {
    holder: Holder,
    pose: Transform,
    /// Tipo y medidas, como salen en [`Stage::shapes`].
    look: [f32; 4],
    role: Role,
}

/// Lo que tiene agarrado la mano.
#[derive(Debug, Clone, Copy)]
enum Held {
    Link(RobotId, Pull),
    /// La bola: lo que hay de la mano a su centro.
    Target(Vec3),
}

/// Un empujón a medias.
#[derive(Debug, Clone, Copy)]
struct Shove {
    hit: Hit,
    left: u32,
}

/// Un robot haciendo lo suyo, con lo que sabe y lo que le hace quien mira (ADR 0023).
pub struct Stage {
    task: Box<dyn Exhibit>,
    mind: Mind,
    levels: Vec<Level>,
    random: Random,
    observation: Vec<f32>,
    action: Vec<f32>,
    tape: Tape<f32>,
    pieces: Vec<Piece>,
    /// Pasos de física desde el principio, y desde la última acción.
    steps: u64,
    since_action: u32,
    /// Acciones que lleva caído, con lo suyo conseguido y con lo mismo entre manos.
    fallen: u32,
    proud: u32,
    trying: u32,
    order: (f64, f64),
    friction: f64,
    powered: bool,
    held: Option<Held>,
    /// Quien mira ha puesto la bola donde quería: ya no se mueve sola.
    claimed: bool,
    shove: Option<Shove>,
}

impl Stage {
    /// # Errors
    ///
    /// Si no hay ninguna tarea que se llame así.
    pub fn new(name: &str) -> Result<Self, StageError> {
        let variety = Variety::NONE;
        let task: Box<dyn Exhibit> = match name {
            "walk" => Box::new(Walk::new(variety)?),
            "hop" => Box::new(Hop::new(variety)?),
            "reach" => Box::new(Reach::new(variety)?),
            "pick" => Box::new(Pick::new(variety, Start::Beginning)?),
            _ => return Err(StageError::UnknownTask(name.to_owned())),
        };
        let mut stage = Self {
            mind: Mind::Chance,
            levels: Vec::new(),
            random: Random::new(0, 0),
            observation: vec![0.0; task.observation_size()],
            action: vec![0.0; task.action_size()],
            tape: Tape::default(),
            pieces: pieces(&*task),
            steps: 0,
            since_action: 0,
            fallen: 0,
            proud: 0,
            trying: 0,
            order: ORDER,
            friction: FRICTION,
            powered: true,
            held: None,
            claimed: false,
            shove: None,
            task,
        };
        stage.reset()?;
        Ok(stage)
    }

    /// Le da lo aprendido, de menos a más, en un fichero de [`mn_learn::pack`].
    ///
    /// # Errors
    ///
    /// Si el fichero está mal o es de otra tarea. Se queda con lo que sabía.
    pub fn teach(&mut self, bytes: &[u8]) -> Result<(), StageError> {
        let levels = unpack(bytes)?;
        let (sees, does) = (self.observation.len(), self.action.len());
        if levels.iter().any(|level| !level.policy.fits(sees, does)) {
            return Err(StageError::Misfit);
        }
        if matches!(self.mind, Mind::Learned(level) if level >= levels.len()) {
            self.mind = Mind::Chance;
        }
        self.levels = levels;
        Ok(())
    }

    #[must_use]
    pub fn levels(&self) -> &[Level] {
        &self.levels
    }

    /// Cambia quién decide, desde la acción siguiente.
    ///
    /// # Errors
    ///
    /// Si no se le ha enseñado ese nivel.
    pub fn set_mind(&mut self, mind: Mind) -> Result<(), StageError> {
        match mind {
            Mind::Learned(level) if level >= self.levels.len() => {
                return Err(StageError::NoSuchLevel(level));
            }
            _ => self.mind = mind,
        }
        Ok(())
    }

    #[must_use]
    pub fn robot(&self) -> &Robot {
        self.task.actor().robot()
    }

    /// Cinco números por forma: el tipo (0 esfera, 1 cápsula, 2 caja, 3 articulación), sus medidas y de qué
    /// hace (0 cuerpo, 1 articulación, 2 cosa suelta, 3 decorado, 4 lo que busca).
    #[must_use]
    pub fn shapes(&self) -> Vec<f32> {
        let numbers = |piece: &Piece| {
            let [kind, a, b, c] = piece.look;
            [kind, a, b, c, f32::from(piece.role as u8)]
        };
        self.pieces.iter().flat_map(numbers).collect()
    }

    /// Doce números por forma, en el mismo orden: las tres columnas de su giro y su posición.
    #[must_use]
    pub fn poses(&self) -> Vec<f32> {
        self.pieces
            .iter()
            .flat_map(|piece| {
                let pose = self.pose(piece);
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

    fn pose(&self, piece: &Piece) -> Transform {
        match piece.holder {
            Holder::Link(robot, link) => {
                self.task.actor().world().robot(robot).link_pose(link) * piece.pose
            }
            Holder::Scenery => piece.pose,
            Holder::Target => {
                let place = self.task.target().unwrap_or(Vec3::ZERO);
                Transform::new(Rotation::IDENTITY, place)
            }
        }
    }

    /// # Errors
    ///
    /// Si algo deja de tener sentido. Se queda como estaba antes del paso que falla.
    pub fn step(&mut self, count: u32) -> Result<(), StageError> {
        for _ in 0..count {
            if self.since_action == 0 {
                self.act()?;
            }
            let hit = self.shove.map(|shove| shove.hit);
            let actor = self.task.actor_mut();
            actor.set_hit(hit);
            actor.step()?;
            self.shove = self.shove.and_then(|shove| {
                let left = shove.left - 1;
                (left > 0).then_some(Shove { left, ..shove })
            });
            self.steps += 1;
            self.since_action += 1;
            if self.since_action == STEPS_PER_ACTION {
                self.since_action = 0;
                self.judge()?;
            }
        }
        Ok(())
    }

    fn act(&mut self) -> Result<(), StageError> {
        match self.mind {
            Mind::Still => self.action.fill(0.0),
            Mind::Chance => {
                for number in &mut self.action {
                    *number = self.random.normal() as f32;
                }
            }
            Mind::Learned(level) => {
                self.task.see(&mut self.observation);
                self.levels[level]
                    .policy
                    .act(&self.observation, &mut self.tape, &mut self.action);
            }
        }
        self.task.begin(&self.action);
        self.task.actor_mut().command()?;
        Ok(())
    }

    /// Mira cómo va después de cada acción: si se ha caído, si ya está o si no hay manera.
    fn judge(&mut self) -> Result<(), StageError> {
        let outcome = self.task.finish(&mut self.random, &mut self.observation);
        let solved = self.task.solved();
        self.task.linger();
        let count = |counter: u32, on: bool| if on { counter + 1 } else { 0 };
        // Sin motores o en la mano de alguien, estar por los suelos no es haberse caído.
        let left_alone = self.powered && self.held.is_none();
        let fallen = outcome.end == Some(End::Failed);
        self.fallen = count(self.fallen, fallen && left_alone);
        self.proud = count(self.proud, solved && left_alone);
        self.trying = count(self.trying, left_alone);
        if self.fallen >= FALLEN {
            self.start()?;
        } else if !self.claimed && (self.proud >= PROUD || self.trying >= PATIENCE) {
            (self.proud, self.trying) = (0, 0);
            self.task.another(&mut self.random)?;
        }
        Ok(())
    }

    /// Pone al robot al principio de un episodio.
    fn start(&mut self) -> Result<(), StageError> {
        self.task.reset(&mut self.random, &mut self.observation)?;
        self.task.linger();
        self.task.steer(self.order.0, self.order.1);
        self.task.actor_mut().set_floor(self.friction)?;
        self.since_action = 0;
        (self.fallen, self.proud, self.trying) = (0, 0, 0);
        (self.held, self.shove, self.claimed) = (None, None, false);
        Ok(())
    }

    /// Vuelve al principio y suelta lo que haya agarrado. Lo que sigue es siempre lo mismo. Los motores, la
    /// gravedad, el suelo, la orden y lo que sabe siguen como estaban.
    ///
    /// # Errors
    ///
    /// No debería: la tarea ya empezó igual al crearla.
    pub fn reset(&mut self) -> Result<(), StageError> {
        self.random = Random::new(0, 0);
        self.steps = 0;
        self.start()
    }

    /// Lo que se le pide a los que van a algún sitio: avanzar, en metros por segundo, y girar hacia su
    /// izquierda, en radianes por segundo.
    pub fn steer(&mut self, ahead: f64, turn: f64) {
        if ahead.is_finite() && turn.is_finite() {
            self.order = (ahead, turn);
            self.task.steer(ahead, turn);
        }
    }

    /// Agarra la forma `piece` por un punto del mundo. Devuelve `false` si no hay tal forma o no se mueve.
    ///
    /// # Errors
    ///
    /// Si el punto no es finito.
    pub fn grab(&mut self, piece: usize, point: Vec3) -> Result<bool, StageError> {
        self.release()?;
        let held = match self.pieces.get(piece).map(|piece| piece.holder) {
            Some(Holder::Link(robot, link)) => {
                let body = self.task.actor().world().robot(robot);
                let mass = mass(body);
                Held::Link(
                    robot,
                    Pull {
                        link,
                        point: body.link_pose(link).point_to_child(point),
                        target: point,
                        stiffness: mass * HAND_SPEED * HAND_SPEED,
                        damping: 2.0 * mass * HAND_SPEED,
                        limit: HAND_LIMIT * mass * GRAVITY,
                    },
                )
            }
            Some(Holder::Target) if point.is_finite() => {
                self.claimed = true;
                Held::Target(self.task.target().unwrap_or(point) - point)
            }
            _ => return Ok(false),
        };
        self.hold(held)?;
        Ok(true)
    }

    fn hold(&mut self, held: Held) -> Result<(), StageError> {
        if let Held::Link(robot, pull) = held {
            let world = self.task.actor_mut().world_mut();
            world.robot_mut(robot).set_pull(Some(pull))?;
        }
        self.held = Some(held);
        Ok(())
    }

    /// Lleva la mano a otro punto del mundo. Si no hay nada agarrado, no hace nada.
    ///
    /// # Errors
    ///
    /// Si el punto no es finito.
    pub fn drag(&mut self, target: Vec3) -> Result<(), StageError> {
        match self.held {
            Some(Held::Link(robot, pull)) => self.hold(Held::Link(robot, Pull { target, ..pull })),
            Some(Held::Target(offset)) => {
                if target.is_finite() {
                    self.task.set_target(target + offset);
                }
                Ok(())
            }
            None => Ok(()),
        }
    }

    /// Suelta lo que haya agarrado.
    ///
    /// # Errors
    ///
    /// No debería: soltar siempre se puede.
    pub fn release(&mut self) -> Result<(), StageError> {
        if let Some(Held::Link(robot, _)) = self.held.take() {
            let world = self.task.actor_mut().world_mut();
            world.robot_mut(robot).set_pull(None)?;
        }
        Ok(())
    }

    /// Dónde está ahora el punto agarrado, si se tira de algo.
    #[must_use]
    pub fn grabbed(&self) -> Option<Vec3> {
        let Some(Held::Link(robot, pull)) = self.held else {
            return None;
        };
        let robot = self.task.actor().world().robot(robot);
        Some(robot.link_pose(pull.link).point_to_parent(pull.point))
    }

    /// Da un empujón a la forma `piece` en un punto del mundo. De `direction` solo cuenta hacia dónde va.
    /// Devuelve `false` si no hay tal forma, no se mueve o la dirección no es ninguna.
    pub fn shove(&mut self, piece: usize, point: Vec3, direction: Vec3) -> bool {
        let holder = self.pieces.get(piece).map(|piece| piece.holder);
        let (Some(Holder::Link(robot, link)), Ok(direction)) = (holder, UnitVec3::new(direction))
        else {
            return false;
        };
        if !point.is_finite() {
            return false;
        }
        let body = self.task.actor().world().robot(robot);
        let seconds = f64::from(SHOVE_STEPS) * TIMESTEP;
        self.shove = Some(Shove {
            hit: Hit {
                robot,
                link,
                point: body.link_pose(link).point_to_child(point),
                force: direction.get() * (mass(body) * SHOVE / seconds),
            },
            left: SHOVE_STEPS,
        });
        true
    }

    /// Seis números por contacto que empuja: el punto y la fuerza, en pesos del robot en la Tierra. La
    /// fuerza es la que recibe el robot, o lo que se apoya en el suelo.
    #[must_use]
    pub fn contacts(&self) -> Vec<f32> {
        let actor = self.task.actor();
        let weight = actor.mass() * GRAVITY;
        actor
            .world()
            .contacts()
            .filter(|contact| contact.force.norm() > 1e-6 * weight)
            .flat_map(|contact| {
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
        let world = self.task.actor_mut().world_mut();
        Ok(world.set_gravity(Vec3::Z * -gravity)?)
    }

    /// El rozamiento del suelo. El de cada contacto es la media geométrica con el del robot.
    ///
    /// # Errors
    ///
    /// Si es negativo o no es finito.
    pub fn set_friction(&mut self, friction: f64) -> Result<(), StageError> {
        self.task.actor_mut().set_floor(friction)?;
        self.friction = friction;
        Ok(())
    }

    /// Enciende o apaga todos los motores.
    ///
    /// # Errors
    ///
    /// No debería: los motores ya aceptaron las mismas órdenes.
    pub fn set_powered(&mut self, powered: bool) -> Result<(), StageError> {
        self.powered = powered;
        let actor = self.task.actor_mut();
        actor.set_powered(powered);
        Ok(actor.command()?)
    }

    /// Segundos desde el principio.
    #[must_use]
    pub fn time(&self) -> f64 {
        self.steps as f64 * TIMESTEP
    }
}

fn mass(robot: &Robot) -> f64 {
    let links = robot.model().links().iter();
    links.map(|link| link.inertia.mass()).sum()
}

/// Tipo y medidas de una forma.
fn look(shape: Shape) -> [f32; 4] {
    match shape {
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
    }
}

/// Lo que choca, un disco en cada articulación que gira con motor y una bola en lo que busca.
fn pieces(task: &dyn Exhibit) -> Vec<Piece> {
    let actor = task.actor();
    let mut pieces = Vec::new();
    for (index, id) in actor.everyone().enumerate() {
        let model = actor.world().robot(id).model();
        let role = if index == 0 { Role::Body } else { Role::Thing };
        for (link, spec) in model.link_ids().zip(model.links()) {
            let holder = Holder::Link(id, link);
            pieces.extend(spec.colliders.iter().map(|collider| Piece {
                holder,
                pose: collider.pose,
                look: look(collider.shape),
                role,
            }));
            let kind = spec.joint.as_ref().map(|joint| joint.kind);
            let (Some(JointKind::Revolute { axis, .. }), Some(collider)) =
                (kind, spec.colliders.first())
            else {
                continue;
            };
            if index > 0 || actor.driven().all(|driven| driven != link) {
                continue;
            }
            // Tan gorda como lo que mueve, y asomando un poco por los lados para que se vea.
            let size = match collider.shape {
                Shape::Sphere { radius } | Shape::Capsule { radius, .. } => radius,
                Shape::Box { half_size } => half_size.x.min(half_size.y).min(half_size.z),
            };
            pieces.push(Piece {
                holder,
                pose: Transform::new(from_z_to(axis), Vec3::ZERO),
                look: [3.0, 0.8 * size as f32, 1.12 * size as f32, 0.0],
                role: Role::Joint,
            });
        }
    }
    pieces.extend(actor.world().obstacles().map(|collider| Piece {
        holder: Holder::Scenery,
        pose: collider.pose,
        look: look(collider.shape),
        role: Role::Scenery,
    }));
    pieces.extend(task.target().map(|_| Piece {
        holder: Holder::Target,
        pose: Transform::IDENTITY,
        look: look(Shape::Sphere { radius: MARKER }),
        role: Role::Target,
    }));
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
