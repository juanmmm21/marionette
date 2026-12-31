use mn_math::{Transform, Vec3};
use mn_model::{Collider, LinkId, Model, Plane, Shape};

use crate::contact::{ContactRows, ContactSpec};
use crate::{Contact, Manifold, Robot, WorldError, collide, collide_plane};

/// Cómo se resuelve cada paso.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Segundos.
    pub timestep: f64,
    /// Lo más que se repasan articulaciones y contactos hasta que todos cumplen su ley a la vez.
    pub sweeps: usize,
    /// Se deja de repasar cuando ninguna velocidad cambia más que esto, en radianes o metros por
    /// segundo.
    pub tolerance: f64,
    /// Metros a los que dos formas ya se tienen en cuenta, además de lo que se puedan acercar en el paso.
    pub margin: f64,
}

impl Settings {
    /// Lo de costumbre, con este paso.
    #[must_use]
    pub const fn new(timestep: f64) -> Self {
        Self {
            timestep,
            sweeps: 100,
            tolerance: 1e-10,
            margin: 0.005,
        }
    }
}

/// Cuál de los robots de un [`World`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RobotId(usize);

/// Cuál de los planos de un [`World`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneId(usize);

/// De quién es una de las dos formas de un contacto.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    /// Algo que no se mueve.
    Scenery,
    Link {
        robot: RobotId,
        link: LinkId,
    },
}

impl Side {
    pub(crate) fn robot(self) -> Option<usize> {
        match self {
            Self::Scenery => None,
            Self::Link { robot, .. } => Some(robot.0),
        }
    }
}

/// Lo que pasó en un contacto en el último paso.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactForce {
    /// Como estaba al empezar el paso.
    pub contact: Contact,
    pub sides: [Side; 2],
    /// Sobre el primer lado, en newtons y en los ejes del mundo. El segundo recibe la contraria.
    pub force: Vec3,
}

/// Robots, objetos sueltos y lo que no se mueve, avanzando en el tiempo a pasos iguales (ADR 0010).
#[derive(Debug, Clone)]
pub struct World {
    settings: Settings,
    gravity: Vec3,
    steps: u64,
    robots: Vec<Robot>,
    planes: Vec<(Plane, f64)>,
    solids: Vec<Solid>,
    pairs: Vec<Pair>,
    /// Sitio para todos los contactos que puede haber. Solo valen los `contact_count` primeros.
    rows: Vec<ContactRows>,
    contact_count: usize,
    /// Los del último paso que salió bien, en el orden de `pairs`.
    past: Vec<(usize, ContactForce)>,
    residual: f64,
}

/// Una forma con sitio en el mundo.
#[derive(Debug, Clone, Copy)]
struct Solid {
    side: Side,
    collider: Collider,
    /// Radio de la esfera que la contiene.
    reach: f64,
    /// En el mundo, al empezar el paso.
    pose: Transform,
    /// Lo más deprisa que se mueve alguno de sus puntos.
    speed: f64,
    movable: bool,
}

/// Dos cosas que se pueden tocar, por su índice en `solids` o en `planes`.
#[derive(Debug, Clone, Copy)]
enum Pair {
    Solids(usize, usize),
    Plane(usize, usize),
}

impl World {
    /// Vacío y sin gravedad.
    ///
    /// # Errors
    ///
    /// Si el paso no es positivo y finito.
    pub fn new(settings: Settings) -> Result<Self, WorldError> {
        let timestep = settings.timestep;
        if !timestep.is_finite() || timestep <= 0.0 {
            return Err(WorldError::InvalidTimestep(timestep));
        }
        Ok(Self {
            settings,
            gravity: Vec3::ZERO,
            steps: 0,
            robots: Vec::new(),
            planes: Vec::new(),
            solids: Vec::new(),
            pairs: Vec::new(),
            rows: Vec::new(),
            contact_count: 0,
            past: Vec::new(),
            residual: 0.0,
        })
    }

    #[must_use]
    pub const fn settings(&self) -> Settings {
        self.settings
    }

    #[must_use]
    pub const fn gravity(&self) -> Vec3 {
        self.gravity
    }

    /// Cambia la gravedad, en los ejes del mundo.
    ///
    /// # Errors
    ///
    /// Si no es finita.
    pub fn set_gravity(&mut self, gravity: Vec3) -> Result<(), WorldError> {
        if !gravity.is_finite() {
            return Err(WorldError::InvalidGravity);
        }
        self.gravity = gravity;
        Ok(())
    }

    /// Cuántos pasos se han dado.
    #[must_use]
    pub const fn steps(&self) -> u64 {
        self.steps
    }

    /// Añade un robot quieto y con todo a cero, sin motores ni rozamiento en sus articulaciones.
    pub fn add_robot(&mut self, model: Model) -> RobotId {
        let id = RobotId(self.robots.len());
        let robot = Robot::new(model, self.settings.timestep);
        let first = self.solids.len();
        for (link_id, link) in robot.model().link_ids().zip(robot.model().links()) {
            let side = Side::Link {
                robot: id,
                link: link_id,
            };
            let movable = !robot.is_bolted(link_id.index());
            for &collider in &link.colliders {
                self.solids.push(Solid::new(side, collider, movable));
            }
        }
        self.robots.push(robot);
        self.pair_from(first);
        id
    }

    /// Añade una superficie plana que no se mueve, con lo que hay debajo macizo.
    ///
    /// # Errors
    ///
    /// Si algún número no puede ser.
    pub fn add_plane(&mut self, plane: Plane, friction: f64) -> Result<PlaneId, WorldError> {
        if !plane.offset.is_finite() || !friction.is_finite() || friction < 0.0 {
            return Err(WorldError::InvalidObstacle);
        }
        let index = self.planes.len();
        self.planes.push((plane, friction));
        for solid in 0..self.solids.len() {
            self.add_pair(Pair::Plane(solid, index));
        }
        self.make_room();
        Ok(PlaneId(index))
    }

    /// Cambia el rozamiento de un plano.
    ///
    /// # Errors
    ///
    /// Si es negativo o no es finito.
    ///
    /// # Panics
    ///
    /// Si el plano es de otro mundo con más planos.
    pub fn set_plane_friction(&mut self, id: PlaneId, friction: f64) -> Result<(), WorldError> {
        if !friction.is_finite() || friction < 0.0 {
            return Err(WorldError::InvalidObstacle);
        }
        self.planes[id.0].1 = friction;
        Ok(())
    }

    /// Añade algo que no se mueve, con su pose en el mundo.
    ///
    /// # Errors
    ///
    /// Si algún número no puede ser.
    pub fn add_obstacle(&mut self, collider: Collider) -> Result<(), WorldError> {
        let grips = collider.friction.is_finite() && collider.friction >= 0.0;
        if !collider.shape.is_valid() || !collider.pose.is_finite() || !grips {
            return Err(WorldError::InvalidObstacle);
        }
        let first = self.solids.len();
        self.solids.push(Solid::new(Side::Scenery, collider, false));
        self.pair_from(first);
        Ok(())
    }

    /// Lo que no se mueve, en el orden en que se puso. Los planos no están.
    pub fn obstacles(&self) -> impl Iterator<Item = Collider> + '_ {
        let scenery = self.solids.iter().filter(|s| s.side == Side::Scenery);
        scenery.map(|solid| solid.collider)
    }

    /// # Panics
    ///
    /// Si el robot es de otro mundo con más robots.
    #[must_use]
    pub fn robot(&self, id: RobotId) -> &Robot {
        &self.robots[id.0]
    }

    /// # Panics
    ///
    /// Si el robot es de otro mundo con más robots.
    pub fn robot_mut(&mut self, id: RobotId) -> &mut Robot {
        &mut self.robots[id.0]
    }

    /// Lo que se tocó en el último paso, también lo que estuvo cerca y no llegó a empujar.
    pub fn contacts(&self) -> impl Iterator<Item = ContactForce> + '_ {
        self.past.iter().map(|&(_, contact)| contact)
    }

    /// Lo más que cambió una velocidad en el último repaso del último paso: si pasa de la tolerancia, no
    /// dio tiempo a que todo cumpliera su ley.
    #[must_use]
    pub const fn residual(&self) -> f64 {
        self.residual
    }

    /// Lo más que se había metido una forma en otra al empezar el último paso, en metros.
    #[must_use]
    pub fn deepest_overlap(&self) -> f64 {
        self.contacts()
            .fold(0.0, |deepest, c| deepest.max(-c.contact.gap))
    }

    /// Vuelve al principio todos los robots, como [`Robot::reset`], y olvida lo que se tocaba. Lo que venga
    /// después sale igual que en un mundo recién hecho.
    pub fn reset(&mut self) {
        self.robots.iter_mut().for_each(Robot::reset);
        self.past.clear();
        self.contact_count = 0;
        self.steps = 0;
        self.residual = 0.0;
    }

    /// Avanza un paso.
    ///
    /// # Errors
    ///
    /// Si algún estado, fuerza o esfuerzo no es finito, si las masas de un robot son tan dispares que el
    /// redondeo se come la inercia, o si un robot acaba en un estado que no es finito. Todo se queda como
    /// estaba antes del paso.
    pub fn step(&mut self) -> Result<(), WorldError> {
        self.for_each_robot(|robot, gravity| robot.prepare(gravity))?;
        self.find_contacts();
        let rows = &mut self.rows[..self.contact_count];

        self.residual = 0.0;
        for sweep in 0..self.settings.sweeps {
            let robots = self.robots.iter_mut().map(Robot::sweep);
            let joints = robots.fold(0.0, f64::max);
            let settle =
                |largest: f64, row: &mut ContactRows| largest.max(row.sweep(&mut self.robots));
            // Una vez en cada sentido: en una pila, el peso baja en un repaso y el apoyo sube en el otro.
            self.residual = if sweep % 2 == 0 {
                rows.iter_mut().fold(joints, settle)
            } else {
                rows.iter_mut().rev().fold(joints, settle)
            };
            if self.residual <= self.settings.tolerance {
                break;
            }
        }
        self.robots.iter_mut().for_each(Robot::start_shift);
        for _ in 0..self.settings.sweeps {
            let robots = self.robots.iter_mut().map(Robot::sweep_shift);
            let joints = robots.fold(0.0, f64::max);
            let left = rows
                .iter_mut()
                .map(|row| row.sweep_shift(&mut self.robots))
                .fold(joints, f64::max);
            if left <= self.settings.tolerance {
                break;
            }
        }

        self.for_each_robot(|robot, _| robot.finish())?;
        self.robots.iter_mut().for_each(Robot::commit);
        self.past.clear();
        let per_second = self.settings.timestep.recip();
        self.past
            .extend(self.rows[..self.contact_count].iter().map(|row| {
                let force = ContactForce {
                    contact: row.contact,
                    sides: row.sides,
                    force: row.impulse() * per_second,
                };
                (row.pair, force)
            }));
        self.steps += 1;
        Ok(())
    }

    fn for_each_robot(
        &mut self,
        mut action: impl FnMut(&mut Robot, Vec3) -> Result<(), crate::DynamicsError>,
    ) -> Result<(), WorldError> {
        for robot in &mut self.robots {
            action(robot, self.gravity).map_err(|source| WorldError::Step {
                step: self.steps,
                robot: robot.model().name().to_owned(),
                source,
            })?;
        }
        Ok(())
    }

    /// Deja en `rows` los contactos de este paso, cada uno con el impulso que tuvo en el anterior.
    fn find_contacts(&mut self) {
        let dt = self.settings.timestep;
        for solid in &mut self.solids {
            solid.follow(&self.robots);
        }
        self.contact_count = 0;
        let mut past = &self.past[..];
        for (index, &pair) in self.pairs.iter().enumerate() {
            let (first, manifold, second, friction) = match pair {
                Pair::Plane(solid, plane) => {
                    let solid = &self.solids[solid];
                    let (plane, friction) = self.planes[plane];
                    let margin = self.settings.margin + solid.speed * dt;
                    if plane.distance(solid.pose.translation) > solid.reach + margin {
                        continue;
                    }
                    let found = collide_plane(solid.collider.shape, solid.pose, plane, margin);
                    (solid, found, Side::Scenery, friction)
                }
                Pair::Solids(a, b) => {
                    let (a, b) = (&self.solids[a], &self.solids[b]);
                    let margin = self.settings.margin + (a.speed + b.speed) * dt;
                    let apart = a.pose.translation - b.pose.translation;
                    if apart.norm() > a.reach + b.reach + margin {
                        continue;
                    }
                    let (one, other) = (a.collider.shape, b.collider.shape);
                    let found = collide(one, a.pose, other, b.pose, margin);
                    (a, found, b.side, b.collider.friction)
                }
            };
            // Los de antes van en el mismo orden que las parejas.
            let skipped = past.partition_point(|&(pair, _)| pair < index);
            past = &past[skipped..];
            let same = &past[..past.partition_point(|&(pair, _)| pair == index)];
            for &contact in manifold.contacts() {
                let away = |old: &ContactForce| (old.contact.point - contact.point).norm_squared();
                let nearest = same
                    .iter()
                    .map(|(_, old)| old)
                    .min_by(|a, b| away(a).total_cmp(&away(b)));
                let spec = ContactSpec {
                    contact,
                    sides: [first.side, second],
                    pair: index,
                    friction: (first.collider.friction * friction).sqrt(),
                    guess: nearest.map_or(Vec3::ZERO, |old| old.force * dt),
                };
                let row = self.rows.get_mut(self.contact_count);
                debug_assert!(row.is_some(), "more contacts than `make_room` expected");
                if let Some(row) = row
                    && row.set(spec, &mut self.robots, dt)
                {
                    self.contact_count += 1;
                }
            }
        }
    }

    /// Empareja los sólidos desde `first` con todo lo que había antes, y entre ellos.
    fn pair_from(&mut self, first: usize) {
        for solid in first..self.solids.len() {
            for plane in 0..self.planes.len() {
                self.add_pair(Pair::Plane(solid, plane));
            }
            for other in 0..solid {
                self.add_pair(Pair::Solids(solid, other));
            }
        }
        self.make_room();
    }

    fn add_pair(&mut self, pair: Pair) {
        let useful = match pair {
            Pair::Plane(solid, _) => self.solids[solid].movable,
            Pair::Solids(a, b) => {
                let (a, b) = (&self.solids[a], &self.solids[b]);
                let joined = match (a.side, b.side) {
                    (
                        Side::Link { robot, link },
                        Side::Link {
                            robot: other,
                            link: with,
                        },
                    ) => {
                        robot == other
                            && self.robots[robot.0].are_joined(link.index(), with.index())
                    }
                    _ => false,
                };
                (a.movable || b.movable) && !joined
            }
        };
        if useful {
            self.pairs.push(pair);
        }
    }

    /// Reserva sitio para todos los contactos que puede haber a la vez.
    fn make_room(&mut self) {
        let size = self.robots.iter().map(|robot| robot.motion.size()).max();
        let most = |pair: &Pair| match *pair {
            Pair::Plane(solid, _) => self.solids[solid].corners(),
            Pair::Solids(a, b) => match (self.solids[a].corners(), self.solids[b].corners()) {
                (1, _) | (_, 1) => 1,
                (2, _) | (_, 2) => 3,
                _ => Manifold::CAPACITY,
            },
        };
        let count = self.pairs.iter().map(most).sum();
        // Los que había podían ser para robots más pequeños.
        self.rows.clear();
        self.rows
            .resize_with(count, || ContactRows::with_capacity(size.unwrap_or(0)));
        self.contact_count = 0;
        // Las parejas nuevas van detrás, así que lo que se recuerda sigue valiendo.
        self.past.reserve(count.saturating_sub(self.past.len()));
    }
}

impl Solid {
    fn new(side: Side, collider: Collider, movable: bool) -> Self {
        let reach = match collider.shape {
            Shape::Sphere { radius } => radius,
            Shape::Capsule {
                radius,
                half_length,
            } => radius + half_length,
            Shape::Box { half_size } => half_size.norm(),
        };
        Self {
            side,
            collider,
            reach,
            pose: collider.pose,
            speed: 0.0,
            movable,
        }
    }

    /// Los puntos con que se puede apoyar en un plano.
    fn corners(&self) -> usize {
        match self.collider.shape {
            Shape::Sphere { .. } => 1,
            Shape::Capsule { .. } => 2,
            Shape::Box { .. } => 8,
        }
    }

    /// Se pone donde está ahora su eslabón.
    fn follow(&mut self, robots: &[Robot]) {
        let Side::Link { robot, link } = self.side else {
            return;
        };
        let robot = &robots[robot.0];
        let velocity = robot.dynamics.velocity(link.index());
        let center = self.collider.pose.translation;
        self.pose = robot.placed(link.index()) * self.collider.pose;
        self.speed = velocity.velocity_at(center).norm() + velocity.angular.norm() * self.reach;
    }
}
