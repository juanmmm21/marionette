use mn_math::{ForceVec, RigidInertia, Vec3};
use mn_model::{Base, LinkId, Model, Plane, UrdfOptions, read_urdf};
use mn_physics::{
    Command, JointPhysics, Motor, PlaneId, Robot, RobotId, Settings, Side, World, WorldError,
};

use super::{GRAVITY, TaskError};
use crate::{Audit, Random};

/// El del suelo y el de los eslabones que no digan otra cosa.
const FRICTION: f64 = 0.8;

/// Un robot de `robots/` en su mundo, con sus motores y lo que pone su fichero.
#[derive(Debug, Clone)]
pub struct Actor {
    pub(super) world: World,
    robot: RobotId,
    floor: PlaneId,
    /// Las cosas sueltas que hay con él.
    props: Vec<RobotId>,
    pub(super) motors: Vec<Muscle>,
    /// Newtons que empujan a la base, en los ejes del mundo.
    push: Vec3,
    /// Lo que le hace alguien de fuera.
    hit: Option<Hit>,
    /// Si a los motores les llega corriente.
    powered: bool,
    /// Las masas del fichero, por eslabón.
    inertias: Vec<(LinkId, RigidInertia)>,
    /// Lo que va viendo el vigilante, si está puesto (ADR 0020).
    watch: Option<Watch>,
}

/// Una fuerza sobre un punto de un eslabón.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    pub robot: RobotId,
    pub link: LinkId,
    /// En el marco del eslabón, para que siga dando en el mismo sitio.
    pub point: Vec3,
    /// En los ejes del mundo.
    pub force: Vec3,
}

#[derive(Debug, Clone, Copy, Default)]
struct Watch {
    audit: Audit,
    /// Energía menos trabajo de los motores, ahora, y lo menos que ha sido.
    balance: Option<(f64, f64)>,
}

/// Un motor y lo que se le está pidiendo.
#[derive(Debug, Clone)]
pub(super) struct Muscle {
    pub link: LinkId,
    pub coordinate: usize,
    pub range: (f64, f64),
    pub target: f64,
    /// Como viene en el fichero.
    physics: JointPhysics,
    motor: Motor,
}

/// Cuánto puede apartarse un robot de su fichero, en partes de uno.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Variety {
    pub mass: f64,
    /// La fuerza de los motores.
    pub strength: f64,
    /// La rigidez de sus lazos, y con ella su freno.
    pub stiffness: f64,
    /// El rozamiento seco.
    pub friction: f64,
    /// Kilos de más, como mucho, en lo que lleve el robot.
    pub load: f64,
}

impl Variety {
    /// Lo mismo, tantas veces más variado.
    ///
    /// # Errors
    ///
    /// Si algún robot pudiera quedarse sin masa, sin fuerza o sin algo que no puede faltarle.
    pub fn times(self, factor: f64) -> Result<Self, TaskError> {
        let varied = Self {
            mass: self.mass * factor,
            strength: self.strength * factor,
            stiffness: self.stiffness * factor,
            friction: self.friction * factor,
            load: self.load * factor,
        };
        let parts = [
            varied.mass,
            varied.strength,
            varied.stiffness,
            varied.friction,
        ];
        let possible = parts.iter().all(|part| (0.0..1.0).contains(part));
        if possible && varied.load.is_finite() && varied.load >= 0.0 {
            Ok(varied)
        } else {
            Err(TaskError::TooVaried(factor))
        }
    }

    /// Con la que se entrena.
    pub const USUAL: Self = Self {
        mass: 0.2,
        strength: 0.2,
        stiffness: 0.15,
        friction: 0.5,
        load: 0.15,
    };
    /// Todos iguales a su fichero.
    pub const NONE: Self = Self {
        mass: 0.0,
        strength: 0.0,
        stiffness: 0.0,
        friction: 0.0,
        load: 0.0,
    };
}

impl Actor {
    /// Monta un robot sobre un suelo.
    pub(super) fn new(urdf: &str, base: Base, timestep: f64) -> Result<Self, TaskError> {
        let urdf = read_urdf(
            urdf,
            UrdfOptions {
                base,
                friction: FRICTION,
            },
        )?;
        let mut world = World::new(Settings::new(timestep))?;
        world.set_gravity(Vec3::Z * -GRAVITY)?;
        let floor = world.add_plane(Plane::GROUND, FRICTION)?;
        let id = world.add_robot(Model::new(&urdf.spec)?);
        world.robot_mut(id).fit(&urdf.drives)?;
        let robot = world.robot(id);
        let links = || robot.model().link_ids().zip(robot.model().links());
        let motors = links().filter_map(|(link, spec)| {
            let joint = spec.joint.as_ref()?;
            let limits = joint.kind.limits()?;
            let physics = robot.joint(link)?;
            Some(Muscle {
                link,
                coordinate: joint.coordinate?,
                range: (limits.lower, limits.upper),
                target: 0.0,
                physics,
                motor: physics.motor?,
            })
        });
        let motors = motors.collect();
        let inertias = links().map(|(link, spec)| (link, spec.inertia)).collect();
        Ok(Self {
            robot: id,
            floor,
            props: Vec::new(),
            motors,
            inertias,
            push: Vec3::ZERO,
            hit: None,
            powered: true,
            watch: None,
            world,
        })
    }

    #[must_use]
    pub const fn world(&self) -> &World {
        &self.world
    }

    /// El mundo entero, para quien lo enseña. Al entrenar no lo toca nadie.
    pub const fn world_mut(&mut self) -> &mut World {
        &mut self.world
    }

    /// El robot y, detrás, las cosas sueltas que hay con él.
    pub fn everyone(&self) -> impl Iterator<Item = RobotId> + '_ {
        std::iter::once(self.robot).chain(self.props.iter().copied())
    }

    /// Los eslabones que mueve cada motor.
    pub fn driven(&self) -> impl Iterator<Item = LinkId> + '_ {
        self.motors.iter().map(|muscle| muscle.link)
    }

    /// Lo que empuja alguien de fuera hasta que lo cambie. El vigilante no lo cuenta.
    pub const fn set_hit(&mut self, hit: Option<Hit>) {
        self.hit = hit;
    }

    /// Enciende o apaga todos los motores.
    pub const fn set_powered(&mut self, powered: bool) {
        self.powered = powered;
    }

    /// Lo que agarra el suelo.
    ///
    /// # Errors
    ///
    /// Si es negativo o no es finito.
    pub fn set_floor(&mut self, friction: f64) -> Result<(), WorldError> {
        self.world.set_plane_friction(self.floor, friction)
    }

    #[must_use]
    pub fn robot(&self) -> &Robot {
        self.world.robot(self.robot)
    }

    pub(super) fn robot_mut(&mut self) -> &mut Robot {
        self.world.robot_mut(self.robot)
    }

    pub(super) fn link(&self, name: &str) -> Result<LinkId, TaskError> {
        let found = self.robot().model().find_link(name);
        found.ok_or_else(|| TaskError::NoSuchLink(name.to_owned()))
    }

    /// Lo deja quieto y con todo a cero, y lo convierte en otro robot parecido. `load` va pegado a un
    /// eslabón y su peso, hasta el máximo, sale al azar.
    pub(super) fn restart(
        &mut self,
        variety: Variety,
        load: Option<(LinkId, RigidInertia)>,
        random: &mut Random,
    ) -> Result<(), WorldError> {
        self.world.reset();
        self.push = Vec3::ZERO;
        self.hit = None;
        if self.watch.is_some() {
            self.watch = Some(Watch::default());
        }
        let robot = self.world.robot_mut(self.robot);
        let mut around = |spread: f64| random.between(1.0 - spread, 1.0 + spread);
        for &(link, inertia) in &self.inertias {
            if inertia.mass() > 0.0 {
                let inertia = inertia.scaled(around(variety.mass))?;
                robot.set_inertia(link, inertia)?;
            }
        }
        for muscle in &mut self.motors {
            let stiffness = around(variety.stiffness);
            let motor = Motor {
                stall_effort: muscle.motor.stall_effort * around(variety.strength),
                stiffness: muscle.motor.stiffness * stiffness,
                damping: muscle.motor.damping * stiffness,
                ..muscle.motor
            };
            let physics = JointPhysics {
                friction: muscle.physics.friction * around(variety.friction),
                motor: Some(motor),
                ..muscle.physics
            };
            robot.set_joint(muscle.link, physics)?;
        }
        if let Some((link, unit)) = load {
            let mass = random.between(0.0, variety.load);
            if mass > 0.0 {
                let inertia = robot.model().links()[link.index()].inertia + unit.scaled(mass)?;
                robot.set_inertia(link, inertia)?;
            }
        }
        Ok(())
    }

    /// El sitio en el estado de una articulación que se mueve.
    pub(super) fn coordinate(&self, joint: &str) -> Result<usize, TaskError> {
        let model = self.robot().model();
        let link = model.find_joint(joint);
        let joint_spec = link.and_then(|link| model.links()[link.index()].joint.as_ref());
        let coordinate = joint_spec.and_then(|joint| joint.coordinate);
        coordinate.ok_or_else(|| TaskError::NoSuchJoint(joint.to_owned()))
    }

    /// Cambia lo que agarra el suelo, en veces lo de costumbre.
    pub(super) fn set_grip(&mut self, factor: f64) -> Result<(), WorldError> {
        self.world.set_plane_friction(self.floor, FRICTION * factor)
    }

    /// Empuja la base, si va suelta, hasta que se cambie. En newtons y en los ejes del mundo.
    pub(super) fn push(&mut self, force: Vec3) {
        self.push = force;
    }

    /// Añade al mundo algo suelto.
    pub(super) fn add_prop(&mut self, model: Model) -> RobotId {
        let id = self.world.add_robot(model);
        self.props.push(id);
        id
    }

    /// Lo que pesa ahora el robot entero.
    #[must_use]
    pub fn mass(&self) -> f64 {
        let links = self.robot().model().links();
        links.iter().map(|link| link.inertia.mass()).sum()
    }

    /// Pone o quita al vigilante.
    pub(super) fn watch(&mut self, on: bool) {
        self.watch = on.then(Watch::default);
    }

    pub(super) fn audit(&self) -> Option<Audit> {
        self.watch.map(|watch| watch.audit)
    }

    /// Coloca una articulación y le pide a su motor que se quede ahí.
    pub(super) fn place(&mut self, motor: usize, position: f64) {
        let muscle = &mut self.motors[motor];
        muscle.target = position;
        let coordinate = muscle.coordinate;
        self.robot_mut().state_mut().positions[coordinate] = position;
    }

    /// Mueve lo que se le pide a un motor, sin salirse de su recorrido.
    pub(super) fn shift(&mut self, motor: usize, by: f64) {
        self.aim(motor, self.motors[motor].target + by);
    }

    /// Le pide a un motor que vaya a un sitio, o a su tope si no llega.
    pub(super) fn aim(&mut self, motor: usize, target: f64) {
        let muscle = &mut self.motors[motor];
        muscle.target = target.clamp(muscle.range.0, muscle.range.1);
    }

    /// Da las órdenes a los motores. Valen hasta las siguientes.
    ///
    /// # Errors
    ///
    /// Si alguna no es un número.
    pub fn command(&mut self) -> Result<(), WorldError> {
        let robot = self.world.robot_mut(self.robot);
        for muscle in &self.motors {
            let command = if self.powered {
                Command::Position(muscle.target)
            } else {
                Command::Off
            };
            robot.command(muscle.link, command)?;
        }
        Ok(())
    }

    /// Da las órdenes y deja pasar unos cuantos pasos de física.
    pub(super) fn advance(&mut self, steps: u32) -> Result<(), WorldError> {
        self.command()?;
        for _ in 0..steps {
            self.step()?;
        }
        Ok(())
    }

    /// Pone en cada eslabón lo que empuja desde fuera.
    fn press(&mut self) {
        let push = self.push;
        let robot = self.robot_mut();
        if let Some(base) = robot.state().base {
            // La fuerza se da en los ejes del eslabón, que va girando.
            let force = base.orientation.to_rotation().inverse_mul(push);
            robot.external_mut()[LinkId::BASE.index()] = ForceVec::at_point(force, Vec3::ZERO);
        }
        let Some(hit) = self.hit else { return };
        let robot = self.world.robot_mut(hit.robot);
        let force = robot.link_pose(hit.link).rotation.inverse_mul(hit.force);
        let place = &mut robot.external_mut()[hit.link.index()];
        *place += ForceVec::at_point(force, hit.point);
    }

    /// Un paso de física.
    ///
    /// # Errors
    ///
    /// Si algo deja de tener sentido.
    pub fn step(&mut self) -> Result<(), WorldError> {
        self.press();
        let stepped = self.step_watched();
        if let Some(hit) = self.hit {
            // La base se escribe en cada paso; los demás eslabones, solo aquí.
            self.world.robot_mut(hit.robot).external_mut()[hit.link.index()] = ForceVec::ZERO;
        }
        stepped
    }

    fn step_watched(&mut self) -> Result<(), WorldError> {
        let Some(mut watch) = self.watch else {
            return self.world.step();
        };
        let speeds = |actor: &Self| -> Vec<f64> {
            let count = actor.motors.len();
            (0..count).map(|motor| actor.joint(motor).1).collect()
        };
        let (start, lowest) = match watch.balance {
            Some(balance) => balance,
            None => {
                let energy = self.energy()?;
                (energy, energy)
            }
        };
        let (energy, before) = (self.energy()?, speeds(self));
        let base = |actor: &Self| actor.robot().state().base.map(|base| base.velocity);
        let base_before = base(self);
        self.world.step()?;
        let after = speeds(self);

        let timestep = self.world.settings().timestep;
        let mut work = 0.0;
        for (muscle, (before, after)) in self.motors.iter().zip(before.into_iter().zip(after)) {
            let robot = self.robot();
            let effort = robot.motor_effort(muscle.coordinate);
            // Con la velocidad media, el trabajo de una fuerza es justo la energía que da en el paso.
            work += effort * 0.5 * (before + after) * timestep;
            if let Some(motor) = robot.joint(muscle.link).and_then(|joint| joint.motor) {
                let excess = effort.abs() - most_effort(motor, effort.signum() * after);
                watch.audit.excess_effort = watch.audit.excess_effort.max(excess);
            }
        }
        if let (Some(before), Some(after)) = (base_before, base(self)) {
            let force = self.robot_mut().external_mut()[LinkId::BASE.index()];
            work += 0.5 * timestep * (before.dot(force) + after.dot(force));
        }
        let balance = start + self.energy()? - energy - work;
        let lowest = lowest.min(balance);
        watch.balance = Some((balance, lowest));
        watch.audit.created_energy = watch.audit.created_energy.max(balance - lowest);
        watch.audit.work += work.max(0.0);
        watch.audit.overlap = watch.audit.overlap.max(self.world.deepest_overlap());
        self.watch = Some(watch);
        Ok(())
    }

    fn energy(&mut self) -> Result<f64, WorldError> {
        let (gravity, step) = (self.world.gravity(), self.world.steps());
        let mut total = 0.0;
        for &id in std::iter::once(&self.robot).chain(&self.props) {
            let robot = self.world.robot_mut(id);
            let energy = robot.energy(gravity).map_err(|source| WorldError::Step {
                step,
                robot: robot.model().name().to_owned(),
                source,
            })?;
            total += energy.total();
        }
        Ok(total)
    }

    /// Posición y velocidad de la articulación de un motor.
    pub(super) fn joint(&self, motor: usize) -> (f64, f64) {
        let state = self.robot().state();
        let coordinate = self.motors[motor].coordinate;
        (state.positions[coordinate], state.velocities[coordinate])
    }

    /// Los eslabones que se apoyan en algo que no se mueve, uno por punto de apoyo.
    pub(super) fn footholds(&self) -> impl Iterator<Item = LinkId> + '_ {
        let pressing = self.world.contacts().filter(|c| c.force != Vec3::ZERO);
        pressing.filter_map(|contact| match contact.sides {
            [Side::Link { link, .. }, Side::Scenery] | [Side::Scenery, Side::Link { link, .. }] => {
                Some(link)
            }
            _ => None,
        })
    }

    /// Si el robot está tocando algo, o a sí mismo.
    pub(super) fn touches(&self) -> bool {
        // Los que solo están cerca salen con fuerza cero.
        self.world.contacts().any(|c| c.force != Vec3::ZERO)
    }
}

/// Lo más que da un motor hacia donde empuja, si se mueve a `along` en ese sentido. Al frenar da lo mismo que
/// parado, no más.
fn most_effort(motor: Motor, along: f64) -> f64 {
    motor.stall_effort * (1.0 - along.max(0.0) / motor.free_speed).max(0.0)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use mn_math::Transform;

    use super::*;

    fn hopper(height: f64) -> Actor {
        let urdf = include_str!("../../../../robots/hopper.urdf");
        let mut actor = Actor::new(urdf, Base::Fixed(Transform::IDENTITY), 0.002).unwrap();
        actor.watch(true);
        let lift = actor.coordinate("lift").unwrap();
        actor.robot_mut().state_mut().positions[lift] = height;
        actor
    }

    #[test]
    fn a_motor_gives_less_the_faster_it_goes() {
        let motor = Motor {
            stall_effort: 4.0,
            free_speed: 10.0,
            stiffness: 1.0,
            damping: 0.0,
            delay: 0.0,
        };
        for (along, most) in [
            (0.0, 4.0),
            (2.5, 3.0),
            (10.0, 0.0),
            (15.0, 0.0),
            (-5.0, 4.0),
        ] {
            assert_eq!(most_effort(motor, along), most);
        }
    }

    /// Una mano que sube al robot con más fuerza de la que pesa: lo que pone, y lo que encuentra el vigilante.
    fn lifted(actor: &mut Actor) -> (f64, f64) {
        let torso = actor.link("torso").unwrap();
        let lift = actor.coordinate("lift").unwrap();
        let height = |actor: &Actor| actor.robot().state().positions[lift];
        let force = 25.0;
        actor.robot_mut().external_mut()[torso.index()] =
            ForceVec::at_point(Vec3::Z * force, Vec3::ZERO);
        let start = height(actor);
        actor.advance(100).unwrap();
        let given = force * (height(actor) - start);
        (given, actor.audit().unwrap().created_energy)
    }

    #[test]
    fn the_auditor_sees_a_hand_that_lifts_the_robot() {
        let (given, found) = lifted(&mut hopper(1.0));
        // Lo que se gasta en las articulaciones y lo que tiembla la cuenta: centésimas de julio.
        assert!(
            given > 1.0 && (found - given).abs() < 0.1,
            "{found} {given}"
        );
    }

    #[test]
    fn a_loss_does_not_hide_a_gift() {
        // Cae desde un palmo y se para: en el golpe pierde más de lo que luego le regalan.
        let mut actor = hopper(0.55);
        actor.advance(150).unwrap();
        let fallen = actor.audit().unwrap().created_energy;
        assert!(fallen < 0.04, "{fallen}");
        let (given, found) = lifted(&mut actor);
        assert!(
            given > 0.2 && (found - given).abs() < 0.1,
            "{found} {given}"
        );
    }

    #[test]
    fn the_auditor_measures_how_deep_a_foot_is() {
        // Estirado, el pie queda a 0,335 de la cadera. Se mete cinco milímetros.
        let mut actor = hopper(0.33);
        actor.advance(1).unwrap();
        let overlap = actor.audit().unwrap().overlap;
        assert!((overlap - 0.005).abs() < 1e-3, "{overlap}");
        actor.watch(false);
        assert_eq!(actor.audit(), None);
    }

    #[test]
    fn what_a_robot_does_not_have_is_an_error() {
        let actor = hopper(1.0);
        assert_eq!(
            actor.link("wing"),
            Err(TaskError::NoSuchLink("wing".to_owned()))
        );
        assert_eq!(
            actor.coordinate("wing"),
            Err(TaskError::NoSuchJoint("wing".to_owned()))
        );
    }

    #[test]
    fn motors_vary_as_much_as_they_are_told() {
        let mut actor = hopper(1.0);
        let mut random = Random::new(0, 0);
        let knee = actor.robot().model().find_joint("knee").unwrap();
        let file = actor.robot().joint(knee).unwrap();
        let bought = file.motor.unwrap();
        let (mut low, mut high) = ([f64::INFINITY; 4], [0.0f64; 4]);
        for _ in 0..500 {
            actor.restart(Variety::USUAL, None, &mut random).unwrap();
            let joint = actor.robot().joint(knee).unwrap();
            let motor = joint.motor.unwrap();
            let ratios = [
                motor.stiffness / bought.stiffness,
                motor.damping / bought.damping,
                motor.stall_effort / bought.stall_effort,
                joint.friction / file.friction,
            ];
            assert!((ratios[0] - ratios[1]).abs() < 1e-12);
            assert_eq!(
                (motor.delay, motor.free_speed),
                (bought.delay, bought.free_speed)
            );
            for i in 0..4 {
                low[i] = low[i].min(ratios[i]);
                high[i] = high[i].max(ratios[i]);
            }
        }
        // Con quinientas tiradas se llega a un dos por ciento de los extremos.
        for (i, spread) in [0.15, 0.15, 0.2, 0.5].into_iter().enumerate() {
            let near = |found: f64, edge: f64| (found - edge).abs() < 0.02 * spread * 2.0;
            assert!(
                near(low[i], 1.0 - spread) && near(high[i], 1.0 + spread),
                "{low:?} {high:?}"
            );
        }
    }

    #[test]
    fn a_floor_with_less_grip_lets_the_foot_slide() {
        // Diez newtons de lado: menos de lo que agarra el suelo de siempre, y más que la cuarta parte.
        let slide = |grip: f64| {
            let mut actor = hopper(0.335);
            actor.set_grip(grip).unwrap();
            let foot = actor.link("foot").unwrap();
            let push = ForceVec::at_point(Vec3::X * 10.0, Vec3::ZERO);
            actor.advance(20).unwrap();
            assert!(actor.touches());
            actor.robot_mut().external_mut()[foot.index()] = push;
            let before = actor.robot().link_pose(foot).translation.x;
            actor.advance(25).unwrap();
            actor.robot().link_pose(foot).translation.x - before
        };
        let (held, loose) = (slide(1.0), slide(0.25));
        assert!(held.abs() < 1e-3 && loose > 5e-3, "{held} {loose}");
        assert!(!hopper(1.0).touches());
    }
}
