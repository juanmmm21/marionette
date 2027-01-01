use std::f64::consts::PI;

use mn_math::{RigidInertia, Rotation, SymMat3, Transform, UnitQuat, Vec3};
use mn_model::{Base, Collider, LinkId, LinkSpec, Model, ModelSpec, Shape};
use mn_physics::{FloatingBase, Robot, RobotId, Side, WorldError};

use super::actor::{Actor, Variety};
use super::exhibit::{Exhibit, TIMESTEP, play};
use super::{TaskError, clip};
use crate::{Audit, End, Environment, Outcome, Random};

/// Ocho segundos.
const EPISODE: u32 = 400;
/// Lo que tiene que quedarse en su sitio al final: medio segundo.
const HOLD: u32 = 25;
/// Los primeros motores mueven el brazo; los otros dos, los dedos.
const JOINTS: usize = 4;
const SHIFT: f64 = 0.06;
/// Entre los dedos, en el marco de la palma.
const TOOL: Vec3 = Vec3::new(0.0, 0.0, 0.08);
/// Lo que puede abrirse cada dedo.
const OPEN: f64 = 0.035;
/// La mitad del lado del cubo.
const HALF: f64 = 0.02;
/// Kilos del cubo, sin variar y lo que varía.
const MASS: (f64, f64) = (0.1, 0.05);
/// El de una goma contra madera.
const FRICTION: f64 = 0.8;
/// Dónde está el pedestal, y la mitad de lo que mide.
const PEDESTAL: Vec3 = Vec3::new(0.0, -0.22, 0.025);
const PEDESTAL_HALF: Vec3 = Vec3::new(0.05, 0.05, 0.025);
/// Metros del centro a los que el cubo aún está en su sitio, y lo que puede fallar su altura.
const NEAR: (f64, f64) = (0.025, 0.004);
/// Dónde puede empezar el cubo: a qué distancia de la cintura, y en qué ángulos. Lejos del pedestal.
const FAR: (f64, f64) = (0.14, 0.27);
const AROUND: (f64, f64) = (-0.7, 2.4);

/// Desde dónde empiezan los episodios (ADR 0022).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Start {
    /// El brazo en cualquier postura y el cubo en la mesa.
    Beginning,
    /// La mitad de las veces, con la mano ya sobre el cubo o con el cubo ya cogido.
    Anywhere,
}

/// Coger un cubo de la mesa y dejarlo encima de un pedestal (ADR 0022).
#[derive(Debug, Clone)]
pub struct Pick {
    actor: Actor,
    variety: Variety,
    start: Start,
    palm: LinkId,
    fingers: [LinkId; 2],
    cube: RobotId,
    /// Un cubo de un kilo.
    unit: RigidInertia,
    /// Lo que cambian las órdenes de la última acción, al cuadrado.
    abrupt: f64,
    steps: u32,
    /// Pasos seguidos que lleva el cubo en su sitio y suelto.
    held: u32,
}

/// Lo que importa de cómo está el cubo.
#[derive(Debug, Clone, Copy)]
struct Scene {
    tool: Vec3,
    cube: Vec3,
    /// Lo que se ha levantado de la mesa.
    lift: f64,
    gripped: bool,
    touched: bool,
    placed: bool,
}

impl Pick {
    /// # Errors
    ///
    /// No debería: el robot y el cubo son siempre los mismos.
    pub fn new(variety: Variety, start: Start) -> Result<Self, TaskError> {
        let urdf = include_str!("../../../../robots/arm.urdf");
        let mut actor = Actor::new(urdf, Base::Fixed(Transform::IDENTITY), TIMESTEP)?;
        let moment = (2.0 * HALF).powi(2) / 6.0;
        let unit = RigidInertia::new(1.0, Vec3::ZERO, SymMat3::diagonal(moment, moment, moment))?;
        actor.world.add_obstacle(Collider {
            shape: Shape::Box {
                half_size: PEDESTAL_HALF,
            },
            pose: Transform::new(Rotation::IDENTITY, PEDESTAL),
            friction: FRICTION,
        })?;
        let cube = actor.add_prop(Model::new(&ModelSpec {
            name: "cube".to_owned(),
            base: Base::Floating,
            links: vec![LinkSpec {
                name: "cube".to_owned(),
                inertia: unit.scaled(MASS.0)?,
                colliders: vec![Collider {
                    shape: Shape::Box {
                        half_size: Vec3::new(HALF, HALF, HALF),
                    },
                    pose: Transform::IDENTITY,
                    friction: FRICTION,
                }],
            }],
            joints: Vec::new(),
        })?);
        Ok(Self {
            palm: actor.link("palm")?,
            fingers: [actor.link("left_finger")?, actor.link("right_finger")?],
            actor,
            variety,
            start,
            cube,
            unit,
            steps: 0,
            held: 0,
            abrupt: 0.0,
        })
    }

    #[must_use]
    pub fn robot(&self) -> &Robot {
        self.actor.robot()
    }

    /// Dónde está el cubo.
    #[must_use]
    pub fn cube(&self) -> FloatingBase {
        let state = self.actor.world.robot(self.cube).state();
        state.base.unwrap_or(FloatingBase::AT_REST)
    }

    /// Dónde está la mano.
    #[must_use]
    pub fn tool(&self) -> Vec3 {
        self.robot().link_pose(self.palm).point_to_parent(TOOL)
    }

    /// Dónde tiene que acabar el centro del cubo.
    #[must_use]
    pub fn goal() -> Vec3 {
        PEDESTAL + Vec3::Z * (PEDESTAL_HALF.z + HALF)
    }

    /// Las cuatro articulaciones que ponen la mano en `place`, mirando hacia abajo. Nada, si no llega.
    #[must_use]
    pub fn from_above(place: Vec3) -> Option<[f64; JOINTS]> {
        /// Del hombro al codo, del codo a la muñeca, y la altura del hombro.
        const ARM: (f64, f64, f64) = (0.18, 0.16, 0.12);
        let (out, up) = (place.x.hypot(place.y), place.z + TOOL.z - ARM.2);
        let far = out.hypot(up);
        // El teorema del coseno, con el codo hacia arriba.
        let bend = (far * far - ARM.0 * ARM.0 - ARM.1 * ARM.1) / (2.0 * ARM.0 * ARM.1);
        if !(-1.0..=1.0).contains(&bend) {
            return None;
        }
        let elbow = bend.acos();
        let inner = (ARM.1 * elbow.sin()).atan2(ARM.0 + ARM.1 * elbow.cos());
        let shoulder = out.atan2(up) - inner;
        Some([
            place.y.atan2(place.x),
            shoulder,
            elbow,
            PI - shoulder - elbow,
        ])
    }

    fn scene(&self) -> Scene {
        let cube = self.cube().position;
        let mut touching = [false; 2];
        for contact in self.actor.world.contacts() {
            let of = |side: Side| match side {
                Side::Link { robot, link } => Some((robot, link)),
                Side::Scenery => None,
            };
            let [Some(first), Some(second)] = contact.sides.map(of) else {
                continue;
            };
            if contact.force == Vec3::ZERO || (first.0 != self.cube && second.0 != self.cube) {
                continue;
            }
            for (touching, finger) in touching.iter_mut().zip(self.fingers) {
                *touching |= first.1 == finger || second.1 == finger;
            }
        }
        let away = cube - Self::goal();
        let touched = touching.contains(&true);
        Scene {
            tool: self.tool(),
            cube,
            lift: (cube.z - HALF).max(0.0),
            gripped: touching == [true; 2],
            touched,
            placed: away.x.hypot(away.y) < NEAR.0 && away.z.abs() < NEAR.1,
        }
    }

    fn look(&self, observation: &mut [f32]) {
        let mut numbers = Vec::with_capacity(observation.len());
        for motor in 0..self.actor.motors.len() {
            let (position, velocity) = self.actor.joint(motor);
            let lag = self.actor.motors[motor].target - position;
            numbers.extend([position, velocity, lag]);
        }
        let (scene, cube) = (self.scene(), self.cube());
        let (reach, carry) = (scene.cube - scene.tool, Self::goal() - scene.cube);
        // Sin que se pierda lo pequeño cuando ya está cerca.
        let fine = |away: Vec3| away * (away.norm() + 0.02).recip();
        let rotation = cube.orientation.to_rotation();
        let velocity = rotation * cube.velocity.linear;
        // Un cubo es igual cada cuarto de vuelta: lo que importa es cómo está girado respecto a la mano.
        let (edge, hand) = (
            rotation * Vec3::X,
            self.robot().link_pose(self.palm).rotation * Vec3::Y,
        );
        let turn = 4.0 * (edge.y.atan2(edge.x) - hand.y.atan2(hand.x));
        for vector in [scene.tool, reach, fine(reach), carry, fine(carry), velocity] {
            numbers.extend([vector.x, vector.y, vector.z]);
        }
        numbers.extend([turn.cos(), turn.sin()]);
        numbers
            .extend([scene.gripped, scene.touched, scene.placed].map(|x| f64::from(u8::from(x))));
        for (place, number) in observation.iter_mut().zip(numbers) {
            *place = number as f32;
        }
    }

    /// Pone el brazo y las cosas que lleva la mano.
    fn pose(&mut self, joints: [f64; JOINTS], opening: f64) {
        for (motor, joint) in joints.into_iter().enumerate() {
            self.actor.place(motor, joint);
        }
        for finger in JOINTS..self.actor.motors.len() {
            self.actor.place(finger, opening);
        }
    }

    /// Un sitio de la mesa donde puede estar el cubo.
    fn on_the_table(random: &mut Random) -> Vec3 {
        let (far, around) = (
            random.between(FAR.0, FAR.1),
            random.between(AROUND.0, AROUND.1),
        );
        Vec3::new(far * around.cos(), far * around.sin(), HALF)
    }

    /// La mano mirando hacia abajo, encima de cualquier sitio.
    fn hovering(random: &mut Random) -> Option<[f64; JOINTS]> {
        let place = Self::on_the_table(random);
        Self::from_above(place + Vec3::Z * random.between(0.08, 0.2))
    }

    fn put_cube(&mut self, position: Vec3, heading: f64) {
        let cube = self.actor.world.robot_mut(self.cube);
        cube.state_mut().base = Some(FloatingBase {
            position,
            orientation: UnitQuat::from_rotation_vector(Vec3::Z * heading),
            ..FloatingBase::AT_REST
        });
    }

    fn reward(scene: Scene, abrupt: f64) -> f64 {
        let near = |distance: f64, scale: f64| 1.0 - (distance / scale).tanh();
        let earned = if scene.placed {
            // Ya está: solo falta soltarlo y apartarse.
            let clear = ((scene.tool - scene.cube).norm() / 0.08).min(1.0);
            let released = if scene.touched { 0.0 } else { 0.5 };
            1.2 + released + 0.3 * clear
        } else {
            let reach = near((scene.cube - scene.tool).norm(), 0.1);
            let grip = if scene.gripped { 1.0 } else { 0.0 };
            // Lo bastante para pasar por encima del borde del pedestal.
            let lift = (scene.lift / 0.06).min(1.0) * grip;
            let carry = near((Pick::goal() - scene.cube).norm(), 0.15);
            0.2 * reach + 0.1 * grip + 0.3 * lift + 0.5 * lift * carry
        };
        earned - 0.01 * abrupt
    }
}

impl Environment for Pick {
    fn observation_size(&self) -> usize {
        3 * (JOINTS + 2) + 6 * 3 + 2 + 3
    }

    fn action_size(&self) -> usize {
        JOINTS + 1
    }

    fn longest_episode(&self) -> u32 {
        EPISODE
    }

    fn watch(&mut self, on: bool) {
        self.actor.watch(on);
    }

    fn audit(&self) -> Option<Audit> {
        self.actor.audit()
    }

    fn solved(&self) -> bool {
        self.held >= HOLD
    }

    fn reset(&mut self, random: &mut Random, observation: &mut [f32]) -> Result<(), WorldError> {
        (self.steps, self.held) = (0, 0);
        self.actor.restart(self.variety, None, random)?;
        let spread = MASS.1 * self.variety.load / Variety::USUAL.load;
        let mass = MASS.0 + random.between(-spread, spread);
        let inertia = self.unit.scaled(mass)?;
        let cube = self.actor.world.robot_mut(self.cube);
        cube.set_inertia(LinkId::BASE, inertia)?;

        let stage = match self.start {
            Start::Beginning => 0,
            Start::Anywhere => random.below(4),
        };
        let mut place = Self::on_the_table(random);
        let mut heading = random.between(0.0, PI);
        // Todos los sitios de la mesa están a mano: la postura estirada no llega a usarse.
        let hover = Self::hovering(random).unwrap_or([0.0; JOINTS]);
        match stage {
            // La mano abierta, justo encima del cubo o ya a su altura.
            2 => {
                let above = place + Vec3::Z * random.between(0.012, 0.06);
                let joints = Self::from_above(above).unwrap_or(hover);
                heading = joints[0] + random.between(-0.2, 0.2);
                self.pose(joints, OPEN);
            }
            // El cubo ya cogido, en cualquier parte, también cerca de su sitio.
            3 => {
                place = if random.below(2) == 0 {
                    place + Vec3::Z * random.between(0.0, 0.15)
                } else {
                    let aside = Vec3::new(
                        random.between(-0.04, 0.04),
                        random.between(-0.02, 0.04),
                        0.0,
                    );
                    Self::goal() + aside + Vec3::Z * random.between(0.005, 0.08)
                };
                let joints = Self::from_above(place + Vec3::Z * 0.012).unwrap_or(hover);
                heading = joints[0];
                self.pose(joints, HALF);
                for finger in JOINTS..self.actor.motors.len() {
                    self.actor.aim(finger, 0.0);
                }
            }
            _ => {
                let opening = random.between(0.0, OPEN);
                self.pose(hover, opening);
            }
        }
        self.put_cube(place, heading);
        self.look(observation);
        Ok(())
    }

    fn step(
        &mut self,
        action: &[f32],
        random: &mut Random,
        observation: &mut [f32],
    ) -> Result<Outcome, WorldError> {
        play(self, action, random, observation)
    }
}

impl Exhibit for Pick {
    fn actor(&self) -> &Actor {
        &self.actor
    }

    fn actor_mut(&mut self) -> &mut Actor {
        &mut self.actor
    }

    fn begin(&mut self, action: &[f32]) {
        self.abrupt = 0.0;
        for (motor, &action) in action[..JOINTS].iter().enumerate() {
            let action = clip(action);
            self.abrupt += action * action;
            self.actor.shift(motor, SHIFT * action);
        }
        // Los dos dedos a la vez: uno abierto del todo, menos uno cerrado.
        let opening = 0.5 * OPEN * (1.0 + clip(action[JOINTS]));
        for finger in JOINTS..self.actor.motors.len() {
            self.actor.aim(finger, opening);
        }
    }

    fn finish(&mut self, _: &mut Random, observation: &mut [f32]) -> Outcome {
        self.steps += 1;
        self.look(observation);
        let scene = self.scene();
        let done = scene.placed && !scene.touched;
        self.held = if done { self.held + 1 } else { 0 };
        Outcome {
            reward: Self::reward(scene, self.abrupt) as f32,
            end: (self.steps >= EPISODE).then_some(End::TimeUp),
        }
    }

    fn see(&self, observation: &mut [f32]) {
        self.look(observation);
    }

    fn linger(&mut self) {
        self.steps = 0;
    }

    fn another(&mut self, random: &mut Random) -> Result<(), WorldError> {
        self.held = 0;
        let place = Self::on_the_table(random);
        self.put_cube(place, random.between(0.0, PI));
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn task(variety: Variety, start: Start) -> (Pick, Random, Vec<f32>) {
        let task = Pick::new(variety, start).unwrap();
        let sight = vec![0.0; task.observation_size()];
        (task, Random::new(8, 0), sight)
    }

    /// Un paso con la mano parada y el cubo entre los dedos, a un milímetro de cada uno, yendo hacia el primero a
    /// `speed` metros por segundo.
    fn between_the_fingers(speed: f64) -> Scene {
        let (mut task, mut random, mut sight) = task(Variety::NONE, Start::Beginning);
        task.reset(&mut random, &mut sight).unwrap();
        let joints = Pick::from_above(Vec3::new(0.2, 0.0, 0.15)).unwrap();
        task.pose(joints, HALF + 0.001);
        let across = task.robot().link_pose(task.palm).rotation * Vec3::Y;
        task.put_cube(task.tool(), across.y.atan2(across.x));
        let cube = task.actor.world.robot_mut(task.cube).state_mut();
        cube.base.as_mut().unwrap().velocity.linear = Vec3::X * speed;
        task.actor.advance(1).unwrap();
        task.scene()
    }

    #[test]
    fn a_grip_takes_both_fingers() {
        // Tan cerca, el motor de física ya empareja el cubo con los dos, pero no se tocan.
        let still = between_the_fingers(0.0);
        assert!(!still.touched && !still.gripped);
        for speed in [1.0, -1.0] {
            let hit = between_the_fingers(speed);
            assert!(hit.touched && !hit.gripped, "{speed}");
        }
    }

    #[test]
    fn cubes_weigh_more_or_less() {
        for (variety, spread) in [
            (Variety::NONE, 0.0),
            (Variety::USUAL, 0.05),
            (Variety::USUAL.times(1.5).unwrap(), 0.075),
        ] {
            let (mut task, mut random, mut sight) = task(variety, Start::Beginning);
            let (mut least, mut most) = (f64::INFINITY, 0.0f64);
            for _ in 0..500 {
                task.reset(&mut random, &mut sight).unwrap();
                let mass = task.actor.world.robot(task.cube).model().links()[0]
                    .inertia
                    .mass();
                (least, most) = (least.min(mass), most.max(mass));
            }
            let near = 0.05 * spread + 1e-12;
            assert!(least >= 0.1 - spread - 1e-12 && least <= 0.1 - spread + near);
            assert!(most <= 0.1 + spread + 1e-12 && most >= 0.1 + spread - near);
        }
    }

    #[test]
    fn lessons_start_half_way_in_many_places() {
        /// Lo menor y lo mayor que se ha visto, y lo que se esperaba.
        struct Range(f64, f64, [f64; 2]);
        let mut ranges = [
            ("above the cube", [0.012, 0.06]),
            ("turned from the hand", [-0.2, 0.2]),
            ("carried over the table", [0.02, 0.17]),
            ("carried, aside in x", [-0.04, 0.04]),
            ("carried, aside in y", [-0.02, 0.04]),
            ("carried over the pedestal", [0.005, 0.08]),
        ]
        .map(|(name, limits)| (name, Range(f64::INFINITY, f64::NEG_INFINITY, limits)));
        let (mut task, mut random, mut sight) = task(Variety::USUAL, Start::Anywhere);
        for _ in 0..4000 {
            task.reset(&mut random, &mut sight).unwrap();
            let (cube, tool) = (task.cube(), task.tool());
            let apart = tool - cube.position;
            if apart.x.hypot(apart.y) > 1e-9 {
                // La mano, en otra parte.
                continue;
            }
            let edge = cube.orientation.to_rotation() * Vec3::X;
            let hand = task.robot().state().positions[0];
            let turned = edge.y.atan2(edge.x) - hand;
            let opening = task.robot().state().positions[JOINTS];
            let from_goal = cube.position - Pick::goal();
            let values = if opening == OPEN {
                vec![(0, apart.z), (1, turned)]
            } else {
                assert!((apart.z - 0.012).abs() < 1e-9 && turned.abs() < 1e-9);
                // El cubo de la mesa nunca empieza tan cerca del pedestal.
                if from_goal.x.hypot(from_goal.y) < 0.06 {
                    vec![(3, from_goal.x), (4, from_goal.y), (5, from_goal.z)]
                } else {
                    vec![(2, cube.position.z)]
                }
            };
            for (which, value) in values {
                let range = &mut ranges[which].1;
                (range.0, range.1) = (range.0.min(value), range.1.max(value));
            }
        }
        for (name, Range(least, most, [low, high])) in ranges {
            let near = 0.03 * (high - low);
            assert!((low - 1e-9..low + near).contains(&least), "{name}: {least}");
            assert!((high - near..high + 1e-9).contains(&most), "{name}: {most}");
        }
    }

    #[test]
    fn only_the_fingers_count_as_touching() {
        let (mut task, mut random, mut sight) = task(Variety::NONE, Start::Beginning);
        task.reset(&mut random, &mut sight).unwrap();
        // El cubo contra la columna del brazo, que llega a cuatro centímetros del centro.
        task.put_cube(Vec3::new(0.04 + HALF, 0.0, 0.08), 0.0);
        let cube = task.actor.world.robot_mut(task.cube);
        let base = cube.state_mut().base.as_mut().unwrap();
        base.velocity.linear = Vec3::X * -0.5;
        task.actor.world.step().unwrap();
        let column = task.actor.link("turntable").unwrap();
        let pressed = task.actor.world.contacts().any(|contact| {
            let on_it = |side| matches!(side, Side::Link { robot, link } if robot != task.cube && link == column);
            contact.force != Vec3::ZERO && contact.sides.into_iter().any(on_it)
        });
        assert!(pressed);
        let scene = task.scene();
        assert!(!scene.touched && !scene.gripped);
    }
}
