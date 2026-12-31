use mn_math::{RigidInertia, SymMat3, Transform, Vec3};
use mn_model::{Base, LinkId};
use mn_physics::{Robot, WorldError};

use super::actor::{Actor, Variety};
use super::exhibit::{Exhibit, TIMESTEP, play};
use super::{TaskError, clip};
use crate::{Audit, End, Environment, Outcome, Random};

/// Cuatro segundos.
const EPISODE: u32 = 200;
/// Lo que tiene que aguantar en el sitio al final: un segundo.
const HOLD: u32 = 50;
/// Metros a los que ya está en el sitio.
const NEAR: f64 = 0.01;
/// Los primeros motores mueven el brazo; los otros dos, los dedos.
const JOINTS: usize = 4;
/// Lo más que una acción mueve lo que se le pide a un motor, en radianes: tres por segundo.
const SHIFT: f64 = 0.06;
/// Entre los dedos, en el marco de la palma.
const TOOL: Vec3 = Vec3::new(0.0, 0.0, 0.08);
/// Dónde está el hombro y lo más lejos de él que se puede pedir, un poco antes de estirarse del todo.
const SHOULDER: Vec3 = Vec3::new(0.0, 0.0, 0.12);
const REACH: f64 = 0.4;
/// Lo más cerca de la mesa que se puede pedir.
const LOWEST: f64 = 0.07;
/// Los dedos, un poco abiertos.
const GRIP: f64 = 0.01;

/// Llevar la mano del brazo a un punto y dejarla allí, con un brazo distinto cada vez (ADR 0019).
#[derive(Debug, Clone)]
pub struct Reach {
    actor: Actor,
    variety: Variety,
    palm: LinkId,
    /// Los que no pueden acercarse a la mesa, además de la mano.
    elbow: LinkId,
    /// Un kilo de carga entre los dedos.
    load: RigidInertia,
    target: Vec3,
    /// Lo que cambian las órdenes de la última acción, al cuadrado.
    abrupt: f64,
    steps: u32,
    /// Pasos seguidos que lleva en el sitio.
    held: u32,
}

impl Reach {
    /// # Errors
    ///
    /// No debería: el robot es siempre el mismo.
    pub fn new(variety: Variety) -> Result<Self, TaskError> {
        let urdf = include_str!("../../../../robots/arm.urdf");
        let actor = Actor::new(urdf, Base::Fixed(Transform::IDENTITY), TIMESTEP)?;
        // Una bola de dos centímetros de radio.
        let ball = 0.4 * 0.02 * 0.02;
        Ok(Self {
            palm: actor.link("palm")?,
            elbow: actor.link("forearm")?,
            actor,
            variety,
            load: RigidInertia::new(1.0, TOOL, SymMat3::diagonal(ball, ball, ball))?,
            target: Vec3::ZERO,
            steps: 0,
            held: 0,
            abrupt: 0.0,
        })
    }

    #[must_use]
    pub fn robot(&self) -> &Robot {
        self.actor.robot()
    }

    /// Dónde está la mano.
    #[must_use]
    pub fn tool(&self) -> Vec3 {
        self.robot().link_pose(self.palm).point_to_parent(TOOL)
    }

    /// Dónde tiene que estar.
    #[must_use]
    pub const fn target(&self) -> Vec3 {
        self.target
    }

    /// Si la postura deja el brazo lejos de la mesa y de su propia base.
    fn is_clear(&self) -> bool {
        let robot = self.robot();
        let wrist = robot.link_pose(self.palm);
        let tip = wrist.point_to_parent(TOOL + Vec3::Z * 0.03);
        let points = [
            robot.link_pose(self.elbow).translation,
            wrist.translation,
            tip,
        ];
        points.iter().all(|point| {
            let beside = point.x.hypot(point.y) > 0.15;
            // La palma mide nueve centímetros de ancho.
            point.z > LOWEST && (beside || point.z > 0.25)
        })
    }

    /// Una postura cualquiera de las que se pueden tener.
    fn pose(&mut self, random: &mut Random) {
        loop {
            for motor in 0..JOINTS {
                let (low, high) = self.actor.motors[motor].range;
                // Sin llegar a los topes: allí no se podría corregir hacia los dos lados.
                self.actor.place(motor, 0.9 * random.between(low, high));
            }
            if self.is_clear() {
                return;
            }
        }
    }

    fn look(&self, observation: &mut [f32]) {
        let mut numbers = Vec::with_capacity(observation.len());
        for motor in 0..JOINTS {
            let (position, velocity) = self.actor.joint(motor);
            let lag = self.actor.motors[motor].target - position;
            numbers.extend([position, velocity, lag]);
        }
        let away = self.target - self.tool();
        // Hacia dónde falta, sin que se pierda lo pequeño cuando ya está cerca.
        let fine = away * (away.norm() + 0.02).recip();
        for vector in [self.tool(), away, fine] {
            numbers.extend([vector.x, vector.y, vector.z]);
        }
        for (place, number) in observation.iter_mut().zip(numbers) {
            *place = number as f32;
        }
    }
}

impl Environment for Reach {
    fn observation_size(&self) -> usize {
        3 * JOINTS + 9
    }

    fn action_size(&self) -> usize {
        JOINTS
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
        let load = Some((self.palm, self.load));
        self.actor.restart(self.variety, load, random)?;
        for finger in JOINTS..self.actor.motors.len() {
            self.actor.place(finger, GRIP);
        }
        self.pose(random);
        self.target = self.tool();
        self.pose(random);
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

impl Exhibit for Reach {
    fn actor(&self) -> &Actor {
        &self.actor
    }

    fn actor_mut(&mut self) -> &mut Actor {
        &mut self.actor
    }

    fn begin(&mut self, action: &[f32]) {
        self.abrupt = 0.0;
        for (motor, &action) in action.iter().enumerate() {
            let action = clip(action);
            self.abrupt += action * action;
            self.actor.shift(motor, SHIFT * action);
        }
    }

    fn finish(&mut self, _: &mut Random, observation: &mut [f32]) -> Outcome {
        self.steps += 1;
        self.look(observation);
        let away = (self.target - self.tool()).norm();
        self.held = if away < NEAR { self.held + 1 } else { 0 };
        // Uno en el sitio y quieto. De lejos manda la primera parte; de cerca, la segunda.
        let near = 1.0 - 0.5 * (away / 0.2).tanh() - 0.5 * (away / 0.02).tanh();
        let touching = if self.actor.touches() { 0.5 } else { 0.0 };
        Outcome {
            reward: (near - 0.02 * self.abrupt - touching) as f32,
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
        // Para sacar un sitio al que llegue hay que poner el brazo allí un momento.
        let was: [f64; JOINTS] = std::array::from_fn(|motor| self.actor.joint(motor).0);
        let aimed: [f64; JOINTS] = std::array::from_fn(|motor| self.actor.motors[motor].target);
        self.pose(random);
        (self.target, self.held) = (self.tool(), 0);
        for motor in 0..JOINTS {
            self.actor.place(motor, was[motor]);
            self.actor.aim(motor, aimed[motor]);
        }
        Ok(())
    }

    fn target(&self) -> Option<Vec3> {
        Some(self.target)
    }

    fn set_target(&mut self, target: Vec3) {
        // Desde el hombro, y sin que la palma toque la mesa.
        let away = target - SHOULDER;
        let closer = SHOULDER + away * (REACH / away.norm().max(REACH));
        self.target = Vec3::new(closer.x, closer.y, closer.z.max(LOWEST));
        self.held = 0;
    }
}
