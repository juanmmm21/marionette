use std::collections::VecDeque;

use mn_math::{RigidInertia, SymMat3, Transform, Vec3};
use mn_model::{Base, LinkId};
use mn_physics::{Robot, WorldError};

use super::actor::{Actor, Variety};
use super::exhibit::{Exhibit, SECONDS_PER_ACTION, TIMESTEP, play};
use super::{TaskError, clip};
use crate::{Audit, End, Environment, Outcome, Random};

/// Diez segundos.
const EPISODE: u32 = 500;
/// Cinco segundos: en ellos se mide la velocidad con la que se juzga.
const JUDGED: usize = 250;
/// Metros por segundo que se le pueden pedir.
const SPEEDS: (f64, f64) = (0.4, 1.0);
/// Lo que se puede apartar de lo pedido, en partes de uno.
const TOLERANCE: f64 = 0.2;
/// Cadera, rodilla y tobillo, en la postura de la que parten las acciones, y lo que las mueve cada una.
const REST: [f64; 3] = [-0.4, 0.8, -0.4];
const SWING: [f64; 3] = [0.7, 0.7, 0.4];
/// Radianes a los que el cuerpo ya se cae.
const TILT: f64 = 0.8;
/// Los de los huesos, y el radio del pie.
const BONE: f64 = 0.16;
const SOLE: f64 = 0.015;
/// Del rozamiento seco variado, lo que le toca al suelo.
const GRIP_SHARE: f64 = 0.6;

/// Ir hacia delante a saltos sobre una sola pierna, a la velocidad que se le pida (ADR 0020).
#[derive(Debug, Clone)]
pub struct Hop {
    actor: Actor,
    variety: Variety,
    torso: LinkId,
    foot: LinkId,
    /// Avance, altura y giro del cuerpo en el estado.
    body: [usize; 3],
    load: RigidInertia,
    speed: f64,
    steps: u32,
    /// Lo que pidió la última acción.
    last: [f64; 3],
    /// Lo que cambian las órdenes de la última acción, al cuadrado.
    abrupt: f64,
    /// Dónde estaba al acabar cada uno de los últimos pasos de control.
    trail: VecDeque<f64>,
}

impl Hop {
    /// # Errors
    ///
    /// No debería: el robot es siempre el mismo.
    pub fn new(variety: Variety) -> Result<Self, TaskError> {
        let urdf = include_str!("../../../../robots/hopper.urdf");
        let actor = Actor::new(urdf, Base::Fixed(Transform::IDENTITY), TIMESTEP)?;
        // Una caja de seis centímetros en medio del cuerpo.
        let side = 0.06 * 0.06 / 6.0;
        Ok(Self {
            torso: actor.link("torso")?,
            foot: actor.link("foot")?,
            body: [
                actor.coordinate("forward")?,
                actor.coordinate("lift")?,
                actor.coordinate("pitch")?,
            ],
            actor,
            variety,
            load: RigidInertia::new(1.0, Vec3::Z * 0.09, SymMat3::diagonal(side, side, side))?,
            speed: 0.0,
            steps: 0,
            last: [0.0; 3],
            abrupt: 0.0,
            trail: VecDeque::with_capacity(JUDGED + 1),
        })
    }

    #[must_use]
    pub fn robot(&self) -> &Robot {
        self.actor.robot()
    }

    /// Metros por segundo que se le piden.
    #[must_use]
    pub const fn asked_speed(&self) -> f64 {
        self.speed
    }

    /// Metros por segundo que ha llevado de media, en los últimos cinco segundos como mucho.
    #[must_use]
    pub fn average_speed(&self) -> f64 {
        match (self.trail.front(), self.trail.back()) {
            (Some(first), Some(last)) if self.trail.len() > 1 => {
                (last - first) / ((self.trail.len() - 1) as f64 * SECONDS_PER_ACTION)
            }
            _ => 0.0,
        }
    }

    /// Metros que lleva avanzados.
    #[must_use]
    pub fn place(&self) -> f64 {
        self.robot().state().positions[self.body[0]]
    }

    /// Si el pie se apoya en el suelo.
    #[must_use]
    pub fn is_on_the_ground(&self) -> bool {
        self.actor.footholds().any(|link| link == self.foot)
    }

    fn look(&self, observation: &mut [f32]) {
        let state = self.robot().state();
        let [forward, lift, pitch] = self.body;
        let mut numbers = vec![
            state.positions[lift],
            state.positions[pitch],
            state.velocities[forward],
            state.velocities[lift],
            state.velocities[pitch],
            self.speed,
            f64::from(u8::from(self.is_on_the_ground())),
        ];
        for motor in 0..self.actor.motors.len() {
            let (position, velocity) = self.actor.joint(motor);
            numbers.extend([position, velocity, self.last[motor]]);
        }
        for (place, number) in observation.iter_mut().zip(numbers) {
            *place = number as f32;
        }
    }
}

impl Environment for Hop {
    fn observation_size(&self) -> usize {
        7 + 3 * REST.len()
    }

    fn action_size(&self) -> usize {
        REST.len()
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
        let off = (self.average_speed() - self.speed).abs();
        self.steps >= EPISODE && off < TOLERANCE * self.speed
    }

    fn reset(&mut self, random: &mut Random, observation: &mut [f32]) -> Result<(), WorldError> {
        self.steps = 0;
        self.last = [0.0; 3];
        self.speed = random.between(SPEEDS.0, SPEEDS.1);
        self.actor
            .restart(self.variety, Some((self.torso, self.load)), random)?;
        let slip = GRIP_SHARE * self.variety.friction;
        self.actor
            .set_grip(random.between(1.0 - slip, 1.0 + slip))?;
        let mut angles = REST;
        for (motor, angle) in angles.iter_mut().enumerate() {
            *angle += random.between(-0.1, 0.1);
            self.actor.place(motor, *angle);
        }
        let [_, lift, pitch] = self.body;
        let tilt = random.between(-0.05, 0.05);
        let (thigh, shin) = (tilt + angles[0], tilt + angles[0] + angles[1]);
        // El pie, aunque esté torcido, no pasa de dos centímetros por debajo del tobillo.
        let height = BONE * (thigh.cos() + shin.cos()) + SOLE + 0.02;
        let positions = &mut self.actor.robot_mut().state_mut().positions;
        positions[lift] = height;
        positions[pitch] = tilt;
        self.trail.clear();
        self.trail.push_back(self.place());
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

impl Exhibit for Hop {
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
            self.abrupt += (action - self.last[motor]).powi(2);
            self.last[motor] = action;
            self.actor.aim(motor, REST[motor] + SWING[motor] * action);
        }
    }

    fn finish(&mut self, _: &mut Random, observation: &mut [f32]) -> Outcome {
        self.steps += 1;
        let before = self.trail.back().copied().unwrap_or_default();
        if self.trail.len() > JUDGED {
            self.trail.pop_front();
        }
        self.trail.push_back(self.place());
        self.look(observation);

        let speed = (self.place() - before) / SECONDS_PER_ACTION;
        let off = (speed - self.speed) / 0.3;
        let tilt = self.robot().state().positions[self.body[2]];
        // Uno a la velocidad pedida y derecho.
        let reward =
            0.8 * (-off * off).exp() + 0.2 * (1.0 - (tilt / TILT).powi(2)) - 0.02 * self.abrupt;
        let fallen = tilt.abs() > TILT || self.actor.footholds().any(|link| link != self.foot);
        let end = if fallen {
            Some(End::Failed)
        } else if self.steps >= EPISODE {
            Some(End::TimeUp)
        } else {
            None
        };
        Outcome {
            reward: reward as f32,
            end,
        }
    }

    fn see(&self, observation: &mut [f32]) {
        self.look(observation);
    }

    fn linger(&mut self) {
        self.steps = 0;
    }

    fn steer(&mut self, ahead: f64, _: f64) {
        self.speed = ahead.clamp(SPEEDS.0, SPEEDS.1);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn started(variety: Variety, seed: u64) -> (Hop, Random, Vec<f32>) {
        let mut task = Hop::new(variety).unwrap();
        let mut random = Random::new(seed, 0);
        let mut sight = vec![0.0; task.observation_size()];
        task.reset(&mut random, &mut sight).unwrap();
        (task, random, sight)
    }

    /// Cómo acaba un paso de control si empieza a un metro del suelo e inclinado `tilt`.
    fn leaning(tilt: f64) -> Option<End> {
        let (mut task, mut random, mut sight) = started(Variety::NONE, 0);
        let [_, lift, pitch] = task.body;
        let positions = &mut task.actor.robot_mut().state_mut().positions;
        (positions[lift], positions[pitch]) = (1.0, tilt);
        let outcome = task.step(&[0.0; 3], &mut random, &mut sight).unwrap();
        outcome.end
    }

    #[test]
    fn leaning_too_much_is_falling_even_in_the_air() {
        for side in [1.0, -1.0] {
            assert_eq!(leaning(side * (TILT + 0.05)), Some(End::Failed));
            assert_eq!(leaning(side * (TILT - 0.05)), None);
        }
    }

    /// Lo más que empuja el pie de lado, por cada newton que carga, si llega al suelo resbalando.
    fn grip(task: &mut Hop) -> f64 {
        let along = task.body[0];
        task.actor.robot_mut().state_mut().velocities[along] = 3.0;
        let mut most = 0.0f64;
        for _ in 0..100 {
            task.actor.advance(1).unwrap();
            for contact in task.actor.world.contacts() {
                let force = contact.force;
                if force.z != 0.0 {
                    most = most.max((force.x.hypot(force.y) / force.z).abs());
                }
            }
        }
        most
    }

    #[test]
    fn the_floor_grips_more_or_less() {
        let usual = grip(&mut started(Variety::NONE, 0).0);
        let (mut task, mut random, mut sight) = started(Variety::USUAL, 1);
        let (mut least, mut most) = (f64::INFINITY, 0.0f64);
        for _ in 0..500 {
            task.reset(&mut random, &mut sight).unwrap();
            let grip = grip(&mut task) / usual;
            (least, most) = (least.min(grip), most.max(grip));
        }
        // Lo que agarran dos cosas es la media geométrica de las dos.
        let slip = GRIP_SHARE * Variety::USUAL.friction;
        let (low, high) = ((1.0 - slip).sqrt(), (1.0 + slip).sqrt());
        assert!((low - 1e-9..low + 0.01).contains(&least), "{least} {low}");
        assert!((high - 0.01..high + 1e-9).contains(&most), "{most} {high}");
    }
}
