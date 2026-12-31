use std::f64::consts::TAU;

use mn_math::{RigidInertia, SymMat3, UnitQuat, Vec3};
use mn_model::{Base, LinkId};
use mn_physics::{FloatingBase, Robot, WorldError};

use super::actor::{Actor, Variety};
use super::exhibit::{Exhibit, SECONDS_PER_ACTION, TIMESTEP, play};
use super::{TaskError, clip};
use crate::{Audit, End, Environment, Outcome, Random};

/// Diez segundos.
const EPISODE: u32 = 500;
/// Cuándo cambia la orden.
const CHANGE: u32 = 250;
/// Desde cuándo se le juzga.
const JUDGED: u32 = 350;
/// Cuándo puede empezar cada empujón.
const PUSHES: [(u32, u32); 2] = [(50, 200), (260, 330)];
/// Lo que dura, en pasos de control: una décima de segundo.
const PUSH_LENGTH: u32 = 5;
/// Metros por segundo que cambiaría la velocidad, como mucho.
const PUSH: f64 = 1.0;
/// Lo que se puede apartar de lo pedido, en metros y en radianes por segundo.
const TOLERANCE: (f64, f64) = (0.1, 0.2);

const LEGS: usize = 4;
const MOTORS: usize = 3 * LEGS;
/// Abrir la pata, muslo y rodilla, en la postura de la que parten las acciones, y lo que los mueve cada una.
const REST: [f64; 3] = [0.0, 0.7, -1.4];
const SWING: [f64; 3] = [0.25, 0.5, 0.5];
const BONE: f64 = 0.12;
const SOLE: f64 = 0.015;
/// Lo menos que puede valer el coseno de lo que se inclina: sesenta grados.
const UPRIGHT: f64 = 0.5;
/// Segundos en el aire a partir de los que un paso se paga, y lo más que se paga.
const AIR: (f64, f64) = (0.1, 0.3);
/// Del rozamiento seco variado, lo que le toca al suelo.
const GRIP_SHARE: f64 = 0.6;

/// Lo que se le pide al cuadrúpedo, visto desde él.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Order {
    /// Metros por segundo.
    pub forward: f64,
    /// Metros por segundo hacia su izquierda.
    pub sideways: f64,
    /// Radianes por segundo hacia su izquierda.
    pub turn: f64,
}

impl Order {
    /// Lo más que se le pide en cada sentido.
    const LOWEST: Self = Self {
        forward: -0.3,
        sideways: -0.2,
        turn: -0.8,
    };
    const HIGHEST: Self = Self {
        forward: 0.6,
        sideways: 0.2,
        turn: 0.8,
    };

    /// Una cualquiera. Una de cada diez es quedarse quieto.
    fn any(random: &mut Random) -> Self {
        let mut between = |low, high| random.between(low, high);
        let order = Self {
            forward: between(Self::LOWEST.forward, Self::HIGHEST.forward),
            sideways: between(Self::LOWEST.sideways, Self::HIGHEST.sideways),
            turn: between(Self::LOWEST.turn, Self::HIGHEST.turn),
        };
        if random.below(10) == 0 {
            Self::default()
        } else {
            order
        }
    }

    /// Lo que se aparta de lo que hace el robot, en metros y en radianes por segundo.
    fn missed_by(self, done: Self) -> (f64, f64) {
        let ahead = done.forward - self.forward;
        (
            ahead.hypot(done.sideways - self.sideways),
            (done.turn - self.turn).abs(),
        )
    }
}

/// Un empujón: cuándo empieza y con qué fuerza.
#[derive(Debug, Clone, Copy, Default)]
struct Push {
    start: u32,
    force: Vec3,
}

/// Andar a cuatro patas hacia donde se le diga, aunque le empujen (ADR 0021).
#[derive(Debug, Clone)]
pub struct Walk {
    actor: Actor,
    variety: Variety,
    feet: [LinkId; LEGS],
    /// Lo que no puede tocar el suelo.
    body: Vec<LinkId>,
    load: RigidInertia,
    order: Order,
    pushes: [Push; 2],
    steps: u32,
    last: [f64; MOTORS],
    /// Lo que cambian las órdenes de la última acción, al cuadrado.
    abrupt: f64,
    /// Segundos que lleva cada pie en el aire, y dónde estaba.
    air: [f64; LEGS],
    places: [Vec3; LEGS],
    /// Lo que ha ido haciendo desde que se le juzga, sumado.
    done: Order,
}

impl Walk {
    /// # Errors
    ///
    /// No debería: el robot es siempre el mismo.
    pub fn new(variety: Variety) -> Result<Self, TaskError> {
        let urdf = include_str!("../../../../robots/quadruped.urdf");
        let actor = Actor::new(urdf, Base::Floating, TIMESTEP)?;
        let model = actor.robot().model();
        let body = model.link_ids().zip(model.links());
        let body = body
            .filter(|(_, link)| !link.name.ends_with("foot") && !link.name.ends_with("shin"))
            .map(|(id, _)| id)
            .collect();
        let foot = |leg: &str| actor.link(&format!("{leg}_foot"));
        // Una caja de seis centímetros en medio del lomo. El tronco pesa doce veces la mano del brazo, y lleva
        // cuatro veces más.
        let side = 0.06 * 0.06 / 6.0;
        let load = RigidInertia::new(
            4.0,
            Vec3::Z * 0.05,
            SymMat3::diagonal(side, side, side) * 4.0,
        )?;
        Ok(Self {
            feet: [
                foot("front_left")?,
                foot("front_right")?,
                foot("rear_left")?,
                foot("rear_right")?,
            ],
            body,
            actor,
            variety,
            load,
            order: Order::default(),
            pushes: [Push::default(); 2],
            steps: 0,
            last: [0.0; MOTORS],
            air: [0.0; LEGS],
            places: [Vec3::ZERO; LEGS],
            done: Order::default(),
            abrupt: 0.0,
        })
    }

    #[must_use]
    pub fn robot(&self) -> &Robot {
        self.actor.robot()
    }

    #[must_use]
    pub const fn order(&self) -> Order {
        self.order
    }

    /// Cambia la orden. A mitad del episodio volverá a cambiar sola.
    pub const fn set_order(&mut self, order: Order) {
        self.order = order;
    }

    /// Lo que está haciendo ahora mismo, visto desde él.
    #[must_use]
    pub fn doing(&self) -> Order {
        let base = self.base();
        Order {
            forward: base.velocity.linear.x,
            sideways: base.velocity.linear.y,
            turn: base.velocity.angular.z,
        }
    }

    fn base(&self) -> FloatingBase {
        self.robot().state().base.unwrap_or(FloatingBase::AT_REST)
    }

    /// Hacia dónde está arriba, en los ejes del tronco.
    fn up(&self) -> Vec3 {
        self.base().orientation.to_rotation().inverse_mul(Vec3::Z)
    }

    /// Qué pies se apoyan.
    fn standing(&self) -> [bool; LEGS] {
        self.feet
            .map(|foot| self.actor.footholds().any(|link| link == foot))
    }

    fn feet_places(&self) -> [Vec3; LEGS] {
        self.feet
            .map(|foot| self.robot().link_pose(foot).translation)
    }

    fn look(&self, observation: &mut [f32]) {
        let (up, base) = (self.up(), self.base());
        let (linear, angular) = (base.velocity.linear, base.velocity.angular);
        let mut numbers = Vec::with_capacity(observation.len());
        for vector in [up, linear, angular] {
            numbers.extend([vector.x, vector.y, vector.z]);
        }
        numbers.extend([self.order.forward, self.order.sideways, self.order.turn]);
        numbers.extend(self.standing().map(|on| f64::from(u8::from(on))));
        for motor in 0..MOTORS {
            let (position, velocity) = self.actor.joint(motor);
            numbers.extend([position, velocity, self.last[motor]]);
        }
        for (place, number) in observation.iter_mut().zip(numbers) {
            *place = number as f32;
        }
    }

    /// Lo que gana en un paso, sin lo que cuesta cambiar de idea.
    fn earned(&mut self) -> f64 {
        let (off, turned) = self.order.missed_by(self.doing());
        let (up, velocity) = (self.up(), self.base().velocity);
        let bounce = velocity.linear.z.powi(2);
        let rocking = velocity.angular.x.powi(2) + velocity.angular.y.powi(2);
        let leaning = up.x * up.x + up.y * up.y;
        let robot = self.robot();
        let efforts = (0..MOTORS).map(|motor| robot.motor_effort(motor).powi(2));
        let effort: f64 = efforts.sum();

        let moving = self.order != Order::default();
        let (mut stepping, mut sliding) = (0.0, 0.0);
        let places = self.feet_places();
        for (leg, on) in self.standing().into_iter().enumerate() {
            if on {
                if self.air[leg] == 0.0 {
                    let slide = places[leg] - self.places[leg];
                    sliding += (slide.x.hypot(slide.y) / SECONDS_PER_ACTION).powi(2);
                } else if moving {
                    stepping += self.air[leg].min(AIR.1) - AIR.0;
                }
                self.air[leg] = 0.0;
            } else {
                self.air[leg] += SECONDS_PER_ACTION;
            }
        }
        self.places = places;
        (-off * off / 0.04).exp() + 0.5 * (-turned * turned / 0.16).exp() + 2.0 * stepping
            - bounce
            - 0.02 * rocking
            - 2.0 * leaning
            - 0.002 * effort
            - 0.3 * sliding
    }
}

impl Environment for Walk {
    fn observation_size(&self) -> usize {
        3 * 3 + 3 + LEGS + 3 * MOTORS
    }

    fn action_size(&self) -> usize {
        MOTORS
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
        let share = 1.0 / f64::from(EPISODE - JUDGED);
        let average = Order {
            forward: self.done.forward * share,
            sideways: self.done.sideways * share,
            turn: self.done.turn * share,
        };
        let (off, turned) = self.order.missed_by(average);
        self.steps >= EPISODE && off < TOLERANCE.0 && turned < TOLERANCE.1
    }

    fn reset(&mut self, random: &mut Random, observation: &mut [f32]) -> Result<(), WorldError> {
        self.steps = 0;
        self.last = [0.0; MOTORS];
        self.air = [0.0; LEGS];
        self.done = Order::default();
        self.order = Order::any(random);
        self.actor
            .restart(self.variety, Some((LinkId::BASE, self.load)), random)?;
        let slip = GRIP_SHARE * self.variety.friction;
        self.actor
            .set_grip(random.between(1.0 - slip, 1.0 + slip))?;
        let mass = self.actor.mass();
        self.pushes = PUSHES.map(|(first, last)| {
            let angle = random.between(0.0, TAU);
            let speed = random.between(0.0, PUSH);
            let seconds = f64::from(PUSH_LENGTH) * SECONDS_PER_ACTION;
            Push {
                start: first + random.below((last - first) as usize) as u32,
                force: Vec3::new(angle.cos(), angle.sin(), 0.0) * (mass * speed / seconds),
            }
        });
        for motor in 0..MOTORS {
            let angle = REST[motor % 3] + random.between(-0.1, 0.1);
            self.actor.place(motor, angle);
        }
        // Con las patas en su postura, los pies quedarían a dos centímetros del suelo.
        let height = 2.0 * BONE * REST[1].cos() + SOLE + 0.02;
        let turn = Vec3::Z * random.between(0.0, TAU);
        self.actor.robot_mut().state_mut().base = Some(FloatingBase {
            position: Vec3::Z * height,
            orientation: UnitQuat::from_rotation_vector(turn),
            ..FloatingBase::AT_REST
        });
        self.places = self.feet_places();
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

impl Exhibit for Walk {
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
            let aim = REST[motor % 3] + SWING[motor % 3] * action;
            self.actor.aim(motor, aim);
        }
        let now = self.steps;
        let pushing = self
            .pushes
            .iter()
            .find(|push| (push.start..push.start + PUSH_LENGTH).contains(&now));
        self.actor
            .push(pushing.map_or(Vec3::ZERO, |push| push.force));
    }

    fn finish(&mut self, random: &mut Random, observation: &mut [f32]) -> Outcome {
        self.steps += 1;

        let reward = (self.earned() - 0.02 * self.abrupt).max(0.0);
        if self.steps > JUDGED {
            let doing = self.doing();
            self.done.forward += doing.forward;
            self.done.sideways += doing.sideways;
            self.done.turn += doing.turn;
        }
        if self.steps == CHANGE {
            self.order = Order::any(random);
        }
        self.look(observation);
        let fallen =
            self.up().z < UPRIGHT || self.actor.footholds().any(|link| self.body.contains(&link));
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
        // La orden cambia, los empujones llegan y las cuentas se hacen según los pasos que lleve.
        (self.steps, self.done) = (0, Order::default());
        self.pushes = [Push::default(); 2];
    }

    fn steer(&mut self, ahead: f64, turn: f64) {
        self.order = Order {
            forward: ahead.clamp(Order::LOWEST.forward, Order::HIGHEST.forward),
            sideways: 0.0,
            turn: turn.clamp(Order::LOWEST.turn, Order::HIGHEST.turn),
        };
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// El rozamiento con el suelo: lo más que empuja un pie de lado, por cada newton que carga, si el robot
    /// llega resbalando.
    fn grip(task: &mut Walk) -> f64 {
        let base = task.actor.robot_mut().state_mut().base.as_mut().unwrap();
        base.velocity.linear = Vec3::X * 3.0;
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
    fn robots_start_ready_to_walk_and_no_two_are_the_same() {
        let mut task = Walk::new(Variety::USUAL).unwrap();
        let mut random = Random::new(9, 0);
        let mut sight = vec![0.0; task.observation_size()];
        // Por orden: los tres ángulos de una pata, cuándo llega cada empujón y lo que agarra el suelo.
        // Lo que agarran dos cosas es la media geométrica de las dos.
        let slip = 0.6 * Variety::USUAL.friction;
        let limits = [
            (-0.1, 0.1),
            (0.6, 0.8),
            (-1.5, -1.3),
            (50.0, 199.0),
            (260.0, 329.0),
            ((1.0 - slip).sqrt(), (1.0 + slip).sqrt()),
        ];
        let mut seen = [(f64::INFINITY, f64::NEG_INFINITY); 6];
        let mut still = Walk::new(Variety::NONE).unwrap();
        still.reset(&mut random, &mut sight).unwrap();
        let usual = grip(&mut still);
        for _ in 0..1000 {
            task.reset(&mut random, &mut sight).unwrap();
            let (hip, _) = task.actor.joint(0);
            let (thigh, _) = task.actor.joint(1);
            let (knee, _) = task.actor.joint(2);
            let [first, second] = task.pushes.map(|push| f64::from(push.start));
            // Los pies, a unos dos centímetros del suelo: con las patas algo distintas no quedan todos igual.
            for place in task.feet_places() {
                assert!((0.005..0.04).contains(&(place.z - SOLE)), "{place:?}");
            }
            let numbers = [hip, thigh, knee, first, second, grip(&mut task) / usual];
            for (seen, number) in seen.iter_mut().zip(numbers) {
                *seen = (seen.0.min(number), seen.1.max(number));
            }
        }
        for ((least, most), (low, high)) in seen.into_iter().zip(limits) {
            let near = 0.03 * (high - low);
            assert!((low - 1e-9..low + near).contains(&least), "{least} {low}");
            assert!((high - near..high + 1e-9).contains(&most), "{most} {high}");
        }
    }
}
