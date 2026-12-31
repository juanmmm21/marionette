use std::f64::consts::PI;

use mn_math::{RigidInertia, Rotation, SymMat3, Transform, UnitVec3, Vec3};
use mn_model::{Base, JointKind, JointLimits, JointSpec, LinkSpec, Model, ModelSpec};
use mn_physics::{RobotId, Settings, World, WorldError};

use super::{GRAVITY, TaskError, clip};
use crate::{End, Environment, Outcome, Random};

const MASS: f64 = 1.0;
const LENGTH: f64 = 1.0;
/// Newtons por metro. Para sostenerlo en horizontal harían falta 4,9: hay que tomar impulso.
const STRENGTH: f64 = 2.0;
const TIMESTEP: f64 = 0.005;
const STEPS_PER_ACTION: u32 = 10;
/// Diez segundos.
const EPISODE: u32 = 200;
/// Lo que cabe esperar que gire, en radianes por segundo. Deja lo que ve la red alrededor de uno.
const USUAL_SPEED: f64 = 8.0;

/// Subir una varilla y dejarla de pie, con un motor que no puede levantarla de un tirón.
#[derive(Debug, Clone)]
pub struct Pendulum {
    world: World,
    robot: RobotId,
    steps: u32,
}

impl Pendulum {
    /// # Errors
    ///
    /// No debería: sus medidas son siempre las mismas.
    pub fn new() -> Result<Self, TaskError> {
        let across = MASS * LENGTH * LENGTH / 12.0;
        // Delgada, pero no sin grosor: girar sobre sí misma también tiene que costar algo.
        let along = 1e-3 * across;
        let link = |name: &str, inertia| LinkSpec {
            name: name.to_owned(),
            inertia,
            colliders: Vec::new(),
        };
        let rod = RigidInertia::new(
            MASS,
            Vec3::Z * (LENGTH / 2.0),
            SymMat3::diagonal(across, across, along),
        )?;
        let model = Model::new(&ModelSpec {
            name: "pendulum".to_owned(),
            base: Base::Fixed(Transform::IDENTITY),
            links: vec![link("stand", RigidInertia::ZERO), link("rod", rod)],
            joints: vec![JointSpec {
                name: "pivot".to_owned(),
                parent: "stand".to_owned(),
                child: "rod".to_owned(),
                origin: Transform::new(Rotation::IDENTITY, Vec3::ZERO),
                kind: JointKind::Revolute {
                    axis: UnitVec3::Y,
                    limits: JointLimits::UNLIMITED,
                },
            }],
        })?;
        let mut world = World::new(Settings::new(TIMESTEP))?;
        world.set_gravity(Vec3::Z * -GRAVITY)?;
        let robot = world.add_robot(model);
        Ok(Self {
            world,
            robot,
            steps: 0,
        })
    }

    /// Radianes desde estar de pie, entre −π y π.
    #[must_use]
    pub fn angle(&self) -> f64 {
        let angle = self.world.robot(self.robot).state().positions[0];
        angle.sin().atan2(angle.cos())
    }

    /// Radianes por segundo.
    #[must_use]
    pub fn speed(&self) -> f64 {
        self.world.robot(self.robot).state().velocities[0]
    }

    fn look(&self, observation: &mut [f32]) {
        let (sin, cos) = self.angle().sin_cos();
        observation[0] = cos as f32;
        observation[1] = sin as f32;
        observation[2] = (self.speed() / USUAL_SPEED) as f32;
    }
}

impl Environment for Pendulum {
    fn observation_size(&self) -> usize {
        3
    }

    fn action_size(&self) -> usize {
        1
    }

    fn longest_episode(&self) -> u32 {
        EPISODE
    }

    fn solved(&self) -> bool {
        self.angle().abs() < 0.1 && self.speed().abs() < 0.5
    }

    fn reset(&mut self, random: &mut Random, observation: &mut [f32]) -> Result<(), WorldError> {
        self.steps = 0;
        self.world.reset();
        let robot = self.world.robot_mut(self.robot);
        robot.state_mut().positions[0] = random.between(-PI, PI);
        robot.state_mut().velocities[0] = random.between(-1.0, 1.0);
        self.look(observation);
        Ok(())
    }

    fn step(
        &mut self,
        action: &[f32],
        _: &mut Random,
        observation: &mut [f32],
    ) -> Result<Outcome, WorldError> {
        let effort = STRENGTH * clip(action[0]);
        self.world.robot_mut(self.robot).efforts_mut()[0] = effort;
        for _ in 0..STEPS_PER_ACTION {
            self.world.step()?;
        }
        self.steps += 1;
        self.look(observation);
        // Uno de pie y quieto, cero colgando. Lo demás solo desempata: mejor sin prisas y sin forzar.
        let height = 0.5 * (1.0 + self.angle().cos());
        let speed = self.speed() / USUAL_SPEED;
        let effort = effort / STRENGTH;
        let reward = height - 0.1 * speed * speed - 0.01 * effort * effort;
        Ok(Outcome {
            reward: reward as f32,
            end: (self.steps >= EPISODE).then_some(End::TimeUp),
        })
    }
}
