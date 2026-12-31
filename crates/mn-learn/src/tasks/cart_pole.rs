use mn_math::{RigidInertia, SymMat3, Transform, UnitVec3, Vec3};
use mn_model::{Base, JointKind, JointLimits, JointSpec, LinkSpec, Model, ModelSpec};
use mn_physics::{RobotId, Settings, World, WorldError};

use super::{GRAVITY, TaskError, clip};
use crate::{End, Environment, Outcome, Random};

const CART: f64 = 1.0;
const POLE: f64 = 0.1;
const LENGTH: f64 = 1.0;
/// Newtons.
const STRENGTH: f64 = 10.0;
const TIMESTEP: f64 = 0.005;
const STEPS_PER_ACTION: u32 = 4;
/// Diez segundos.
const EPISODE: u32 = 500;
/// Metros a cada lado.
const TRACK: f64 = 2.4;
/// Doce grados.
const LEAN: f64 = 0.209;

/// Mantener un palo de pie sobre un carro, empujando solo el carro.
#[derive(Debug, Clone)]
pub struct CartPole {
    world: World,
    robot: RobotId,
    steps: u32,
}

impl CartPole {
    /// # Errors
    ///
    /// No debería: sus medidas son siempre las mismas.
    pub fn new() -> Result<Self, TaskError> {
        let across = POLE * LENGTH * LENGTH / 12.0;
        let link = |name: &str, inertia| LinkSpec {
            name: name.to_owned(),
            inertia,
            colliders: Vec::new(),
        };
        let joint = |name: &str, parent: &str, child: &str, kind| JointSpec {
            name: name.to_owned(),
            parent: parent.to_owned(),
            child: child.to_owned(),
            origin: Transform::IDENTITY,
            kind,
        };
        let pole = RigidInertia::new(
            POLE,
            Vec3::Z * (LENGTH / 2.0),
            SymMat3::diagonal(across, across, 1e-3 * across),
        )?;
        let cart = RigidInertia::new(CART, Vec3::ZERO, SymMat3::diagonal(0.01, 0.01, 0.01))?;
        let model = Model::new(&ModelSpec {
            name: "cart-pole".to_owned(),
            base: Base::Fixed(Transform::IDENTITY),
            links: vec![
                link("track", RigidInertia::ZERO),
                link("cart", cart),
                link("pole", pole),
            ],
            joints: vec![
                joint(
                    "slide",
                    "track",
                    "cart",
                    JointKind::Prismatic {
                        axis: UnitVec3::X,
                        limits: JointLimits::UNLIMITED,
                    },
                ),
                joint(
                    "hinge",
                    "cart",
                    "pole",
                    JointKind::Revolute {
                        axis: UnitVec3::Y,
                        limits: JointLimits::UNLIMITED,
                    },
                ),
            ],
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

    /// Metros desde el centro del carril y radianes desde estar de pie.
    #[must_use]
    pub fn position(&self) -> (f64, f64) {
        let positions = &self.world.robot(self.robot).state().positions;
        (positions[0], positions[1])
    }

    fn look(&self, observation: &mut [f32]) {
        let state = self.world.robot(self.robot).state();
        // Cada uno, partido por lo que suele valer.
        observation[0] = (state.positions[0] / TRACK) as f32;
        observation[1] = (state.positions[1] / LEAN) as f32;
        observation[2] = (state.velocities[0] / 2.0) as f32;
        observation[3] = (state.velocities[1] / 2.0) as f32;
    }
}

impl Environment for CartPole {
    fn observation_size(&self) -> usize {
        4
    }

    fn action_size(&self) -> usize {
        1
    }

    fn longest_episode(&self) -> u32 {
        EPISODE
    }

    fn solved(&self) -> bool {
        let (place, lean) = self.position();
        self.steps >= EPISODE && place.abs() <= TRACK && lean.abs() <= LEAN
    }

    fn reset(&mut self, random: &mut Random, observation: &mut [f32]) -> Result<(), WorldError> {
        self.steps = 0;
        self.world.reset();
        let robot = self.world.robot_mut(self.robot);
        let state = robot.state_mut();
        for number in state.positions.iter_mut().chain(&mut state.velocities) {
            *number = random.between(-0.05, 0.05);
        }
        self.look(observation);
        Ok(())
    }

    fn step(
        &mut self,
        action: &[f32],
        _: &mut Random,
        observation: &mut [f32],
    ) -> Result<Outcome, WorldError> {
        self.world.robot_mut(self.robot).efforts_mut()[0] = STRENGTH * clip(action[0]);
        for _ in 0..STEPS_PER_ACTION {
            self.world.step()?;
        }
        self.steps += 1;
        self.look(observation);
        let (place, lean) = self.position();
        let end = if place.abs() > TRACK || lean.abs() > LEAN {
            Some(End::Failed)
        } else if self.steps >= EPISODE {
            Some(End::TimeUp)
        } else {
            None
        };
        // Un punto por cada paso en pie.
        Ok(Outcome { reward: 1.0, end })
    }
}
