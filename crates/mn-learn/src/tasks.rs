//! Lo que se le pide a un robot.

mod actor;
mod cart_pole;
mod exhibit;
mod hop;
mod pendulum;
mod pick;
mod reach;
mod walk;

pub use actor::{Actor, Hit, Variety};
pub use cart_pole::CartPole;
pub use exhibit::{Exhibit, SECONDS_PER_ACTION, STEPS_PER_ACTION, TIMESTEP};
pub use hop::Hop;
pub use pendulum::Pendulum;
pub use pick::{Pick, Start};
pub use reach::Reach;
pub use walk::{Order, Walk};

use mn_model::{ModelError, UrdfError};
use mn_physics::WorldError;
use thiserror::Error;

/// Por qué no se puede montar una tarea.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum TaskError {
    #[error(transparent)]
    Urdf(#[from] UrdfError),
    #[error("the robot has no link called \"{0}\"")]
    NoSuchLink(String),
    #[error("the robot has no moving joint called \"{0}\"")]
    NoSuchJoint(String),
    #[error("robots cannot vary {0} times as much as usual")]
    TooVaried(f64),
    #[error(transparent)]
    Model(#[from] ModelError),
    #[error(transparent)]
    World(#[from] WorldError),
    #[error(transparent)]
    Inertia(#[from] mn_math::MathError),
}

/// Metros por segundo al cuadrado.
const GRAVITY: f64 = 9.81;

/// Lo que pide la red, dentro de lo que se puede. Un número que no lo es pasa tal cual, y lo caza la
/// física.
fn clip(action: f32) -> f64 {
    f64::from(action).clamp(-1.0, 1.0)
}
