//! Lo que se le pide a un robot.

mod cart_pole;
mod pendulum;

pub use cart_pole::CartPole;
pub use pendulum::Pendulum;

use mn_model::ModelError;
use mn_physics::WorldError;
use thiserror::Error;

/// Por qué no se puede montar una tarea.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum TaskError {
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
