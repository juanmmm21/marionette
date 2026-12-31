//! Robots que aprenden a moverse probando. Los entornos, en `f64` y con la física de verdad; lo que ve y
//! hace la red, en `f32` (ADR 0002 y 0015).

mod adam;
mod environment;
mod fleet;
mod network;
mod random;
pub mod tasks;

pub use adam::{Adam, clip_norm};
pub use environment::{End, Environment, Outcome};
pub use fleet::{Episode, Fleet, FleetError};
pub use network::{Network, NetworkError, Real, Tape};
pub use random::Random;
