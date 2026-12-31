//! Robots que aprenden a moverse probando. Los entornos, en `f64` y con la física de verdad; lo que ve y
//! hace la red, en `f32` (ADR 0002 y 0015).

mod adam;
mod advantage;
mod environment;
mod fleet;
mod level;
mod network;
mod normalizer;
mod policy;
mod ppo;
mod random;
pub mod tasks;

pub use adam::{Adam, clip_norm};
pub use advantage::{Advantages, Moment};
pub use environment::{Audit, End, Environment, Outcome};
pub use fleet::{Episode, Fleet, FleetError};
pub use level::{Level, LevelError, pack, unpack};
pub use network::{Network, NetworkError, Real, Tape};
pub use normalizer::Normalizer;
pub use policy::{Policy, Sample, Trial, evaluate};
pub use ppo::{Checkpoint, Config, Report, Spent, TrainError, Trainer};
pub use random::Random;
