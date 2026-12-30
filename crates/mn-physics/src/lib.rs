//! Cómo se mueve un robot con las fuerzas que recibe.
//!
//! [`Dynamics`] reúne los tres algoritmos de Featherstone sobre un robot:
//!
//! - [`forward`](Dynamics::forward): de esfuerzos a aceleraciones (ABA).
//! - [`inverse`](Dynamics::inverse): de aceleraciones a esfuerzos (RNEA).
//! - [`mass_matrix`](Dynamics::mass_matrix): la matriz de masas (CRBA).
//!
//! Todo va con las convenciones de `mn-math`. Qué significan la base, la gravedad y las fuerzas de
//! fuera está en el ADR 0006.

mod dynamics;
mod error;
mod mass_matrix;
mod quantities;

pub use dynamics::Dynamics;
pub use error::DynamicsError;
pub use mass_matrix::MassMatrix;
pub use quantities::{Acceleration, Efforts, FloatingBase, Loads, State};
