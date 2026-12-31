//! Cómo se mueve un robot con las fuerzas que recibe.
//!
//! [`Dynamics`] reúne los tres algoritmos de Featherstone sobre un robot:
//!
//! - [`forward`](Dynamics::forward): de esfuerzos a aceleraciones (ABA).
//! - [`inverse`](Dynamics::inverse): de aceleraciones a esfuerzos (RNEA).
//! - [`mass_matrix`](Dynamics::mass_matrix): la matriz de masas (CRBA).
//!
//! [`World`] avanza en el tiempo a pasos iguales (ADR 0007), con lo que frena y mueve a cada
//! articulación (ADR 0008) y los contactos entre todo lo que hay (ADR 0010).
//!
//! [`collide`] y [`collide_plane`] dicen dónde se tocan dos formas (ADR 0009).
//!
//! Todo va con las convenciones de `mn-math`. Qué significan la base, la gravedad y las fuerzas de
//! fuera está en el ADR 0006.

mod collision;
mod contact;
mod dynamics;
mod error;
mod factor;
mod joint;
mod mass_matrix;
mod quantities;
mod robot;
mod world;

pub use collision::{Contact, Manifold, collide, collide_plane};
pub use dynamics::Dynamics;
pub use error::{DynamicsError, WorldError};
pub use joint::{Command, JointPhysics, Motor};
pub use mass_matrix::MassMatrix;
pub use quantities::{Acceleration, Efforts, Energy, FloatingBase, Loads, State};
pub use robot::{Pull, Robot};
pub use world::{ContactForce, PlaneId, RobotId, Settings, Side, World};
