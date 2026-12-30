//! Álgebra espacial para cuerpos articulados.
//!
//! # Convención
//!
//! Este es el único sitio donde se escribe; el porqué está en el ADR 0004. Unidades SI, ejes a
//! derechas y Z hacia arriba.
//!
//! - **Orden:** primero la mitad angular y después la lineal. En una fuerza, primero el momento.
//! - **Marco:** cada vector se escribe con los ejes de un marco y respecto a su origen. La parte
//!   lineal de una velocidad es la del punto del cuerpo que pasa por ese origen, no la del centro de
//!   masas: la de otro punto `p` es `v + ω × p`. Una fuerza `f` aplicada en `p` es `(p × f, f)`.
//! - **Transformaciones:** [`Transform`] es la pose del hijo en el padre, con rotación `R` y
//!   traslación `t`. Del hijo al padre:
//!   - punto: `p' = R p + t`
//!   - movimiento: `ω' = R ω`, `v' = R v + t × ω'`
//!   - fuerza: `f' = R f`, `n' = R n + t × f'`
//! - **Potencia:** `ω · n + v · f`, el único producto entre un movimiento y una fuerza. No depende
//!   del marco.
//! - **Productos vectoriales:** `m₁ × m₂ = (ω₁ × ω₂, ω₁ × v₂ + v₁ × ω₂)` y
//!   `m ×* f = (ω × n + v × f, ω × f)`. Dan cómo cambia un vector que viaja pegado a un cuerpo.
//! - **Aceleraciones:** espaciales, la derivada de la velocidad espacial. La que mediría un
//!   acelerómetro en el origen, sin contar la gravedad, es `a + ω × v`.

mod articulated;
mod error;
mod inertia;
mod matrix;
mod rotation;
mod spatial;
mod transform;
mod vector;

pub use articulated::ArticulatedInertia;
pub use error::MathError;
pub use inertia::RigidInertia;
pub use matrix::{Mat3, SymMat3};
pub use rotation::{Rotation, UnitQuat};
pub use spatial::{ForceVec, MotionVec};
pub use transform::Transform;
pub use vector::{UnitVec3, Vec3};
