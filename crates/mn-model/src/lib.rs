//! El robot como árbol de eslabones rígidos.
//!
//! Se describe con un [`ModelSpec`], por nombres y en cualquier orden, y [`Model::new`] lo comprueba.
//! Quien recibe un [`Model`] ya sabe que es un árbol y que su matriz de masas se puede invertir en
//! cualquier postura. El porqué está en el ADR 0005.
//!
//! [`read_urdf`] saca la descripción de un fichero URDF.
//!
//! El marco de un eslabón es el de la articulación que lo une a su padre, como en URDF: el eje pasa
//! por su origen. Las convenciones de vectores y transformaciones son las de `mn-math`.

mod error;
mod joint;
mod model;
mod shape;
mod spec;
mod urdf;

pub use error::ModelError;
pub use joint::{JointKind, JointLimits};
pub use model::{Joint, Link, LinkId, Model};
pub use shape::{Collider, Plane, Shape};
pub use spec::{Base, JointSpec, LinkSpec, ModelSpec};
pub use urdf::{Change, Drive, Note, Servo, Urdf, UrdfError, UrdfOptions, read_urdf};
