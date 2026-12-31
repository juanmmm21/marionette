use mn_math::{RigidInertia, Transform};

use crate::{Collider, JointKind};

/// Descripción de un robot sin comprobar. Los eslabones y las articulaciones van en cualquier orden;
/// la base es el único eslabón que no es hijo de nadie.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelSpec {
    pub name: String,
    pub base: Base,
    pub links: Vec<LinkSpec>,
    pub joints: Vec<JointSpec>,
}

/// Cómo está sujeto al mundo el primer eslabón.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Base {
    /// Atornillado al mundo con esta pose.
    Fixed(Transform),
    /// Suelto. Su pose cambia, así que es parte del estado y no del robot.
    Floating,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LinkSpec {
    pub name: String,
    /// En el marco del eslabón. [`RigidInertia::ZERO`] vale si algo con masa va fijo a él, o si no se
    /// mueve.
    pub inertia: RigidInertia,
    /// Con lo que choca. Puede no tener nada.
    pub colliders: Vec<Collider>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct JointSpec {
    pub name: String,
    pub parent: String,
    pub child: String,
    /// Pose del hijo en el padre con la articulación en cero.
    pub origin: Transform,
    pub kind: JointKind,
}
