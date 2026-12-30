use thiserror::Error;

/// Datos que no describen nada físico. Quien construye el robot añade de qué eslabón se trata.
#[derive(Debug, Clone, Copy, PartialEq, Error)]
pub enum MathError {
    #[error("a direction needs a finite, non-zero vector")]
    InvalidDirection,
    #[error("an orientation needs a finite, non-zero quaternion")]
    InvalidQuaternion,
    #[error("mass must be positive and finite, got {0}")]
    InvalidMass(f64),
    #[error("the centre of mass is not finite, or too far away for its inertia to be")]
    InvalidCenterOfMass,
    #[error("the rotational inertia is not finite")]
    NonFiniteInertia,
    #[error(
        "no body has this rotational inertia: each principal moment must be at most the sum of the other two"
    )]
    ImpossibleInertia,
}
