use mn_math::{MotionVec, Rotation, Transform, UnitVec3, Vec3};

/// Recorrido de una articulación, en radianes o metros. Un lado sin tope es infinito.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JointLimits {
    pub lower: f64,
    pub upper: f64,
}

impl JointLimits {
    pub const UNLIMITED: Self = Self::new(f64::NEG_INFINITY, f64::INFINITY);

    #[must_use]
    pub const fn new(lower: f64, upper: f64) -> Self {
        Self { lower, upper }
    }
}

/// Cómo se mueve un eslabón respecto a su padre. El eje es el mismo visto desde los dos lados de la
/// articulación, porque moverla no lo cambia.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum JointKind {
    Fixed,
    Revolute { axis: UnitVec3, limits: JointLimits },
    Prismatic { axis: UnitVec3, limits: JointLimits },
}

impl JointKind {
    #[must_use]
    pub const fn limits(self) -> Option<JointLimits> {
        match self {
            Self::Fixed => None,
            Self::Revolute { limits, .. } | Self::Prismatic { limits, .. } => Some(limits),
        }
    }

    /// Velocidad del hijo respecto al padre cuando la articulación va a uno por segundo, en el marco
    /// del hijo. No depende de la posición. Es cero en una articulación fija.
    #[must_use]
    pub const fn motion(self) -> MotionVec {
        match self {
            Self::Fixed => MotionVec::ZERO,
            Self::Revolute { axis, .. } => MotionVec::new(axis.get(), Vec3::ZERO),
            Self::Prismatic { axis, .. } => MotionVec::new(Vec3::ZERO, axis.get()),
        }
    }

    /// Cuánto se ha movido el hijo desde la posición cero. Una articulación fija no mira `position`.
    #[must_use]
    pub fn displacement(self, position: f64) -> Transform {
        match self {
            Self::Fixed => Transform::IDENTITY,
            Self::Revolute { axis, .. } => {
                Transform::new(Rotation::from_axis_angle(axis, position), Vec3::ZERO)
            }
            Self::Prismatic { axis, .. } => {
                Transform::new(Rotation::IDENTITY, axis.get() * position)
            }
        }
    }
}
