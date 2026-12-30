use std::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};

use crate::Vec3;

/// Movimiento espacial: una velocidad, una aceleración o el eje de una articulación.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MotionVec {
    pub angular: Vec3,
    pub linear: Vec3,
}

/// Fuerza espacial: un momento con una fuerza, o una cantidad de movimiento.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ForceVec {
    pub angular: Vec3,
    pub linear: Vec3,
}

macro_rules! impl_linear_space {
    ($vector:ident) => {
        impl $vector {
            pub const ZERO: Self = Self::new(Vec3::ZERO, Vec3::ZERO);

            #[must_use]
            pub const fn new(angular: Vec3, linear: Vec3) -> Self {
                Self { angular, linear }
            }

            #[must_use]
            pub fn is_finite(self) -> bool {
                self.angular.is_finite() && self.linear.is_finite()
            }
        }

        impl Add for $vector {
            type Output = Self;
            fn add(self, other: Self) -> Self {
                Self::new(self.angular + other.angular, self.linear + other.linear)
            }
        }

        impl Sub for $vector {
            type Output = Self;
            fn sub(self, other: Self) -> Self {
                Self::new(self.angular - other.angular, self.linear - other.linear)
            }
        }

        impl Neg for $vector {
            type Output = Self;
            fn neg(self) -> Self {
                Self::new(-self.angular, -self.linear)
            }
        }

        impl Mul<f64> for $vector {
            type Output = Self;
            fn mul(self, factor: f64) -> Self {
                Self::new(self.angular * factor, self.linear * factor)
            }
        }

        impl AddAssign for $vector {
            fn add_assign(&mut self, other: Self) {
                *self = *self + other;
            }
        }

        impl SubAssign for $vector {
            fn sub_assign(&mut self, other: Self) {
                *self = *self - other;
            }
        }
    };
}

impl_linear_space!(MotionVec);
impl_linear_space!(ForceVec);

impl MotionVec {
    /// Potencia de `force` sobre un cuerpo que se mueve así.
    #[must_use]
    pub fn dot(self, force: ForceVec) -> f64 {
        self.angular.dot(force.angular) + self.linear.dot(force.linear)
    }

    /// Cómo cambia `other` por viajar pegado a un cuerpo que se mueve así.
    #[must_use]
    pub fn cross_motion(self, other: Self) -> Self {
        Self::new(
            self.angular.cross(other.angular),
            self.angular.cross(other.linear) + self.linear.cross(other.angular),
        )
    }

    /// Como [`cross_motion`](Self::cross_motion), para una fuerza.
    #[must_use]
    pub fn cross_force(self, force: ForceVec) -> ForceVec {
        ForceVec::new(
            self.angular.cross(force.angular) + self.linear.cross(force.linear),
            self.angular.cross(force.linear),
        )
    }

    /// Velocidad del punto del cuerpo que está en `point`.
    #[must_use]
    pub fn velocity_at(self, point: Vec3) -> Vec3 {
        self.linear + self.angular.cross(point)
    }
}

impl ForceVec {
    /// Una fuerza corriente aplicada en `point`.
    #[must_use]
    pub fn at_point(force: Vec3, point: Vec3) -> Self {
        Self::new(point.cross(force), force)
    }
}
