use std::ops::{Add, Mul, Neg, Sub};

use crate::MathError;

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    pub const ZERO: Self = Self::new(0.0, 0.0, 0.0);
    pub const X: Self = Self::new(1.0, 0.0, 0.0);
    pub const Y: Self = Self::new(0.0, 1.0, 0.0);
    pub const Z: Self = Self::new(0.0, 0.0, 1.0);

    #[must_use]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[must_use]
    pub fn dot(self, other: Self) -> f64 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    #[must_use]
    pub fn cross(self, other: Self) -> Self {
        Self::new(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )
    }

    #[must_use]
    pub fn norm_squared(self) -> f64 {
        self.dot(self)
    }

    #[must_use]
    pub fn norm(self) -> f64 {
        self.norm_squared().sqrt()
    }

    #[must_use]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }
}

impl Add for Vec3 {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self::new(self.x + other.x, self.y + other.y, self.z + other.z)
    }
}

impl Sub for Vec3 {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        Self::new(self.x - other.x, self.y - other.y, self.z - other.z)
    }
}

impl Neg for Vec3 {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

impl Mul<f64> for Vec3 {
    type Output = Self;
    fn mul(self, factor: f64) -> Self {
        Self::new(self.x * factor, self.y * factor, self.z * factor)
    }
}

/// Dirección de longitud uno, como el eje de una articulación.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UnitVec3(Vec3);

impl UnitVec3 {
    pub const X: Self = Self(Vec3::X);
    pub const Y: Self = Self(Vec3::Y);
    pub const Z: Self = Self(Vec3::Z);

    /// Normaliza `direction`.
    ///
    /// # Errors
    ///
    /// [`MathError::InvalidDirection`] si es cero o no es finita.
    pub fn new(direction: Vec3) -> Result<Self, MathError> {
        let largest = direction
            .x
            .abs()
            .max(direction.y.abs())
            .max(direction.z.abs());
        if !direction.is_finite() || largest == 0.0 {
            return Err(MathError::InvalidDirection);
        }
        // Dividir antes por el mayor evita que el cuadrado se desborde o se quede en cero. Se divide
        // en vez de multiplicar por el inverso porque el de un número diminuto es infinito.
        let scaled = Vec3::new(
            direction.x / largest,
            direction.y / largest,
            direction.z / largest,
        );
        Ok(Self(scaled * scaled.norm().recip()))
    }

    #[must_use]
    pub const fn get(self) -> Vec3 {
        self.0
    }
}

impl Neg for UnitVec3 {
    type Output = Self;
    fn neg(self) -> Self {
        Self(-self.0)
    }
}
