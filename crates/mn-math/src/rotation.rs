use std::ops::Mul;

use crate::{Mat3, MathError, UnitVec3, Vec3};

/// Rotación lista para transformar vectores: `padre = rotación * hijo`.
///
/// Solo se construye desde datos que ya son una rotación, así que su inversa es su traspuesta. Cada
/// producto añade algo de redondeo: lo que gira paso a paso se guarda como [`UnitQuat`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rotation(Mat3);

impl Rotation {
    pub const IDENTITY: Self = Self(Mat3::IDENTITY);

    /// Giro de `angle` radianes alrededor de `axis`, con la regla de la mano derecha.
    #[must_use]
    pub fn from_axis_angle(axis: UnitVec3, angle: f64) -> Self {
        let Vec3 { x, y, z } = axis.get();
        let (sin, cos) = angle.sin_cos();
        let k = 1.0 - cos;
        Self(Mat3::from_rows(
            Vec3::new(cos + k * x * x, k * x * y - sin * z, k * x * z + sin * y),
            Vec3::new(k * x * y + sin * z, cos + k * y * y, k * y * z - sin * x),
            Vec3::new(k * x * z - sin * y, k * y * z + sin * x, cos + k * z * z),
        ))
    }

    #[must_use]
    pub const fn matrix(self) -> Mat3 {
        self.0
    }

    /// Solo deja de serlo si el ángulo con que se hizo no lo era.
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.0.rows.into_iter().all(Vec3::is_finite)
    }

    #[must_use]
    pub fn inverse(self) -> Self {
        Self(self.0.transpose())
    }

    /// Lo mismo que `self.inverse() * vector`, sin construir la inversa.
    #[must_use]
    pub fn inverse_mul(self, vector: Vec3) -> Vec3 {
        self.0.transpose_mul(vector)
    }
}

impl Mul for Rotation {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        Self(self.0 * other.0)
    }
}

impl Mul<Vec3> for Rotation {
    type Output = Vec3;
    fn mul(self, vector: Vec3) -> Vec3 {
        self.0 * vector
    }
}

/// Orientación que se puede integrar millones de pasos sin dejar de ser una rotación.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UnitQuat {
    w: f64,
    v: Vec3,
}

impl UnitQuat {
    pub const IDENTITY: Self = Self {
        w: 1.0,
        v: Vec3::ZERO,
    };

    /// Normaliza el cuaternión `w + x i + y j + z k`.
    ///
    /// # Errors
    ///
    /// [`MathError::InvalidQuaternion`] si es cero o no es finito.
    pub fn new(w: f64, x: f64, y: f64, z: f64) -> Result<Self, MathError> {
        let v = Vec3::new(x, y, z);
        let largest = w.abs().max(x.abs()).max(y.abs()).max(z.abs());
        if !w.is_finite() || !v.is_finite() || largest == 0.0 {
            return Err(MathError::InvalidQuaternion);
        }
        // Como en `UnitVec3`: sin esto el cuadrado se desborda o se queda en cero.
        Ok(Self {
            w: w / largest,
            v: Vec3::new(x / largest, y / largest, z / largest),
        }
        .normalized())
    }

    /// Giro alrededor de `rotation`, de tantos radianes como mide. Es lo que se gira en un paso a
    /// velocidad angular constante: `UnitQuat::from_rotation_vector(omega * dt)`.
    #[must_use]
    pub fn from_rotation_vector(rotation: Vec3) -> Self {
        let half = 0.5 * rotation.norm();
        // Cerca de cero, sin(x)/x acaba en 0/0. El primer término que falta, x⁴/120, queda por
        // debajo del redondeo con x < 1e-4.
        let sinc = if half < 1e-4 {
            1.0 - half * half / 6.0
        } else {
            half.sin() / half
        };
        Self {
            w: half.cos(),
            v: rotation * (0.5 * sinc),
        }
        .normalized()
    }

    /// Componentes `[w, x, y, z]`.
    #[must_use]
    pub const fn components(self) -> [f64; 4] {
        [self.w, self.v.x, self.v.y, self.v.z]
    }

    #[must_use]
    pub fn inverse(self) -> Self {
        Self {
            w: self.w,
            v: -self.v,
        }
    }

    #[must_use]
    pub fn to_rotation(self) -> Rotation {
        let (w, Vec3 { x, y, z }) = (self.w, self.v);
        Rotation(Mat3::from_rows(
            Vec3::new(
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - w * z),
                2.0 * (x * z + w * y),
            ),
            Vec3::new(
                2.0 * (x * y + w * z),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - w * x),
            ),
            Vec3::new(
                2.0 * (x * z - w * y),
                2.0 * (y * z + w * x),
                1.0 - 2.0 * (x * x + y * y),
            ),
        ))
    }

    fn normalized(self) -> Self {
        let scale = (self.w * self.w + self.v.norm_squared()).sqrt().recip();
        Self {
            w: self.w * scale,
            v: self.v * scale,
        }
    }
}

impl Mul for UnitQuat {
    type Output = Self;
    /// Como con las matrices, primero gira `other`. Normaliza siempre: el redondeo no se acumula.
    fn mul(self, other: Self) -> Self {
        Self {
            w: self.w * other.w - self.v.dot(other.v),
            v: other.v * self.w + self.v * other.w + self.v.cross(other.v),
        }
        .normalized()
    }
}
