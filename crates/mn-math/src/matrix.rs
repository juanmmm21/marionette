use std::ops::{Add, Mul, Sub};

use crate::Vec3;

/// Matriz de 3×3 guardada por filas.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mat3 {
    pub rows: [Vec3; 3],
}

impl Mat3 {
    pub const IDENTITY: Self = Self::from_rows(Vec3::X, Vec3::Y, Vec3::Z);

    #[must_use]
    pub const fn from_rows(first: Vec3, second: Vec3, third: Vec3) -> Self {
        Self {
            rows: [first, second, third],
        }
    }

    /// La matriz que hace `vector × `.
    #[must_use]
    pub const fn cross_product(vector: Vec3) -> Self {
        let Vec3 { x, y, z } = vector;
        Self::from_rows(
            Vec3::new(0.0, -z, y),
            Vec3::new(z, 0.0, -x),
            Vec3::new(-y, x, 0.0),
        )
    }

    /// `(self + selfᵀ) / 2`.
    #[must_use]
    pub fn symmetric_part(self) -> SymMat3 {
        let [a, b, c] = self.rows;
        SymMat3 {
            xx: a.x,
            yy: b.y,
            zz: c.z,
            xy: 0.5 * (a.y + b.x),
            xz: 0.5 * (a.z + c.x),
            yz: 0.5 * (b.z + c.y),
        }
    }

    #[must_use]
    pub fn transpose(self) -> Self {
        let [a, b, c] = self.rows;
        Self::from_rows(
            Vec3::new(a.x, b.x, c.x),
            Vec3::new(a.y, b.y, c.y),
            Vec3::new(a.z, b.z, c.z),
        )
    }

    /// `selfᵀ * vector`, sin construir la traspuesta.
    #[must_use]
    pub fn transpose_mul(self, vector: Vec3) -> Vec3 {
        let [a, b, c] = self.rows;
        a * vector.x + b * vector.y + c * vector.z
    }
}

impl Add for Mat3 {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        let ([a, b, c], [d, e, f]) = (self.rows, other.rows);
        Self::from_rows(a + d, b + e, c + f)
    }
}

impl Mul<Vec3> for Mat3 {
    type Output = Vec3;
    fn mul(self, vector: Vec3) -> Vec3 {
        let [a, b, c] = self.rows;
        Vec3::new(a.dot(vector), b.dot(vector), c.dot(vector))
    }
}

impl Mul for Mat3 {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        Self {
            rows: self.rows.map(|row| other.transpose_mul(row)),
        }
    }
}

/// Matriz simétrica de 3×3. Con seis números no puede dejar de serlo por redondeo.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SymMat3 {
    pub xx: f64,
    pub yy: f64,
    pub zz: f64,
    pub xy: f64,
    pub xz: f64,
    pub yz: f64,
}

impl SymMat3 {
    pub const ZERO: Self = Self::diagonal(0.0, 0.0, 0.0);

    #[must_use]
    pub const fn diagonal(xx: f64, yy: f64, zz: f64) -> Self {
        Self {
            xx,
            yy,
            zz,
            xy: 0.0,
            xz: 0.0,
            yz: 0.0,
        }
    }

    /// `(a · b) 1 − (a bᵀ + b aᵀ) / 2`. Con `a = b = p` es la inercia de un kilo situado en `p`.
    #[must_use]
    pub(crate) fn offset_inertia(a: Vec3, b: Vec3) -> Self {
        Self {
            xx: a.y * b.y + a.z * b.z,
            yy: a.x * b.x + a.z * b.z,
            zz: a.x * b.x + a.y * b.y,
            xy: -0.5 * (a.x * b.y + a.y * b.x),
            xz: -0.5 * (a.x * b.z + a.z * b.x),
            yz: -0.5 * (a.y * b.z + a.z * b.y),
        }
    }

    #[must_use]
    pub fn trace(self) -> f64 {
        self.xx + self.yy + self.zz
    }

    #[must_use]
    pub fn determinant(self) -> f64 {
        self.xx * (self.yy * self.zz - self.yz * self.yz)
            - self.xy * (self.xy * self.zz - self.yz * self.xz)
            + self.xz * (self.xy * self.yz - self.yy * self.xz)
    }

    #[must_use]
    pub fn is_finite(self) -> bool {
        [self.xx, self.yy, self.zz, self.xy, self.xz, self.yz]
            .into_iter()
            .all(f64::is_finite)
    }

    #[must_use]
    pub const fn to_mat3(self) -> Mat3 {
        Mat3::from_rows(
            Vec3::new(self.xx, self.xy, self.xz),
            Vec3::new(self.xy, self.yy, self.yz),
            Vec3::new(self.xz, self.yz, self.zz),
        )
    }

    /// `basis * self * basisᵀ`.
    #[must_use]
    pub fn congruence(self, basis: Mat3) -> Self {
        let [a, b, c] = basis.rows;
        let (sa, sb, sc) = (self * a, self * b, self * c);
        Self {
            xx: a.dot(sa),
            yy: b.dot(sb),
            zz: c.dot(sc),
            xy: a.dot(sb),
            xz: a.dot(sc),
            yz: b.dot(sc),
        }
    }
}

impl Add for SymMat3 {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self {
            xx: self.xx + other.xx,
            yy: self.yy + other.yy,
            zz: self.zz + other.zz,
            xy: self.xy + other.xy,
            xz: self.xz + other.xz,
            yz: self.yz + other.yz,
        }
    }
}

impl Sub for SymMat3 {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        self + other * -1.0
    }
}

impl Mul<f64> for SymMat3 {
    type Output = Self;
    fn mul(self, factor: f64) -> Self {
        Self {
            xx: self.xx * factor,
            yy: self.yy * factor,
            zz: self.zz * factor,
            xy: self.xy * factor,
            xz: self.xz * factor,
            yz: self.yz * factor,
        }
    }
}

impl Mul<Vec3> for SymMat3 {
    type Output = Vec3;
    fn mul(self, vector: Vec3) -> Vec3 {
        self.to_mat3() * vector
    }
}
