use std::ops::{Add, AddAssign, Mul};

use crate::{ForceVec, Mat3, MotionVec, RigidInertia, SymMat3, Transform, Vec3};

/// Inercia que ofrece un cuerpo del que cuelgan otros por articulaciones que ceden.
///
/// A diferencia de [`RigidInertia`], la masa aparente cambia con la dirección en que se empuja, así
/// que hace falta la matriz simétrica de 6×6 entera: `n = A ω + B v`, `f = Bᵀ ω + M v`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArticulatedInertia {
    rotational: SymMat3,
    coupling: Mat3,
    mass: SymMat3,
}

impl ArticulatedInertia {
    /// Lo que queda al dejar libre una articulación. `force` es la que mueve el cuerpo a uno por
    /// segundo al cuadrado a lo largo de su eje, y `pivot` lo que esa fuerza empuja en el eje.
    #[must_use]
    pub fn released(self, force: ForceVec, pivot: f64) -> Self {
        let scaled = force * pivot.recip();
        Self {
            rotational: self.rotational - symmetric_outer(force.angular, scaled.angular),
            coupling: self.coupling + outer(-force.angular, scaled.linear),
            mass: self.mass - symmetric_outer(force.linear, scaled.linear),
        }
    }

    /// La misma inercia en el marco del padre, con `pose` la del hijo en él.
    #[must_use]
    pub fn to_parent(self, pose: Transform) -> Self {
        let basis = pose.rotation.matrix();
        let shift = Mat3::cross_product(pose.translation);
        let mass = self.mass.congruence(basis);
        let rotated = basis * self.coupling * basis.transpose();
        let coupling = rotated + shift * mass.to_mat3();
        // Es T Bᵀ + B Tᵀ + T M Tᵀ, con T el producto vectorial por la traslación.
        let steiner = shift * (rotated + coupling).transpose();
        Self {
            rotational: self.rotational.congruence(basis) + steiner.symmetric_part(),
            coupling,
            mass,
        }
    }

    /// Por filas, con la mitad angular primero.
    #[must_use]
    pub fn to_rows(self) -> [[f64; 6]; 6] {
        let top = self.rotational.to_mat3().rows;
        let coupling = self.coupling.rows;
        let coupling_transposed = self.coupling.transpose().rows;
        let bottom = self.mass.to_mat3().rows;
        std::array::from_fn(|row| {
            let (left, right) = if row < 3 {
                (top[row], coupling[row])
            } else {
                (coupling_transposed[row - 3], bottom[row - 3])
            };
            [left.x, left.y, left.z, right.x, right.y, right.z]
        })
    }

    /// El movimiento que `force` produce, o nada si la matriz no es definida positiva.
    #[must_use]
    pub fn solve(self, force: ForceVec) -> Option<MotionVec> {
        // L D Lᵀ: la diagonal guarda D y debajo queda L, que tiene unos en la suya.
        let mut factor = self.to_rows();
        let ForceVec { angular, linear } = force;
        let mut x = [
            angular.x, angular.y, angular.z, linear.x, linear.y, linear.z,
        ];
        for column in 0..6 {
            let pivot = factor[column][column];
            if !(pivot.is_finite() && pivot > 0.0) {
                return None;
            }
            for row in column + 1..6 {
                let scale = factor[row][column] / pivot;
                for other in column + 1..=row {
                    // Aún sin dividir: la columna se divide al acabar con ella.
                    factor[row][other] -= scale * factor[other][column];
                }
                x[row] -= scale * x[column];
            }
            for lower in factor.iter_mut().skip(column + 1) {
                lower[column] /= pivot;
            }
        }
        for row in (0..6).rev() {
            x[row] /= factor[row][row];
            for below in row + 1..6 {
                x[row] -= factor[below][row] * x[below];
            }
        }
        Some(MotionVec::new(
            Vec3::new(x[0], x[1], x[2]),
            Vec3::new(x[3], x[4], x[5]),
        ))
    }
}

/// `a bᵀ`.
fn outer(a: Vec3, b: Vec3) -> Mat3 {
    Mat3::from_rows(b * a.x, b * a.y, b * a.z)
}

/// `a bᵀ` cuando `a` y `b` son paralelos, que es simétrica.
fn symmetric_outer(a: Vec3, b: Vec3) -> SymMat3 {
    outer(a, b).symmetric_part()
}

impl From<RigidInertia> for ArticulatedInertia {
    fn from(body: RigidInertia) -> Self {
        let mass = body.mass();
        Self {
            rotational: body.rotational(),
            coupling: Mat3::cross_product(body.first_moment()),
            mass: SymMat3::diagonal(mass, mass, mass),
        }
    }
}

impl Add for ArticulatedInertia {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self {
            rotational: self.rotational + other.rotational,
            coupling: self.coupling + other.coupling,
            mass: self.mass + other.mass,
        }
    }
}

impl AddAssign for ArticulatedInertia {
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

impl Mul<MotionVec> for ArticulatedInertia {
    type Output = ForceVec;
    fn mul(self, motion: MotionVec) -> ForceVec {
        ForceVec::new(
            self.rotational * motion.angular + self.coupling * motion.linear,
            self.coupling.transpose_mul(motion.angular) + self.mass * motion.linear,
        )
    }
}
