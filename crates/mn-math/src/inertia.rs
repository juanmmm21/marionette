use std::ops::{Add, AddAssign, Mul};

use crate::{ForceVec, MathError, MotionVec, Rotation, SymMat3, Vec3};

/// Inercia de un sólido rígido respecto al origen de su marco. Multiplicada por una velocidad da la
/// cantidad de movimiento.
///
/// Guarda la masa por el centro de masas en vez del centro: así sumar cuerpos es sumar números, y el
/// cero, que no tiene centro de masas, sirve para empezar una suma.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RigidInertia {
    mass: f64,
    first_moment: Vec3,
    rotational: SymMat3,
}

impl RigidInertia {
    pub const ZERO: Self = Self {
        mass: 0.0,
        first_moment: Vec3::ZERO,
        rotational: SymMat3::ZERO,
    };

    /// `inertia_at_center` es respecto al centro de masas y con los ejes del marco, como en URDF.
    /// Vale cero para una masa puntual.
    ///
    /// # Errors
    ///
    /// Si algún dato no es finito, la masa no es positiva o ningún cuerpo puede tener esa inercia.
    pub fn new(
        mass: f64,
        center_of_mass: Vec3,
        inertia_at_center: SymMat3,
    ) -> Result<Self, MathError> {
        if !(mass.is_finite() && mass > 0.0) {
            return Err(MathError::InvalidMass(mass));
        }
        if !(inertia_at_center.is_finite() && inertia_at_center.trace().is_finite()) {
            return Err(MathError::NonFiniteInertia);
        }
        if !is_physical(inertia_at_center) {
            return Err(MathError::ImpossibleInertia);
        }
        let inertia = Self {
            mass,
            first_moment: center_of_mass * mass,
            rotational: inertia_at_center
                + SymMat3::offset_inertia(center_of_mass, center_of_mass) * mass,
        };
        if !(inertia.first_moment.is_finite() && inertia.rotational.is_finite()) {
            return Err(MathError::InvalidCenterOfMass);
        }
        Ok(inertia)
    }

    #[must_use]
    pub const fn mass(self) -> f64 {
        self.mass
    }

    /// Masa por centro de masas.
    #[must_use]
    pub const fn first_moment(self) -> Vec3 {
        self.first_moment
    }

    /// Respecto al origen del marco, no al centro de masas.
    #[must_use]
    pub const fn rotational(self) -> SymMat3 {
        self.rotational
    }

    #[must_use]
    pub fn kinetic_energy(self, velocity: MotionVec) -> f64 {
        0.5 * velocity.dot(self * velocity)
    }

    /// La misma inercia en un marco donde el actual está girado `rotation` y puesto en `translation`.
    pub(crate) fn moved(self, rotation: Rotation, translation: Vec3) -> Self {
        let first_moment = rotation * self.first_moment;
        // Steiner sin pasar por el centro de masas, para no dividir por una masa que puede ser cero.
        let shift = SymMat3::offset_inertia(translation, first_moment) * 2.0
            + SymMat3::offset_inertia(translation, translation) * self.mass;
        Self {
            mass: self.mass,
            first_moment: first_moment + translation * self.mass,
            rotational: self.rotational.congruence(rotation.matrix()) + shift,
        }
    }
}

/// Que cada momento principal no pase de la suma de los otros dos equivale a que `tr(I)/2 · 1 − I`,
/// que reparte la masa por ejes, no tenga valores propios negativos. Se mira por sus menores
/// principales, que no obligan a calcular los momentos.
fn is_physical(inertia: SymMat3) -> bool {
    // Una varilla fina o una placa están justo en el límite, y girarlas ya mete redondeos de 1e-16.
    // Cuatro cifras de margen bastan, y una inercia pasada por 1e-12 no cambia ningún movimiento.
    const ROUNDING: f64 = 1e-12;

    let trace = inertia.trace();
    if inertia == SymMat3::ZERO {
        return true;
    }
    if trace <= 0.0 {
        return false;
    }
    // Se divide por la traza para que el margen sea relativo y nada se desborde.
    let unit = SymMat3 {
        xx: inertia.xx / trace,
        yy: inertia.yy / trace,
        zz: inertia.zz / trace,
        xy: inertia.xy / trace,
        xz: inertia.xz / trace,
        yz: inertia.yz / trace,
    };
    let spread = SymMat3::diagonal(0.5, 0.5, 0.5) - unit;
    [
        spread.xx,
        spread.yy,
        spread.zz,
        spread.xx * spread.yy - spread.xy * spread.xy,
        spread.xx * spread.zz - spread.xz * spread.xz,
        spread.yy * spread.zz - spread.yz * spread.yz,
        spread.determinant(),
    ]
    .into_iter()
    .all(|minor| minor >= -ROUNDING)
}

impl Add for RigidInertia {
    type Output = Self;
    /// Los dos cuerpos, unidos como si fueran uno.
    fn add(self, other: Self) -> Self {
        Self {
            mass: self.mass + other.mass,
            first_moment: self.first_moment + other.first_moment,
            rotational: self.rotational + other.rotational,
        }
    }
}

impl RigidInertia {
    /// El mismo cuerpo hecho de algo `factor` veces más denso.
    ///
    /// # Errors
    ///
    /// Si deja de tener una masa positiva y finita.
    pub fn scaled(self, factor: f64) -> Result<Self, MathError> {
        let scaled = Self {
            mass: self.mass * factor,
            first_moment: self.first_moment * factor,
            rotational: self.rotational * factor,
        };
        if !(scaled.mass.is_finite() && scaled.mass > 0.0) {
            return Err(MathError::InvalidMass(scaled.mass));
        }
        if !(scaled.first_moment.is_finite() && scaled.rotational.is_finite()) {
            return Err(MathError::NonFiniteInertia);
        }
        Ok(scaled)
    }
}

impl AddAssign for RigidInertia {
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

impl Mul<MotionVec> for RigidInertia {
    type Output = ForceVec;
    fn mul(self, motion: MotionVec) -> ForceVec {
        ForceVec::new(
            self.rotational * motion.angular + self.first_moment.cross(motion.linear),
            motion.linear * self.mass - self.first_moment.cross(motion.angular),
        )
    }
}
