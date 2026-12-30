use std::ops::Mul;

use crate::{ForceVec, MotionVec, RigidInertia, Rotation, Vec3};

/// Pose de un marco hijo en su padre: `padre = rotation * hijo + translation`.
///
/// Se encadenan de fuera adentro: `abuelo_padre * padre_hijo` es la pose del hijo en el abuelo.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform {
    pub rotation: Rotation,
    pub translation: Vec3,
}

impl Transform {
    pub const IDENTITY: Self = Self::new(Rotation::IDENTITY, Vec3::ZERO);

    #[must_use]
    pub const fn new(rotation: Rotation, translation: Vec3) -> Self {
        Self {
            rotation,
            translation,
        }
    }

    #[must_use]
    pub fn is_finite(self) -> bool {
        self.rotation.is_finite() && self.translation.is_finite()
    }

    /// Pose del padre vista desde el hijo.
    #[must_use]
    pub fn inverse(self) -> Self {
        Self::new(
            self.rotation.inverse(),
            -self.rotation.inverse_mul(self.translation),
        )
    }

    #[must_use]
    pub fn point_to_parent(self, point: Vec3) -> Vec3 {
        self.rotation * point + self.translation
    }

    #[must_use]
    pub fn point_to_child(self, point: Vec3) -> Vec3 {
        self.rotation.inverse_mul(point - self.translation)
    }

    #[must_use]
    pub fn motion_to_parent(self, motion: MotionVec) -> MotionVec {
        let angular = self.rotation * motion.angular;
        MotionVec::new(
            angular,
            self.rotation * motion.linear + self.translation.cross(angular),
        )
    }

    #[must_use]
    pub fn motion_to_child(self, motion: MotionVec) -> MotionVec {
        MotionVec::new(
            self.rotation.inverse_mul(motion.angular),
            self.rotation
                .inverse_mul(motion.linear - self.translation.cross(motion.angular)),
        )
    }

    #[must_use]
    pub fn force_to_parent(self, force: ForceVec) -> ForceVec {
        let linear = self.rotation * force.linear;
        ForceVec::new(
            self.rotation * force.angular + self.translation.cross(linear),
            linear,
        )
    }

    #[must_use]
    pub fn force_to_child(self, force: ForceVec) -> ForceVec {
        ForceVec::new(
            self.rotation
                .inverse_mul(force.angular - self.translation.cross(force.linear)),
            self.rotation.inverse_mul(force.linear),
        )
    }

    #[must_use]
    pub fn inertia_to_parent(self, inertia: RigidInertia) -> RigidInertia {
        inertia.moved(self.rotation, self.translation)
    }
}

impl Mul for Transform {
    type Output = Self;
    fn mul(self, inner: Self) -> Self {
        Self::new(
            self.rotation * inner.rotation,
            self.point_to_parent(inner.translation),
        )
    }
}
