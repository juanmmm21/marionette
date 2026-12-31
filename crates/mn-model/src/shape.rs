use mn_math::{Transform, UnitVec3, Vec3};

/// Volumen con el que se choca, centrado en su marco. Medidas en metros.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Shape {
    Sphere {
        radius: f64,
    },
    /// Todo lo que está a menos de `radius` de un segmento a lo largo de Z.
    Capsule {
        radius: f64,
        /// Del centro a cada punta del segmento, sin contar el radio.
        half_length: f64,
    },
    Box {
        /// Del centro a cada cara.
        half_size: Vec3,
    },
}

impl Shape {
    /// Si todas las medidas son positivas y finitas.
    #[must_use]
    pub fn is_valid(self) -> bool {
        let positive = |x: f64| x.is_finite() && x > 0.0;
        match self {
            Self::Sphere { radius } => positive(radius),
            Self::Capsule {
                radius,
                half_length,
            } => positive(radius) && positive(half_length),
            Self::Box { half_size } => {
                positive(half_size.x) && positive(half_size.y) && positive(half_size.z)
            }
        }
    }
}

/// Una forma pegada a un eslabón.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Collider {
    pub shape: Shape,
    /// En el marco del eslabón.
    pub pose: Transform,
    /// Coeficiente de rozamiento.
    pub friction: f64,
}

/// Todo lo que hay por debajo de una superficie plana.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Plane {
    /// Hacia fuera.
    pub normal: UnitVec3,
    /// Lo que está la superficie del origen del mundo, a lo largo de la normal.
    pub offset: f64,
}

impl Plane {
    /// El suelo a la altura cero.
    pub const GROUND: Self = Self {
        normal: UnitVec3::Z,
        offset: 0.0,
    };

    /// Lo que hay de la superficie a `point`: negativo por debajo.
    #[must_use]
    pub fn distance(self, point: Vec3) -> f64 {
        self.normal.get().dot(point) - self.offset
    }
}
