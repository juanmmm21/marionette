use mn_math::{ForceVec, MotionVec, Transform, UnitQuat, Vec3};
use mn_model::{Base, Model};

/// Dónde está una base suelta y cómo se mueve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FloatingBase {
    pub orientation: UnitQuat,
    pub position: Vec3,
    /// En el marco de la base, no en el del mundo.
    pub velocity: MotionVec,
}

impl FloatingBase {
    /// Quieta en el origen del mundo.
    pub const AT_REST: Self = Self {
        orientation: UnitQuat::IDENTITY,
        position: Vec3::ZERO,
        velocity: MotionVec::ZERO,
    };

    /// La de la base en el mundo.
    #[must_use]
    pub fn pose(self) -> Transform {
        Transform::new(self.orientation.to_rotation(), self.position)
    }
}

/// Postura y velocidad de un robot. Las articulaciones van por [`coordinate`](mn_model::Joint).
#[derive(Debug, Clone, PartialEq)]
pub struct State {
    /// Solo la tiene un robot de base libre.
    pub base: Option<FloatingBase>,
    pub positions: Vec<f64>,
    pub velocities: Vec<f64>,
}

impl State {
    /// Quieto, con todo a cero.
    #[must_use]
    pub fn new(model: &Model) -> Self {
        let base = match model.base() {
            Base::Fixed(_) => None,
            Base::Floating => Some(FloatingBase::AT_REST),
        };
        Self {
            base,
            positions: vec![0.0; model.coordinate_count()],
            velocities: vec![0.0; model.coordinate_count()],
        }
    }
}

/// Lo que el mundo le hace al robot.
#[derive(Debug, Clone, PartialEq)]
pub struct Loads {
    /// En los ejes del mundo.
    pub gravity: Vec3,
    /// Una por eslabón, en su marco y con el momento respecto a su origen.
    pub external: Vec<ForceVec>,
}

impl Loads {
    #[must_use]
    pub fn new(model: &Model, gravity: Vec3) -> Self {
        Self {
            gravity,
            external: vec![ForceVec::ZERO; model.links().len()],
        }
    }
}

/// Aceleración de todo el robot.
#[derive(Debug, Clone, PartialEq)]
pub struct Acceleration {
    /// Espacial y en el marco de la base. Es cero si la base está fija.
    pub base: MotionVec,
    pub joints: Vec<f64>,
}

impl Acceleration {
    #[must_use]
    pub fn new(model: &Model) -> Self {
        Self {
            base: MotionVec::ZERO,
            joints: vec![0.0; model.coordinate_count()],
        }
    }
}

/// Lo que hace falta para un movimiento.
#[derive(Debug, Clone, PartialEq)]
pub struct Efforts {
    /// Lo que algo ajeno al robot tiene que hacerle a la base, en su marco: la carga de sus tornillos
    /// si está fija. Si está libre no hay quien la haga, y el movimiento solo es posible si es cero.
    pub base: ForceVec,
    /// Par o fuerza de cada articulación.
    pub joints: Vec<f64>,
}

impl Efforts {
    #[must_use]
    pub fn new(model: &Model) -> Self {
        Self {
            base: ForceVec::ZERO,
            joints: vec![0.0; model.coordinate_count()],
        }
    }
}

/// En julios.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Energy {
    pub kinetic: f64,
    pub potential: f64,
}

impl Energy {
    #[must_use]
    pub fn total(self) -> f64 {
        self.kinetic + self.potential
    }
}
