use mn_math::{Transform, UnitVec3, Vec3};
use mn_model::{Plane, Shape};

mod boxes;
mod round;

/// Un sitio donde dos formas se tocan o están a punto. En los ejes del mundo.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Contact {
    /// A medio camino entre las dos superficies.
    pub point: Vec3,
    /// De la segunda forma hacia la primera.
    pub normal: UnitVec3,
    /// Lo que falta para tocarse. Negativo si ya se han metido una en otra.
    pub gap: f64,
}

/// Los contactos de un par de formas.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Manifold {
    contacts: [Contact; Self::CAPACITY],
    count: usize,
}

impl Manifold {
    /// Un polígono de cuatro lados recortado por otros cuatro no pasa de ocho esquinas.
    pub const CAPACITY: usize = 8;

    pub const EMPTY: Self = Self {
        contacts: [Contact {
            point: Vec3::ZERO,
            normal: UnitVec3::Z,
            gap: 0.0,
        }; Self::CAPACITY],
        count: 0,
    };

    #[must_use]
    pub fn contacts(&self) -> &[Contact] {
        &self.contacts[..self.count]
    }

    /// Ninguna pareja da más de los que caben: lo que sobrase se perdería.
    fn push(&mut self, contact: Contact) {
        debug_assert!(self.count < Self::CAPACITY, "too many contacts for a pair");
        if let Some(place) = self.contacts.get_mut(self.count) {
            *place = contact;
            self.count += 1;
        }
    }

    fn map(mut self, change: impl Fn(Contact) -> Contact) -> Self {
        for contact in &mut self.contacts[..self.count] {
            *contact = change(*contact);
        }
        self
    }

    /// Lo mismo, con las dos formas cambiadas de sitio.
    fn flipped(self) -> Self {
        self.map(|contact| Contact {
            normal: -contact.normal,
            ..contact
        })
    }
}

/// Dónde se tocan `first` y `second`, contando lo que está a menos de `margin`.
#[must_use]
pub fn collide(
    first: Shape,
    first_pose: Transform,
    second: Shape,
    second_pose: Transform,
    margin: f64,
) -> Manifold {
    match (first, second) {
        (Shape::Box { half_size: a }, Shape::Box { half_size: b }) => {
            boxes::collide(a, first_pose, b, second_pose, margin)
        }
        (Shape::Box { half_size }, _) => {
            round::against_box(rod(second, second_pose), half_size, first_pose, margin).flipped()
        }
        (_, Shape::Box { half_size }) => {
            round::against_box(rod(first, first_pose), half_size, second_pose, margin)
        }
        _ => round::against_rod(rod(first, first_pose), rod(second, second_pose), margin),
    }
}

/// Dónde se tocan `shape` y `plane`, contando lo que está a menos de `margin`. La normal es la del plano.
#[must_use]
pub fn collide_plane(shape: Shape, pose: Transform, plane: Plane, margin: f64) -> Manifold {
    let mut manifold = Manifold::EMPTY;
    let normal = plane.normal;
    let mut check = |point: Vec3, radius: f64| {
        let gap = plane.distance(point) - radius;
        if gap < margin {
            manifold.push(Contact {
                point: point - normal.get() * (radius + 0.5 * gap),
                normal,
                gap,
            });
        }
    };
    match shape {
        Shape::Sphere { radius } => check(pose.translation, radius),
        Shape::Capsule {
            radius,
            half_length,
        } => {
            for end in [-half_length, half_length] {
                check(pose.point_to_parent(Vec3::Z * end), radius);
            }
        }
        Shape::Box { half_size: h } => {
            for x in [-h.x, h.x] {
                for y in [-h.y, h.y] {
                    for z in [-h.z, h.z] {
                        check(pose.point_to_parent(Vec3::new(x, y, z)), 0.0);
                    }
                }
            }
        }
    }
    manifold
}

/// Un segmento con grosor. Una esfera es uno sin longitud.
#[derive(Debug, Clone, Copy)]
struct Rod {
    center: Vec3,
    /// Del centro a una punta.
    half: Vec3,
    radius: f64,
}

impl Rod {
    /// El punto del segmento que está en `at`, de -1 a 1.
    fn point(self, at: f64) -> Vec3 {
        self.center + self.half * at
    }
}

/// Una caja no lo es: aquí no llega ninguna.
fn rod(shape: Shape, pose: Transform) -> Rod {
    let (half, radius) = match shape {
        Shape::Sphere { radius } => (Vec3::ZERO, radius),
        Shape::Capsule {
            radius,
            half_length,
        } => (pose.rotation * (Vec3::Z * half_length), radius),
        Shape::Box { .. } => (Vec3::ZERO, 0.0),
    };
    Rod {
        center: pose.translation,
        half,
        radius,
    }
}

/// Las tres componentes, para recorrer los ejes de una caja.
fn parts(v: Vec3) -> [f64; 3] {
    [v.x, v.y, v.z]
}
