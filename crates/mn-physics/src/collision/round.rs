//! Esferas y cápsulas: segmentos con grosor.

use mn_math::{Transform, UnitVec3, Vec3};

use super::{Contact, Manifold, Rod, parts};

/// El contacto de una esfera en `center` con otra forma, de la que `closest` es el punto más cercano.
/// `None` si están en el mismo sitio y no hay hacia dónde empujar.
fn sphere_contact(center: Vec3, radius: f64, closest: Vec3, other_radius: f64) -> Option<Contact> {
    let away = center - closest;
    let normal = UnitVec3::new(away).ok()?;
    let gap = normal.get().dot(away) - radius - other_radius;
    Some(Contact {
        point: closest + normal.get() * (other_radius + 0.5 * gap),
        normal,
        gap,
    })
}

/// Los contactos de las esferas en los sitios `places` del segmento: el de menos hueco y, si los
/// hay a los lados, los dos más alejados entre sí.
fn support(
    places: impl Iterator<Item = f64>,
    closest: f64,
    margin: f64,
    contact_at: impl Fn(f64) -> Option<Contact>,
) -> Manifold {
    /// Dos sitios más juntos que esto, en fracción de media longitud, sujetan lo mismo que uno.
    const SAME: f64 = 1e-3;
    let near = |at| contact_at(at).filter(|contact| contact.gap < margin);
    let mut manifold = Manifold::EMPTY;
    let Some(deepest) = near(closest) else {
        return manifold;
    };
    let (mut first, mut last) = ((closest, None), (closest, None));
    for at in places {
        if at < first.0 - SAME || at > last.0 + SAME {
            let Some(contact) = near(at) else { continue };
            let side = if at < closest { &mut first } else { &mut last };
            *side = (at, Some(contact));
        }
    }
    manifold.push(deepest);
    for contact in [first.1, last.1].into_iter().flatten() {
        manifold.push(contact);
    }
    manifold
}

pub(super) fn against_rod(first: Rod, second: Rod, margin: f64) -> Manifold {
    let (at, _) = closest_of_segments(first, second);
    let contact_at = |at: f64| {
        let center = first.point(at);
        let closest = second.point(closest_on_segment(second, center));
        sphere_contact(center, first.radius, closest, second.radius).or_else(|| {
            // Se cruzan justo por el eje: se sale de lado a los dos.
            let normal = UnitVec3::new(first.half.cross(second.half))
                .or_else(|_| UnitVec3::new(sideways(first.half + second.half)))
                .unwrap_or(UnitVec3::Z);
            let gap = -first.radius - second.radius;
            Some(Contact {
                point: closest + normal.get() * (second.radius + 0.5 * gap),
                normal,
                gap,
            })
        })
    };
    // Las puntas de una, y donde caen las de la otra. Con una esfera de por medio, un punto lo dice todo.
    let round = first.half == Vec3::ZERO || second.half == Vec3::ZERO;
    let count = if round { 0 } else { 4 };
    let places = [
        -1.0,
        1.0,
        closest_on_segment(first, second.point(-1.0)),
        closest_on_segment(first, second.point(1.0)),
    ];
    support(places.into_iter().take(count), at, margin, contact_at)
}

/// Un vector que forma ángulo recto con `v`, o cero si `v` lo es.
fn sideways(v: Vec3) -> Vec3 {
    let axis = if v.x.abs() < 0.5 * v.norm() {
        Vec3::X
    } else {
        Vec3::Y
    };
    v.cross(axis)
}

fn closest_on_segment(rod: Rod, point: Vec3) -> f64 {
    let length = rod.half.norm_squared();
    if length > 0.0 {
        (rod.half.dot(point - rod.center) / length).clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Los sitios de cada segmento donde están más cerca. Si van paralelos, uno de los muchos que hay.
fn closest_of_segments(first: Rod, second: Rod) -> (f64, f64) {
    let (a, b) = (first.half, second.half);
    let between = first.center - second.center;
    let (aa, bb, ab) = (a.norm_squared(), b.norm_squared(), a.dot(b));
    let determinant = aa * bb - ab * ab;
    let start = if determinant > 0.0 {
        ((ab * b.dot(between) - bb * a.dot(between)) / determinant).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    // El punto de cada uno más cercano al del otro. Con el primero ya recortado, basta ir y volver.
    let on_second = closest_on_segment(second, first.point(start));
    let on_first = closest_on_segment(first, second.point(on_second));
    (on_first, on_second)
}

pub(super) fn against_box(rod: Rod, half_size: Vec3, pose: Transform, margin: f64) -> Manifold {
    let local = Rod {
        center: pose.point_to_child(rod.center),
        half: pose.rotation.inverse_mul(rod.half),
        ..rod
    };
    let (center, half, size) = (parts(local.center), parts(local.half), parts(half_size));

    // La distancia al cuadrado a la caja es una parábola distinta entre cada dos cruces con los planos de
    // las caras, y en conjunto solo tiene un valle.
    let mut places = [1.0; 8];
    places[0] = -1.0;
    let mut count = 1;
    for axis in 0..3 {
        for side in [-size[axis], size[axis]] {
            let at = (side - center[axis]) / half[axis];
            // Un segmento paralelo a la cara da infinito o NaN, que tampoco pasan.
            if at > -1.0 && at < 1.0 {
                places[count] = at;
                count += 1;
            }
        }
    }
    let places = &mut places[..=count];
    places.sort_unstable_by(f64::total_cmp);

    let mut best = (f64::INFINITY, 0.0);
    for pair in places.windows(2) {
        let (from, to) = (pair[0], pair[1]);
        // Fuera de la caja en un eje, lo que falta es `offset + slope * at`.
        let middle = 0.5 * (from + to);
        let (mut slopes, mut products) = (0.0, 0.0);
        let mut outside = [(0.0, 0.0); 3];
        for axis in 0..3 {
            let value = center[axis] + half[axis] * middle;
            if value.abs() > size[axis] {
                let offset = center[axis] - size[axis].copysign(value);
                outside[axis] = (offset, half[axis]);
                slopes += half[axis] * half[axis];
                products += offset * half[axis];
            }
        }
        let at = if slopes > 0.0 {
            (-products / slopes).clamp(from, to)
        } else {
            middle
        };
        let distance: f64 = outside
            .iter()
            .map(|(offset, slope)| (offset + slope * at).powi(2))
            .sum();
        if distance < best.0 {
            best = (distance, at);
        }
    }

    let contact_at = |at: f64| sphere_against_box(local.point(at), rod.radius, size);
    let count = if rod.half == Vec3::ZERO {
        0
    } else {
        places.len()
    };
    support(
        places.iter().copied().take(count),
        best.1,
        margin,
        contact_at,
    )
    .map(|contact| Contact {
        point: pose.point_to_parent(contact.point),
        normal: UnitVec3::new(pose.rotation * contact.normal.get()).unwrap_or(contact.normal),
        ..contact
    })
}

/// Con la caja en el origen y sin girar.
fn sphere_against_box(center: Vec3, radius: f64, size: [f64; 3]) -> Option<Contact> {
    let c = parts(center);
    let nearest: [f64; 3] = std::array::from_fn(|i| c[i].clamp(-size[i], size[i]));
    let closest = Vec3::new(nearest[0], nearest[1], nearest[2]);
    if let Some(contact) = sphere_contact(center, radius, closest, 0.0) {
        return Some(contact);
    }
    // El centro está dentro: se sale por la cara más cercana.
    let axis = (0..3).min_by(|&i, &j| (size[i] - c[i].abs()).total_cmp(&(size[j] - c[j].abs())))?;
    let inside = size[axis] - c[axis].abs();
    let axis = [UnitVec3::X, UnitVec3::Y, UnitVec3::Z][axis];
    let normal = if axis.get().dot(center) < 0.0 {
        -axis
    } else {
        axis
    };
    let gap = -inside - radius;
    Some(Contact {
        point: center + normal.get() * (inside + 0.5 * gap),
        normal,
        gap,
    })
}
