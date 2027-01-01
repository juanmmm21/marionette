//! Caja contra caja: ejes separadores y recorte.

use mn_math::{Transform, UnitVec3, Vec3};

use super::{Contact, Manifold, parts};

/// Una caja en el mundo.
#[derive(Debug, Clone, Copy)]
struct Block {
    center: Vec3,
    axes: [Vec3; 3],
    size: [f64; 3],
}

impl Block {
    fn new(half_size: Vec3, pose: Transform) -> Self {
        Self {
            center: pose.translation,
            axes: [Vec3::X, Vec3::Y, Vec3::Z].map(|axis| pose.rotation * axis),
            size: parts(half_size),
        }
    }

    /// Lo que asoma desde el centro a lo largo de `direction`.
    fn reach(&self, direction: Vec3) -> f64 {
        (0..3)
            .map(|i| self.size[i] * self.axes[i].dot(direction).abs())
            .sum()
    }

    /// El centro de la arista paralela al eje `along` que más asoma hacia `direction`.
    fn edge_towards(&self, along: usize, direction: Vec3) -> Vec3 {
        (0..3).filter(|&i| i != along).fold(self.center, |at, i| {
            at + self.axes[i] * self.size[i].copysign(self.axes[i].dot(direction))
        })
    }
}

/// Cuánto mejor tiene que ser un par de aristas que una cara, y la segunda caja que la primera. Sin
/// margen, el redondeo elegiría una u otra a cada paso.
const FACE_ADVANTAGE: f64 = 0.95;
const FACE_SLACK: f64 = 1e-6;

/// Lo que sale de probar un eje, con la normal de la segunda caja hacia la primera.
#[derive(Debug, Clone, Copy)]
struct Axis {
    normal: Vec3,
    gap: f64,
}

/// Si `candidate` separa claramente más que `current`.
fn clearly_better(candidate: f64, current: f64) -> bool {
    // El hueco es negativo si se cortan: entonces hay que acercarlo a cero, y si no, alejarlo.
    let wanted = if current < 0.0 {
        current * FACE_ADVANTAGE
    } else {
        current / FACE_ADVANTAGE
    };
    candidate > wanted + FACE_SLACK
}

pub(super) fn collide(
    first_size: Vec3,
    first_pose: Transform,
    second_size: Vec3,
    second_pose: Transform,
    margin: f64,
) -> Manifold {
    let (first, second) = (
        Block::new(first_size, first_pose),
        Block::new(second_size, second_pose),
    );
    let between = first.center - second.center;
    let test = |direction: Vec3| {
        let along = between.dot(direction);
        Axis {
            normal: if along < 0.0 { -direction } else { direction },
            gap: along.abs() - first.reach(direction) - second.reach(direction),
        }
    };
    let best_face = |block: &Block| {
        let [x, y, z] = block.axes.map(test);
        let (axis, best) = if y.gap > x.gap { (1, y) } else { (0, x) };
        if z.gap > best.gap {
            (2, z)
        } else {
            (axis, best)
        }
    };

    let (first_axis, first_face) = best_face(&first);
    let (second_axis, second_face) = best_face(&second);
    let on_second = clearly_better(second_face.gap, first_face.gap);
    let face = if on_second { second_face } else { first_face };
    if first_face.gap.max(second_face.gap) >= margin {
        return Manifold::EMPTY;
    }

    let mut edges: Option<(usize, usize, Axis)> = None;
    for (i, &along_first) in first.axes.iter().enumerate() {
        for (j, &along_second) in second.axes.iter().enumerate() {
            let cross = along_first.cross(along_second);
            // Casi paralelas, su eje es redondeo, y ya lo cubre una cara.
            if cross.norm_squared() < 1e-12 {
                continue;
            }
            let Ok(direction) = UnitVec3::new(cross) else {
                continue;
            };
            let axis = test(direction.get());
            if axis.gap >= margin {
                return Manifold::EMPTY;
            }
            if edges.is_none_or(|(.., best)| axis.gap > best.gap) {
                edges = Some((i, j, axis));
            }
        }
    }

    if let Some((i, j, axis)) = edges
        && clearly_better(axis.gap, face.gap)
        && let Some(contact) = edge_contact(&first, i, &second, j, axis)
    {
        let mut manifold = Manifold::EMPTY;
        manifold.push(contact);
        return manifold;
    }
    if on_second {
        // La cara es de la segunda y mira hacia la primera.
        clip(&second, second_axis, face.normal, &first, margin)
    } else {
        clip(&first, first_axis, -face.normal, &second, margin).flipped()
    }
}

/// Donde se cruzan las dos aristas. `None` si lo hacen más allá de sus puntas: entonces no son ellas lo que
/// está más cerca, y de eso se ocupan las caras.
fn edge_contact(first: &Block, i: usize, second: &Block, j: usize, axis: Axis) -> Option<Contact> {
    let (a, b) = (
        first.edge_towards(i, -axis.normal),
        second.edge_towards(j, axis.normal),
    );
    let (u, v) = (first.axes[i], second.axes[j]);
    let between = a - b;
    let cosine = u.dot(v);
    let along_first = (cosine * v.dot(between) - u.dot(between)) / (1.0 - cosine * cosine);
    let along_second = cosine * along_first + v.dot(between);
    if along_first.abs() > first.size[i] || along_second.abs() > second.size[j] {
        return None;
    }
    Some(Contact {
        point: a + u * along_first - axis.normal * (0.5 * axis.gap),
        normal: UnitVec3::new(axis.normal).ok()?,
        gap: axis.gap,
    })
}

/// Contactos de la cara `axis` de `owner`, que mira hacia `outward`, con la cara de `other` que tiene
/// enfrente. La normal es `outward`.
fn clip(owner: &Block, axis: usize, outward: Vec3, other: &Block, margin: f64) -> Manifold {
    let mut manifold = Manifold::EMPTY;
    let Ok(normal) = UnitVec3::new(outward) else {
        return manifold;
    };
    let facing = other.axes.map(|axis| axis.dot(outward));
    let opposite = (0..3).fold(0, |best, i| {
        if facing[i].abs() > facing[best].abs() {
            i
        } else {
            best
        }
    });
    let center =
        other.center - other.axes[opposite] * other.size[opposite].copysign(facing[opposite]);
    let (i, j) = ((opposite + 1) % 3, (opposite + 2) % 3);
    let (u, v) = (other.axes[i] * other.size[i], other.axes[j] * other.size[j]);

    let mut polygon = Polygon::new([
        center + u + v,
        center - u + v,
        center - u - v,
        center + u - v,
    ]);
    for side in [(axis + 1) % 3, (axis + 2) % 3] {
        for direction in [owner.axes[side], -owner.axes[side]] {
            polygon = polygon.cut(direction, direction.dot(owner.center) + owner.size[side]);
        }
    }
    let height = outward.dot(owner.center) + owner.size[axis];
    for &corner in polygon.corners() {
        let gap = outward.dot(corner) - height;
        if gap < margin {
            manifold.push(Contact {
                point: corner - outward * (0.5 * gap),
                normal,
                gap,
            });
        }
    }
    manifold
}

/// Polígono convexo. Cada corte le añade una esquina como mucho.
#[derive(Debug, Clone, Copy)]
struct Polygon {
    corners: [Vec3; Manifold::CAPACITY],
    count: usize,
}

impl Polygon {
    fn new(quad: [Vec3; 4]) -> Self {
        let mut corners = [Vec3::ZERO; Manifold::CAPACITY];
        corners[..4].copy_from_slice(&quad);
        Self { corners, count: 4 }
    }

    fn corners(&self) -> &[Vec3] {
        &self.corners[..self.count]
    }

    fn push(&mut self, corner: Vec3) {
        if let Some(place) = self.corners.get_mut(self.count) {
            *place = corner;
            self.count += 1;
        }
    }

    /// Lo que queda del lado de `direction · p <= limit`.
    fn cut(&self, direction: Vec3, limit: f64) -> Self {
        let mut result = Self {
            corners: self.corners,
            count: 0,
        };
        let corners = self.corners();
        for (index, &to) in corners.iter().enumerate() {
            let from = corners[(index + corners.len() - 1) % corners.len()];
            let (before, after) = (direction.dot(from) - limit, direction.dot(to) - limit);
            // Una esquina justo en el corte entra tal cual, y no hace falta partir ningún lado.
            if (before < 0.0 && after > 0.0) || (before > 0.0 && after < 0.0) {
                result.push(from + (to - from) * (before / (before - after)));
            }
            if after <= 0.0 {
                result.push(to);
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_corner_on_the_cut_counts_once() {
        let corner = |x: f64, y: f64| Vec3::new(x, y, 0.0);
        let diamond = Polygon::new([
            corner(2.0, 0.0),
            corner(1.0, 1.0),
            corner(0.0, 0.0),
            corner(1.0, -1.0),
        ]);
        let left = diamond.cut(Vec3::X, 1.0);
        let expected = [corner(1.0, 1.0), corner(0.0, 0.0), corner(1.0, -1.0)];
        assert_eq!(left.corners(), expected);
    }
}
