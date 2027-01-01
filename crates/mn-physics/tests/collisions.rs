//! Dónde se tocan dos formas, contra casos sabidos y contra distancias calculadas por otro camino.
#![allow(clippy::unwrap_used)]

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_4};

use mn_math::{Rotation, Transform, UnitQuat, UnitVec3, Vec3};
use mn_model::{Plane, Shape};
use mn_physics::{Contact, Manifold, collide, collide_plane};
use proptest::prelude::*;

const MARGIN: f64 = 0.01;
const BALL: Shape = Shape::Sphere { radius: 0.5 };
const PILL: Shape = Shape::Capsule {
    radius: 0.2,
    half_length: 1.0,
};
const CUBE: Shape = Shape::Box {
    half_size: Vec3::new(1.0, 1.0, 1.0),
};

fn at(x: f64, y: f64, z: f64) -> Transform {
    Transform::new(Rotation::IDENTITY, Vec3::new(x, y, z))
}

fn turned(axis: UnitVec3, angle: f64, position: Vec3) -> Transform {
    Transform::new(Rotation::from_axis_angle(axis, angle), position)
}

/// Compara sin mirar el orden: `(punto, normal, hueco)`.
#[track_caller]
fn assert_contacts(found: &Manifold, expected: &[(Vec3, Vec3, f64)]) {
    let close = |contact: &Contact, &(point, normal, gap): &(Vec3, Vec3, f64)| {
        (contact.point - point).norm() < 1e-12
            && (contact.normal.get() - normal).norm() < 1e-12
            && (contact.gap - gap).abs() < 1e-12
    };
    let contacts = found.contacts();
    assert_eq!(contacts.len(), expected.len(), "{contacts:?}");
    for wanted in expected {
        assert!(
            contacts.iter().any(|c| close(c, wanted)),
            "{wanted:?} is not in {contacts:?}"
        );
    }
}

fn v(x: f64, y: f64, z: f64) -> Vec3 {
    Vec3::new(x, y, z)
}

#[test]
fn shapes_need_a_size() {
    assert!([BALL, PILL, CUBE].into_iter().all(Shape::is_valid));
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        for shape in [
            Shape::Sphere { radius: bad },
            Shape::Capsule {
                radius: bad,
                half_length: 1.0,
            },
            Shape::Capsule {
                radius: 1.0,
                half_length: bad,
            },
            Shape::Box {
                half_size: v(bad, 1.0, 1.0),
            },
            Shape::Box {
                half_size: v(1.0, bad, 1.0),
            },
            Shape::Box {
                half_size: v(1.0, 1.0, bad),
            },
        ] {
            assert!(!shape.is_valid(), "{shape:?}");
        }
    }
}

#[test]
fn shapes_rest_on_the_ground() {
    let ground = |shape, pose| collide_plane(shape, pose, Plane::GROUND, MARGIN);
    assert_contacts(
        &ground(BALL, at(1.0, 2.0, 0.4)),
        &[(v(1.0, 2.0, -0.05), Vec3::Z, -0.1)],
    );
    assert_contacts(
        &ground(BALL, at(1.0, 2.0, 0.504)),
        &[(v(1.0, 2.0, 0.002), Vec3::Z, 0.004)],
    );
    assert_contacts(&ground(BALL, at(0.0, 0.0, 0.52)), &[]);

    // De pie, solo una punta; tumbada, las dos.
    assert_contacts(
        &ground(PILL, at(0.0, 0.0, 1.2)),
        &[(Vec3::ZERO, Vec3::Z, 0.0)],
    );
    let lying = turned(UnitVec3::Y, FRAC_PI_2, v(0.0, 0.0, 0.2));
    assert_contacts(
        &ground(PILL, lying),
        &[(Vec3::X, Vec3::Z, 0.0), (-Vec3::X, Vec3::Z, 0.0)],
    );
    let corners = [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)]
        .map(|(x, y)| (v(x, y, 0.0), Vec3::Z, 0.0));
    assert_contacts(&ground(CUBE, at(0.0, 0.0, 1.0)), &corners);
}

#[test]
fn what_is_just_at_the_margin_does_not_count() {
    // Con números que no se redondean.
    for (height, count) in [(0.75, 0), (0.75 - 1e-9, 1)] {
        let found = collide_plane(BALL, at(0.0, 0.0, height), Plane::GROUND, 0.25);
        assert_eq!(found.contacts().len(), count);
    }
}

#[test]
fn sticks_almost_as_long_hold_each_other_by_their_ends() {
    // La primera asoma dos centímetros por cada punta. Sus puntas aguantan mejor que lo que hay enfrente de las
    // de la otra.
    let short = Shape::Capsule {
        radius: 0.2,
        half_length: 0.98,
    };
    let found = collide(PILL, at(0.4, 0.0, 0.0), short, at(0.0, 0.0, 0.0), MARGIN);
    let gap = 0.4f64.hypot(0.02) - 0.4;
    let end = |side: f64| {
        let normal = v(0.4, 0.0, 0.02 * side) * 0.4f64.hypot(0.02).recip();
        let point = v(0.0, 0.0, 0.98 * side) + normal * (0.2 + 0.5 * gap);
        (point, normal, gap)
    };
    let middle = (v(0.2, 0.0, 0.0), Vec3::X, 0.0);
    assert_contacts(&found, &[middle, end(1.0), end(-1.0)]);
}

#[test]
fn a_plane_can_be_a_ramp() {
    let normal = UnitVec3::new(v(-1.0, 0.0, 1.0)).unwrap();
    let ramp = Plane {
        normal,
        offset: 2.0,
    };
    let center = normal.get() * 2.4 + Vec3::Y;
    let found = collide_plane(
        BALL,
        Transform::new(Rotation::IDENTITY, center),
        ramp,
        MARGIN,
    );
    assert_contacts(
        &found,
        &[(normal.get() * 1.95 + Vec3::Y, normal.get(), -0.1)],
    );
}

#[test]
fn balls_and_pills_touch_where_they_should() {
    let touch = |a, pose_a, b, pose_b| collide(a, pose_a, b, pose_b, MARGIN);
    assert_contacts(
        &touch(BALL, at(0.0, 0.0, 0.9), BALL, at(0.0, 0.0, 0.0)),
        &[(v(0.0, 0.0, 0.45), Vec3::Z, -0.1)],
    );
    // Contra el costado y contra la punta.
    assert_contacts(
        &touch(BALL, at(0.7, 0.0, 0.5), PILL, at(0.0, 0.0, 0.0)),
        &[(v(0.2, 0.0, 0.5), Vec3::X, 0.0)],
    );
    assert_contacts(
        &touch(PILL, at(0.0, 0.0, 0.0), BALL, at(0.0, 0.0, 1.7)),
        &[(v(0.0, 0.0, 1.2), -Vec3::Z, 0.0)],
    );
    // Cruzadas, un punto; en paralelo, los dos extremos de lo que comparten.
    let crossed = turned(UnitVec3::Y, FRAC_PI_2, v(0.0, 0.4, 0.0));
    assert_contacts(
        &touch(PILL, crossed, PILL, at(0.0, 0.0, 0.0)),
        &[(v(0.0, 0.2, 0.0), Vec3::Y, 0.0)],
    );
    for up in [1.0, -1.0] {
        let beside = touch(PILL, at(0.4, 0.0, up * 0.5), PILL, at(0.0, 0.0, 0.0));
        for z in [-0.5, 1.0] {
            let place = v(0.2, 0.0, up * z);
            let end = |c: &Contact| (c.point - place).norm() < 1e-12 && c.gap.abs() < 1e-12;
            assert!(beside.contacts().iter().any(end), "{beside:?}");
        }
    }
}

#[test]
fn shapes_on_the_same_spot_are_pushed_apart() {
    let origin = at(0.0, 0.0, 0.0);
    let balls = collide(BALL, origin, BALL, origin, MARGIN);
    assert_contacts(&balls, &[(Vec3::ZERO, Vec3::Z, -1.0)]);
    let small = Shape::Sphere { radius: 0.2 };
    let nested = collide(BALL, origin, small, origin, MARGIN);
    assert_contacts(&nested, &[(v(0.0, 0.0, -0.15), Vec3::Z, -0.7)]);
    let crossed = turned(UnitVec3::X, FRAC_PI_2, Vec3::ZERO);
    let pills = collide(PILL, origin, PILL, crossed, MARGIN);
    let deepest = pills.contacts()[0];
    assert!((deepest.gap + 0.4).abs() < 1e-12);
    assert!(deepest.normal.get().x.abs() > 1.0 - 1e-12);
    // Una sobre otra en la misma línea: de lado, no a lo largo.
    let line = collide(PILL, origin, PILL, at(0.0, 0.0, 0.3), MARGIN);
    assert!(line.contacts()[0].normal.get().z.abs() < 1e-12);
    assert!((line.contacts()[0].gap + 0.4).abs() < 1e-12);
}

#[test]
fn a_ball_touches_faces_edges_and_corners_of_a_box() {
    let origin = at(0.0, 0.0, 0.0);
    let touch = |x, y, z| collide(BALL, at(x, y, z), CUBE, origin, MARGIN);
    assert_contacts(&touch(0.3, 0.2, 1.4), &[(v(0.3, 0.2, 0.95), Vec3::Z, -0.1)]);
    let out = 0.5 * FRAC_1_SQRT_2;
    let edge = v(1.0, 0.0, 1.0) * FRAC_1_SQRT_2;
    assert_contacts(
        &touch(1.0 + out, 0.3, 1.0 + out),
        &[(v(1.0, 0.3, 1.0), edge, 0.0)],
    );
    let corner = v(-1.0, -1.0, -1.0) * (1.0 / 3.0f64.sqrt());
    let center = corner * 0.5 - v(1.0, 1.0, 1.0);
    assert_contacts(
        &touch(center.x, center.y, center.z),
        &[(-v(1.0, 1.0, 1.0), corner, 0.0)],
    );
    // Con el centro dentro, sale por la cara más cercana.
    assert_contacts(
        &touch(0.1, -0.7, 0.2),
        &[(v(0.1, -0.6, 0.2), -Vec3::Y, -0.8)],
    );
}

#[test]
fn a_pill_lies_on_a_box() {
    let lying = |x: f64| turned(UnitVec3::Y, FRAC_PI_2, v(x, 0.0, 1.2));
    let slab = Shape::Box {
        half_size: v(2.0, 1.0, 1.0),
    };
    let ends = |found: &Manifold| {
        let xs = found.contacts().iter().map(|c| {
            assert!(c.gap.abs() < 1e-12 && (c.normal.get() - Vec3::Z).norm() < 1e-12);
            c.point.x
        });
        xs.fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), x| {
            (low.min(x), high.max(x))
        })
    };
    let origin = at(0.0, 0.0, 0.0);
    let (low, high) = ends(&collide(PILL, lying(0.5), slab, origin, MARGIN));
    assert!((low + 0.5).abs() < 1e-12 && (high - 1.5).abs() < 1e-12);
    // Si sobresale, se apoya en el borde.
    let hanging = collide(PILL, lying(1.5), slab, origin, 1e-9);
    let (low, high) = ends(&hanging);
    assert!((low - 0.5).abs() < 1e-12 && (high - 2.0).abs() < 1e-12);
}

#[test]
fn boxes_stack_on_their_corners() {
    let small = Shape::Box {
        half_size: v(0.5, 0.5, 0.5),
    };
    let found = collide(small, at(0.8, 0.0, 1.49), CUBE, at(0.0, 0.0, 0.0), MARGIN);
    let corners = [(0.3, 0.5), (0.3, -0.5), (1.0, 0.5), (1.0, -0.5)]
        .map(|(x, y)| (v(x, y, 0.995), Vec3::Z, -0.01));
    assert_contacts(&found, &corners);

    // Girada 45°, el cuadrado grande recorta las puntas de la otra: un octógono.
    let twisted = turned(UnitVec3::Z, FRAC_PI_4, v(0.0, 0.0, 2.0));
    let found = collide(CUBE, twisted, CUBE, at(0.0, 0.0, 0.0), MARGIN);
    assert_eq!(found.contacts().len(), 8);
    let cut = 2.0f64.sqrt() - 1.0;
    for contact in found.contacts() {
        let (x, y) = (contact.point.x.abs(), contact.point.y.abs());
        assert!((x.max(y) - 1.0).abs() < 1e-12 && (x.min(y) - cut).abs() < 1e-12);
    }
}

#[test]
fn boxes_cross_at_their_edges() {
    // Una apoyada en su arista a lo largo de X y otra encima, en su arista a lo largo de Y.
    let below = turned(UnitVec3::X, FRAC_PI_4, Vec3::ZERO);
    let height = 2.0 * 2.0f64.sqrt() - 0.02;
    let above = turned(UnitVec3::Y, FRAC_PI_4, v(0.3, 0.2, height));
    let found = collide(CUBE, above, CUBE, below, MARGIN);
    assert_contacts(&found, &[(v(0.3, 0.0, 0.5 * height), Vec3::Z, -0.02)]);
}

#[test]
fn edges_that_pass_by_each_other_do_not_touch() {
    // Las rectas se cruzan a cinco milímetros, pero la de abajo se acaba en x = 0,2.
    let short = Shape::Box {
        half_size: v(0.2, 1.0, 1.0),
    };
    let below = turned(UnitVec3::X, FRAC_PI_4, Vec3::ZERO);
    let height = 2.0 * 2.0f64.sqrt() + 0.005;
    let places = [(0.19, true), (-0.19, true), (0.202, false), (-0.202, false)];
    // De frente y en diagonal, para que las aristas no formen siempre ángulo recto.
    for ((x, touches), skew) in places.into_iter().flat_map(|p| [(p, 0.0), (p, 0.6)]) {
        let turn = Rotation::from_axis_angle(UnitVec3::Z, skew)
            * Rotation::from_axis_angle(UnitVec3::Y, FRAC_PI_4);
        let above = Transform::new(turn, v(x, 0.0, height));
        for found in [
            collide(CUBE, above, short, below, MARGIN),
            collide(short, below, CUBE, above, MARGIN),
        ] {
            // En diagonal puede asomar una esquina ante una cara, pero eso no empuja hacia arriba.
            let upwards = |c: &Contact| c.normal.get().z.abs() > 0.999;
            assert_eq!(
                found.contacts().iter().any(upwards),
                touches,
                "{x}: {found:?}"
            );
        }
    }
}

#[test]
fn a_resting_box_does_not_change_its_mind() {
    // Las dos caras separan casi lo mismo: el redondeo no puede elegir.
    for (wobble, height) in [(-1e-9, 1.999), (0.0, 1.999), (1e-9, 1.999), (1e-4, 2.005)] {
        let above = turned(UnitVec3::X, wobble, v(0.0, 0.0, height));
        let found = collide(CUBE, above, CUBE, at(0.0, 0.0, 0.0), MARGIN);
        assert_eq!(found.contacts().len(), 4);
        // La normal es de la primera caja, siempre.
        assert!((found.contacts()[0].normal.get().y + f64::sin(wobble)).abs() < 1e-15);
    }
}

/// El punto del núcleo de una forma (segmento o caja) más cercano a `point`, y lo que la engorda.
fn project(shape: Shape, pose: Transform, point: Vec3) -> Vec3 {
    let p = pose.point_to_child(point);
    let limit = match shape {
        Shape::Sphere { .. } => Vec3::ZERO,
        Shape::Capsule { half_length, .. } => Vec3::Z * half_length,
        Shape::Box { half_size } => half_size,
    };
    pose.point_to_parent(v(
        p.x.clamp(-limit.x, limit.x),
        p.y.clamp(-limit.y, limit.y),
        p.z.clamp(-limit.z, limit.z),
    ))
}

fn radius(shape: Shape) -> f64 {
    match shape {
        Shape::Sphere { radius } | Shape::Capsule { radius, .. } => radius,
        Shape::Box { .. } => 0.0,
    }
}

/// Distancia entre los núcleos, proyectando de uno a otro hasta que no se mueve. Es lento, pero converge
/// siempre entre dos convexos y no comparte nada con el motor. Se queda corto en precisión: por arriba.
fn core_distance(a: Shape, pose_a: Transform, b: Shape, pose_b: Transform) -> f64 {
    let mut on_a = pose_a.translation;
    let mut before = f64::INFINITY;
    for step in 0..200_000 {
        let on_b = project(b, pose_b, on_a);
        on_a = project(a, pose_a, on_b);
        let distance = (on_a - on_b).norm();
        if step % 100 == 0 {
            if before - distance < 1e-13 {
                return distance;
            }
            before = distance;
        }
    }
    before
}

fn vec3(limit: f64) -> impl Strategy<Value = Vec3> {
    let range = -limit..limit;
    (range.clone(), range.clone(), range).prop_map(|(x, y, z)| v(x, y, z))
}

fn shape() -> impl Strategy<Value = Shape> {
    let size = 0.1..1.0f64;
    prop_oneof![
        size.clone().prop_map(|radius| Shape::Sphere { radius }),
        (size.clone(), size.clone()).prop_map(|(radius, half_length)| Shape::Capsule {
            radius,
            half_length
        }),
        (size.clone(), size.clone(), size).prop_map(|(x, y, z)| Shape::Box {
            half_size: v(x, y, z)
        }),
    ]
}

/// Mitad al azar y mitad en ángulos rectos, que es donde fallan estas cuentas.
fn pose() -> impl Strategy<Value = Transform> {
    let turn = prop_oneof![
        vec3(3.0).prop_map(|r| UnitQuat::from_rotation_vector(r).to_rotation()),
        (0..4i32, 0..4i32).prop_map(|(a, b)| {
            Rotation::from_axis_angle(UnitVec3::X, f64::from(a) * FRAC_PI_2)
                * Rotation::from_axis_angle(UnitVec3::Y, f64::from(b) * FRAC_PI_2)
        }),
    ];
    (turn, vec3(1.2)).prop_map(|(rotation, translation)| Transform::new(rotation, translation))
}

fn deepest(manifold: &Manifold) -> Option<Contact> {
    manifold
        .contacts()
        .iter()
        .copied()
        .min_by(|a, b| a.gap.total_cmp(&b.gap))
}

fn both_boxes(a: Shape, b: Shape) -> bool {
    matches!((a, b), (Shape::Box { .. }, Shape::Box { .. }))
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(4000))]

    /// El mundo reserva sitio contando con esto: si no se cumple, se pierden contactos.
    #[test]
    fn a_pair_gives_no_more_contacts_than_expected(
        (a, pose_a) in (shape(), pose()),
        (b, pose_b) in (shape(), pose()),
    ) {
        let most = match (a, b) {
            (Shape::Sphere { .. }, _) | (_, Shape::Sphere { .. }) => 1,
            (Shape::Capsule { .. }, _) | (_, Shape::Capsule { .. }) => 3,
            _ => 8,
        };
        prop_assert!(collide(a, pose_a, b, pose_b, 10.0).contacts().len() <= most);
    }

    /// Con margen de sobra, el contacto con menos hueco es la distancia entre las dos formas.
    #[test]
    fn the_smallest_gap_is_the_distance(
        (a, pose_a) in (shape(), pose()),
        (b, pose_b) in (shape(), pose()),
    ) {
        let core = core_distance(a, pose_a, b, pose_b);
        prop_assume!(core > 1e-3);
        let distance = core - radius(a) - radius(b);
        let found = deepest(&collide(a, pose_a, b, pose_b, 10.0));
        if both_boxes(a, b) {
            // Entre esquinas no dan la distancia, pero nunca que se tocan (ADR 0009).
            if let Some(found) = found {
                prop_assert!(found.gap > 0.0);
            }
        } else {
            let gap = found.unwrap().gap;
            prop_assert!((gap - distance).abs() <= 1e-6, "{gap} != {distance}");
        }
    }

    /// Apartar la primera forma lo que dice el contacto más hondo las deja justo sin tocarse.
    #[test]
    fn the_normal_is_the_way_out(
        (a, pose_a) in (shape(), pose()),
        (b, pose_b) in (shape(), pose()),
    ) {
        // Una cápsula con el eje dentro de una caja puede tener algo más hondo entre sus apoyos.
        prop_assume!(both_boxes(a, b) || core_distance(a, pose_a, b, pose_b) > 1e-3);
        let Some(contact) = deepest(&collide(a, pose_a, b, pose_b, 0.0)) else {
            return Ok(());
        };
        let moved = |by: f64| {
            let translation = pose_a.translation + contact.normal.get() * by;
            let pose = Transform::new(pose_a.rotation, translation);
            core_distance(a, pose, b, pose_b) - radius(a) - radius(b)
        };
        let out = -contact.gap;
        prop_assert!(moved(out + 1e-3) > 0.0);
        prop_assert!(moved(out - 1e-3) < 1e-3);
        if both_boxes(a, b) {
            // Y no hay cara por la que se salga bastante antes: solo lo que se favorece a unas (5 %).
            let axes = [pose_a, pose_b].map(|p| [Vec3::X, Vec3::Y, Vec3::Z].map(|x| p.rotation * x));
            for axis in axes.concat() {
                for by in [0.94 * out, -0.94 * out] {
                    let translation = pose_a.translation + axis * by;
                    let pose = Transform::new(pose_a.rotation, translation);
                    prop_assert!(core_distance(a, pose, b, pose_b) < 1e-3, "{axis:?}");
                }
            }
        }
    }

    /// Cada punto está a medio hueco de las dos superficies.
    #[test]
    fn contacts_are_halfway_between_the_surfaces(
        (a, pose_a) in (shape(), pose()),
        (b, pose_b) in (shape(), pose()),
    ) {
        prop_assume!(core_distance(a, pose_a, b, pose_b) > 1e-3);
        for contact in collide(a, pose_a, b, pose_b, 0.05).contacts() {
            let half = 0.5 * contact.gap;
            for (shape, pose, side) in [(a, pose_a, 1.0), (b, pose_b, -1.0)] {
                let surface = contact.point + contact.normal.get() * (side * half);
                let off = (project(shape, pose, surface) - surface).norm() - radius(shape);
                prop_assert!(off <= 1e-9, "{off} away from {shape:?}");
            }
        }
    }

    #[test]
    fn swapping_the_shapes_only_turns_the_normal(
        (a, pose_a) in (shape(), pose()),
        (b, pose_b) in (shape(), pose()),
    ) {
        let one = deepest(&collide(a, pose_a, b, pose_b, 0.05));
        let other = deepest(&collide(b, pose_b, a, pose_a, 0.05));
        // La cara de una caja o de la otra: con huecos parecidos, puede cambiar cuál se elige.
        prop_assume!(!both_boxes(a, b));
        prop_assert_eq!(one.is_some(), other.is_some());
        if let (Some(one), Some(other)) = (one, other) {
            prop_assert!((one.gap - other.gap).abs() <= 1e-9);
        }
    }

    #[test]
    fn moving_both_shapes_moves_the_contacts(
        (a, pose_a) in (shape(), pose()),
        (b, pose_b) in (shape(), pose()),
        place in pose(),
    ) {
        // Con el eje de una cápsula dentro de una caja, puede haber dos salidas iguales.
        prop_assume!(both_boxes(a, b) || core_distance(a, pose_a, b, pose_b) > 1e-3);
        let here = collide(a, pose_a, b, pose_b, 0.05);
        let there = collide(a, place * pose_a, b, place * pose_b, 0.05);
        let gap = |found: &Manifold| deepest(found).map_or(0.05, |contact| contact.gap);
        prop_assert!((gap(&here) - gap(&there)).abs() <= 1e-6);
    }

    /// El plano es una caja enorme vista de cerca.
    #[test]
    fn a_plane_is_the_side_of_a_huge_box((a, pose_a) in (shape(), pose())) {
        let huge = Shape::Box { half_size: v(1e3, 1e3, 1e3) };
        let ground = deepest(&collide_plane(a, pose_a, Plane::GROUND, 0.05));
        let side = deepest(&collide(a, pose_a, huge, at(0.0, 0.0, -1e3), 0.05));
        prop_assert_eq!(ground.is_some(), side.is_some());
        if let (Some(ground), Some(side)) = (ground, side) {
            // Una punta apenas metida en la caja no se distingue de lo que tiene al lado: una milésima de
            // media longitud, que aquí no pasa de un metro.
            prop_assert!((ground.gap - side.gap).abs() <= 1e-3);
            // Una caja apoyada puede tener la normal de su propia cara, que es casi la misma.
            prop_assert!((ground.normal.get() - side.normal.get()).norm() <= 1e-3);
        }
    }
}
