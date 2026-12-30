//! Lo que tiene que cumplirse con cualquier dato. Siempre que se puede, el resultado esperado se
//! calcula con vectores corrientes de tres dimensiones, sin pasar por el álgebra espacial.
#![allow(clippy::unwrap_used)]

use mn_math::{ForceVec, MotionVec, RigidInertia, Rotation, SymMat3, Transform, UnitQuat, Vec3};
use proptest::prelude::*;

/// Redondeo admitido por unidad de escala. Ninguna de estas cuentas encadena más de unas decenas de
/// operaciones por componente, y cada una se equivoca como mucho en medio `EPSILON` de su tamaño.
const ROUNDING: f64 = 128.0 * f64::EPSILON;

fn vec3(limit: f64) -> impl Strategy<Value = Vec3> {
    let range = -limit..limit;
    (range.clone(), range.clone(), range).prop_map(|(x, y, z)| Vec3::new(x, y, z))
}

fn motion() -> impl Strategy<Value = MotionVec> {
    (vec3(10.0), vec3(10.0)).prop_map(|(angular, linear)| MotionVec::new(angular, linear))
}

fn force() -> impl Strategy<Value = ForceVec> {
    (vec3(10.0), vec3(10.0)).prop_map(|(angular, linear)| ForceVec::new(angular, linear))
}

fn quat() -> impl Strategy<Value = UnitQuat> {
    vec3(3.0).prop_map(UnitQuat::from_rotation_vector)
}

fn transform() -> impl Strategy<Value = Transform> {
    (quat(), vec3(10.0)).prop_map(|(q, translation)| Transform::new(q.to_rotation(), translation))
}

/// Un cuerpo hecho de masas puntuales: su física se conoce sin tensores de inercia.
fn points() -> impl Strategy<Value = Vec<(f64, Vec3)>> {
    prop::collection::vec((0.01..5.0f64, vec3(2.0)), 1..8)
}

/// Lo que da `RigidInertia::new` con el centro de masas y la inercia en él de esos puntos.
fn body(points: &[(f64, Vec3)]) -> RigidInertia {
    let mass: f64 = points.iter().map(|(m, _)| m).sum();
    let center = points
        .iter()
        .fold(Vec3::ZERO, |sum, &(m, p)| sum + p * (m / mass));
    let inertia = points.iter().fold(SymMat3::ZERO, |sum, &(m, p)| {
        let r = p - center;
        sum + SymMat3 {
            xx: r.y * r.y + r.z * r.z,
            yy: r.x * r.x + r.z * r.z,
            zz: r.x * r.x + r.y * r.y,
            xy: -r.x * r.y,
            xz: -r.x * r.z,
            yz: -r.y * r.z,
        } * m
    });
    RigidInertia::new(mass, center, inertia).unwrap()
}

fn size(angular: Vec3, linear: Vec3) -> f64 {
    angular.norm() + linear.norm()
}

/// Cuánto puede agrandar un vector una transformación.
fn reach(transform: Transform) -> f64 {
    1.0 + transform.translation.norm()
}

#[track_caller]
fn assert_vec(actual: Vec3, expected: Vec3, tolerance: f64) {
    let error = (actual - expected).norm();
    assert!(
        error <= tolerance,
        "{actual:?} != {expected:?}: error {error:e}, tolerance {tolerance:e}"
    );
}

#[track_caller]
fn assert_motion(actual: MotionVec, expected: MotionVec, tolerance: f64) {
    assert_vec(actual.angular, expected.angular, tolerance);
    assert_vec(actual.linear, expected.linear, tolerance);
}

#[track_caller]
fn assert_force(actual: ForceVec, expected: ForceVec, tolerance: f64) {
    assert_vec(actual.angular, expected.angular, tolerance);
    assert_vec(actual.linear, expected.linear, tolerance);
}

#[track_caller]
fn assert_scalar(actual: f64, expected: f64, tolerance: f64) {
    let error = (actual - expected).abs();
    assert!(
        error <= tolerance,
        "{actual} != {expected}: error {error:e}, tolerance {tolerance:e}"
    );
}

#[track_caller]
fn assert_rotation(actual: Rotation, expected: Rotation) {
    for (a, b) in actual.matrix().rows.into_iter().zip(expected.matrix().rows) {
        assert_vec(a, b, ROUNDING);
    }
}

proptest! {
    // --- Rotaciones ---

    #[test]
    fn rotating_keeps_lengths_and_handedness(q in quat(), a in vec3(10.0), b in vec3(10.0)) {
        let r = q.to_rotation();
        assert_scalar((r * a).norm(), a.norm(), ROUNDING * a.norm());
        assert_vec((r * a).cross(r * b), r * a.cross(b), ROUNDING * a.norm() * b.norm());
    }

    #[test]
    fn quaternions_compose_like_matrices(a in quat(), b in quat()) {
        assert_rotation((a * b).to_rotation(), a.to_rotation() * b.to_rotation());
        assert_rotation((a * a.inverse()).to_rotation(), Rotation::IDENTITY);
    }

    #[test]
    fn inverse_rotation_undoes(q in quat(), a in vec3(10.0)) {
        let r = q.to_rotation();
        assert_vec(r.inverse() * (r * a), a, ROUNDING * a.norm());
        assert_vec(r.inverse_mul(r * a), a, ROUNDING * a.norm());
        assert_rotation(q.inverse().to_rotation(), r.inverse());
    }

    // --- Transformaciones ---

    #[test]
    fn transforming_and_undoing_gives_the_same(x in transform(), p in vec3(10.0), m in motion(), f in force()) {
        let scale = ROUNDING * reach(x) * reach(x);
        assert_vec(x.point_to_child(x.point_to_parent(p)), p, scale * (1.0 + p.norm()));
        assert_motion(x.motion_to_child(x.motion_to_parent(m)), m, scale * size(m.angular, m.linear));
        assert_force(x.force_to_child(x.force_to_parent(f)), f, scale * size(f.angular, f.linear));
    }

    #[test]
    fn inverse_swaps_parent_and_child(x in transform(), p in vec3(10.0), m in motion(), f in force()) {
        let scale = ROUNDING * reach(x) * reach(x);
        let inverse = x.inverse();
        assert_vec(inverse.point_to_parent(p), x.point_to_child(p), scale * (1.0 + p.norm()));
        assert_motion(inverse.motion_to_parent(m), x.motion_to_child(m), scale * size(m.angular, m.linear));
        assert_force(inverse.force_to_parent(f), x.force_to_child(f), scale * size(f.angular, f.linear));
    }

    #[test]
    fn chaining_is_applying_one_after_the_other(
        a in transform(), b in transform(), p in vec3(10.0), m in motion(), f in force()
    ) {
        let scale = ROUNDING * reach(a) * reach(b);
        let both = a * b;
        assert_vec(both.point_to_parent(p), a.point_to_parent(b.point_to_parent(p)), scale * (1.0 + p.norm()));
        assert_motion(
            both.motion_to_parent(m),
            a.motion_to_parent(b.motion_to_parent(m)),
            scale * size(m.angular, m.linear),
        );
        assert_force(
            both.force_to_parent(f),
            a.force_to_parent(b.force_to_parent(f)),
            scale * size(f.angular, f.linear),
        );
    }

    #[test]
    fn power_does_not_depend_on_the_frame(x in transform(), m in motion(), f in force()) {
        let tolerance = ROUNDING * reach(x) * reach(x) * size(m.angular, m.linear) * size(f.angular, f.linear);
        assert_scalar(x.motion_to_parent(m).dot(x.force_to_parent(f)), m.dot(f), tolerance);
        assert_scalar(x.motion_to_child(m).dot(x.force_to_child(f)), m.dot(f), tolerance);
    }

    /// Fija el significado de la convención: un punto del cuerpo va igual de rápido se mire desde
    /// donde se mire. Con el orden, el signo o el sentido cambiados, falla.
    #[test]
    fn a_point_of_the_body_moves_the_same_in_both_frames(x in transform(), m in motion(), p in vec3(10.0)) {
        let seen_from_parent = x.motion_to_parent(m).velocity_at(x.point_to_parent(p));
        let tolerance = ROUNDING * reach(x) * (1.0 + p.norm()) * size(m.angular, m.linear);
        assert_vec(seen_from_parent, x.rotation * m.velocity_at(p), tolerance);
    }

    #[test]
    fn a_push_is_the_same_push_in_both_frames(x in transform(), f in vec3(10.0), p in vec3(10.0)) {
        let expected = ForceVec::at_point(x.rotation * f, x.point_to_parent(p));
        let tolerance = ROUNDING * reach(x) * (1.0 + p.norm()) * f.norm();
        assert_force(x.force_to_parent(ForceVec::at_point(f, p)), expected, tolerance);
    }

    #[test]
    fn a_push_gives_its_force_times_the_speed_of_the_point(m in motion(), f in vec3(10.0), p in vec3(10.0)) {
        let tolerance = ROUNDING * (1.0 + p.norm()) * f.norm() * size(m.angular, m.linear);
        assert_scalar(m.dot(ForceVec::at_point(f, p)), f.dot(m.velocity_at(p)), tolerance);
    }

    // --- Productos vectoriales ---

    /// Un vector pegado a un cuerpo que se mueve cambia según el producto vectorial: se compara con
    /// la derivada numérica de moverlo de verdad.
    #[test]
    fn cross_products_are_the_derivative_of_being_carried(
        angular in vec3(1.0), linear in vec3(1.0),
        a in vec3(1.0), b in vec3(1.0),
    ) {
        const H: f64 = 1e-4;
        // La diferencia centrada se equivoca en H²/6 por la tercera derivada. Con todo por debajo de
        // √3, esa derivada no llega a 4 · 3² = 36, así que el error no pasa de 6e-8; el redondeo,
        // EPSILON / H, queda muy por debajo.
        const TOLERANCE: f64 = 6e-8;
        let velocity = MotionVec::new(angular, linear);
        let pose = |t: f64| Transform::new(
            UnitQuat::from_rotation_vector(angular * t).to_rotation(),
            linear * t,
        );
        let m = MotionVec::new(a, b);
        let slope = (pose(H).motion_to_parent(m) - pose(-H).motion_to_parent(m)) * (0.5 / H);
        assert_motion(velocity.cross_motion(m), slope, TOLERANCE);
        let f = ForceVec::new(a, b);
        let slope = (pose(H).force_to_parent(f) - pose(-H).force_to_parent(f)) * (0.5 / H);
        assert_force(velocity.cross_force(f), slope, TOLERANCE);
    }

    #[test]
    fn being_carried_together_does_not_change_the_power(v in motion(), m in motion(), f in force()) {
        let tolerance = ROUNDING
            * size(v.angular, v.linear) * size(m.angular, m.linear) * size(f.angular, f.linear);
        assert_scalar(v.cross_motion(m).dot(f), -m.dot(v.cross_force(f)), tolerance);
    }

    // --- Inercias ---

    #[test]
    fn momentum_and_energy_are_those_of_the_points(points in points(), v in motion()) {
        let inertia = body(&points);
        let mut momentum = ForceVec::ZERO;
        let mut energy = 0.0;
        for &(m, p) in &points {
            let speed = v.velocity_at(p);
            momentum += ForceVec::at_point(speed * m, p);
            energy += 0.5 * m * speed.norm_squared();
        }
        // Los puntos están a menos de 2√3 del origen: 5 acota 1 + distancia.
        let scale = ROUNDING * inertia.mass() * 25.0 * size(v.angular, v.linear);
        assert_force(inertia * v, momentum, scale);
        assert_scalar(inertia.kinetic_energy(v), energy, scale * size(v.angular, v.linear));
    }

    #[test]
    fn a_moved_inertia_is_that_of_the_moved_points(x in transform(), points in points(), v in motion()) {
        let moved: Vec<_> = points.iter().map(|&(m, p)| (m, x.point_to_parent(p))).collect();
        let expected = body(&moved);
        let actual = x.inertia_to_parent(body(&points));
        let arm = reach(x) + 5.0;
        let tolerance = ROUNDING * expected.mass() * arm * arm * size(v.angular, v.linear);
        assert_scalar(actual.mass(), expected.mass(), ROUNDING * expected.mass());
        assert_force(actual * v, expected * v, tolerance);
    }

    #[test]
    fn adding_inertias_joins_the_bodies(a in points(), b in points(), v in motion()) {
        let together: Vec<_> = a.iter().chain(&b).copied().collect();
        let mut sum = body(&a);
        sum += body(&b);
        let tolerance = ROUNDING * sum.mass() * 25.0 * size(v.angular, v.linear);
        assert_force(sum * v, body(&together) * v, tolerance);
    }
}
