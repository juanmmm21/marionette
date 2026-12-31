//! La inercia articulada, contra lo que significa y no contra su fórmula.
#![allow(clippy::unwrap_used)]

use mn_math::{
    ArticulatedInertia, ForceVec, MotionVec, RigidInertia, SymMat3, Transform, UnitQuat, UnitVec3,
    Vec3,
};
use proptest::prelude::*;

/// Como en `properties.rs`, con las decenas de operaciones de encadenar varias de 6×6.
const ROUNDING: f64 = 64.0 * f64::EPSILON;

fn vec3(limit: f64) -> impl Strategy<Value = Vec3> {
    let range = -limit..limit;
    (range.clone(), range.clone(), range).prop_map(|(x, y, z)| Vec3::new(x, y, z))
}

fn motion() -> impl Strategy<Value = MotionVec> {
    (vec3(1.0), vec3(1.0)).prop_map(|(angular, linear)| MotionVec::new(angular, linear))
}

fn transform() -> impl Strategy<Value = Transform> {
    (vec3(3.0), vec3(1.0)).prop_map(|(rotation, translation)| {
        Transform::new(
            UnitQuat::from_rotation_vector(rotation).to_rotation(),
            translation,
        )
    })
}

fn body() -> impl Strategy<Value = RigidInertia> {
    let moment = 0.5..0.9f64;
    (
        0.5..2.0f64,
        vec3(0.5),
        moment.clone(),
        moment.clone(),
        moment,
    )
        .prop_map(|(mass, center, xx, yy, zz)| {
            RigidInertia::new(mass, center, SymMat3::diagonal(xx, yy, zz)).unwrap()
        })
}

fn hinge() -> impl Strategy<Value = MotionVec> {
    vec3(1.0)
        .prop_filter_map("a direction needs a length", |v| UnitVec3::new(v).ok())
        .prop_map(|axis| MotionVec::new(axis.get(), Vec3::ZERO))
}

fn release(inertia: ArticulatedInertia, axis: MotionVec) -> ArticulatedInertia {
    let force = inertia * axis;
    inertia.released(force, axis.dot(force))
}

/// Un cuerpo con otro colgado de una bisagra: ya no se parece a un sólido rígido.
fn articulated() -> impl Strategy<Value = ArticulatedInertia> {
    (body(), body(), hinge(), transform()).prop_map(|(parent, child, axis, pose)| {
        ArticulatedInertia::from(parent) + release(child.into(), axis).to_parent(pose)
    })
}

fn force_size(force: ForceVec) -> f64 {
    force.angular.norm() + force.linear.norm()
}

fn motion_size(motion: MotionVec) -> f64 {
    motion.angular.norm() + motion.linear.norm()
}

/// Cota de lo que puede agrandar un movimiento de tamaño uno.
fn size(inertia: ArticulatedInertia) -> f64 {
    inertia.to_rows().iter().flatten().map(|x| x.abs()).sum()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(5000))]

    #[test]
    fn a_rigid_body_keeps_its_inertia(body in body(), motion in motion()) {
        let inertia = ArticulatedInertia::from(body);
        let error = inertia * motion - body * motion;
        prop_assert!(force_size(error) <= ROUNDING * size(inertia));
    }

    #[test]
    fn two_bodies_need_the_force_of_both(
        first in articulated(),
        second in articulated(),
        motion in motion(),
    ) {
        let mut both = first;
        both += second;
        let error = both * motion - (first * motion + second * motion);
        prop_assert!(force_size(error) <= ROUNDING * (size(first) + size(second)));
    }

    #[test]
    fn moving_it_is_moving_what_goes_in_and_out(
        inertia in articulated(),
        pose in transform(),
        motion in motion(),
    ) {
        let moved = inertia.to_parent(pose);
        let expected = pose.force_to_parent(inertia * pose.motion_to_child(motion));
        let reach = 1.0 + pose.translation.norm();
        let tolerance = ROUNDING * size(inertia) * reach * reach * motion_size(motion);
        prop_assert!(force_size(moved * motion - expected) <= tolerance);
    }

    /// Empujar el cuerpo dejando libre el eje es lo mismo que empujarlo entero y añadir en el eje el
    /// movimiento que deja su esfuerzo en cero.
    #[test]
    fn a_released_axis_carries_no_effort(
        inertia in articulated(),
        axis in hinge(),
        motion in motion(),
    ) {
        let released = release(inertia, axis);
        let tolerance = ROUNDING * size(inertia) * motion_size(motion);
        let force = released * motion;
        prop_assert!(axis.dot(force).abs() <= tolerance);
        let slip = -axis.dot(inertia * motion) / axis.dot(inertia * axis);
        let expected = inertia * (motion + axis * slip);
        // Lo que cede puede ser mayor que lo que se mueve: su redondeo también cuenta.
        let tolerance = tolerance + ROUNDING * size(inertia) * slip.abs();
        prop_assert!(force_size(force - expected) <= tolerance);
    }

    #[test]
    fn rows_are_the_same_matrix(inertia in articulated(), motion in motion()) {
        let MotionVec { angular: w, linear: v } = motion;
        let input = [w.x, w.y, w.z, v.x, v.y, v.z];
        let rows = inertia.to_rows();
        let out = rows.map(|row| row.iter().zip(input).map(|(a, b)| a * b).sum::<f64>());
        let expected = inertia * motion;
        let error = ForceVec::new(
            Vec3::new(out[0], out[1], out[2]),
            Vec3::new(out[3], out[4], out[5]),
        ) - expected;
        prop_assert!(force_size(error) <= ROUNDING * size(inertia));
        for (r, row) in rows.iter().enumerate() {
            for (c, entry) in row.iter().enumerate() {
                prop_assert_eq!(*entry, rows[c][r]);
            }
        }
    }

    /// Resolver y volver a multiplicar: el error es redondeo de lo que se multiplica.
    #[test]
    fn solving_finds_the_motion_that_needs_the_force(
        inertia in articulated(),
        angular in vec3(1.0),
        linear in vec3(1.0),
    ) {
        let force = ForceVec::new(angular, linear);
        let motion = inertia.solve(force).unwrap();
        let tolerance = ROUNDING * size(inertia) * motion_size(motion);
        prop_assert!(force_size(inertia * motion - force) <= tolerance);
    }
}

#[test]
fn what_cannot_resist_has_no_solution() {
    let push = ForceVec::new(Vec3::X, Vec3::X);
    // Una masa puntual gira sin esfuerzo.
    let point = RigidInertia::new(1.0, Vec3::ZERO, SymMat3::ZERO).unwrap();
    assert_eq!(ArticulatedInertia::from(point).solve(push), None);
    // Montada en una corredera vertical, una bola sube sin esfuerzo.
    let ball = RigidInertia::new(1.0, Vec3::ZERO, SymMat3::diagonal(1.0, 1.0, 1.0)).unwrap();
    let slider = MotionVec::new(Vec3::ZERO, Vec3::Z);
    assert_eq!(release(ball.into(), slider).solve(push), None);
    let huge = RigidInertia::new(1.0, Vec3::ZERO, SymMat3::diagonal(5e307, 5e307, 5e307)).unwrap();
    let infinite = [huge; 3]
        .into_iter()
        .fold(ArticulatedInertia::from(huge), |sum, body| {
            sum + body.into()
        });
    assert_eq!(infinite.solve(push), None);
}

#[test]
fn a_vector_is_finite_only_if_both_halves_are() {
    let bad = Vec3::new(0.0, f64::NAN, 0.0);
    assert!(MotionVec::new(Vec3::X, Vec3::Y).is_finite());
    assert!(!MotionVec::new(bad, Vec3::Y).is_finite());
    assert!(!MotionVec::new(Vec3::X, bad).is_finite());
    assert!(ForceVec::new(Vec3::X, Vec3::Y).is_finite());
    assert!(!ForceVec::new(bad, Vec3::Y).is_finite());
    assert!(!ForceVec::new(Vec3::X, bad).is_finite());
}
