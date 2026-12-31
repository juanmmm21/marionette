//! Casos con el resultado escrito a mano, y los datos que hay que rechazar.
#![allow(clippy::unwrap_used)]

use std::f64::consts::{FRAC_PI_2, PI};

use mn_math::{
    ForceVec, MathError, MotionVec, RigidInertia, Rotation, SymMat3, Transform, UnitQuat, UnitVec3,
    Vec3,
};

#[track_caller]
fn assert_close(actual: Vec3, expected: Vec3) {
    // Valores en torno a 1 y pocas operaciones: basta con unas unidades de redondeo.
    assert!(
        (actual - expected).norm() <= 16.0 * f64::EPSILON,
        "{actual:?} != {expected:?}"
    );
}

#[test]
fn a_quarter_turn_follows_the_right_hand() {
    for (axis, from, to) in [
        (UnitVec3::X, Vec3::Y, Vec3::Z),
        (UnitVec3::Y, Vec3::Z, Vec3::X),
        (UnitVec3::Z, Vec3::X, Vec3::Y),
    ] {
        assert_close(Rotation::from_axis_angle(axis, FRAC_PI_2) * from, to);
        assert_close(Rotation::from_axis_angle(-axis, FRAC_PI_2) * to, from);
        let quat = UnitQuat::from_rotation_vector(axis.get() * FRAC_PI_2);
        assert_close(quat.to_rotation() * from, to);
    }
}

#[test]
fn axis_angle_and_rotation_vector_agree_on_a_slanted_axis() {
    let axis = UnitVec3::new(Vec3::new(1.0, -2.0, 3.0)).unwrap();
    // A los dos lados de donde cambia la fórmula para ángulos pequeños, y más allá de media vuelta.
    for angle in [0.0, 1e-9, 1.9e-4, 2.1e-4, 1.0, PI, 5.0] {
        let expected = Rotation::from_axis_angle(axis, angle).matrix();
        let actual = UnitQuat::from_rotation_vector(axis.get() * angle)
            .to_rotation()
            .matrix();
        for (a, b) in actual.rows.into_iter().zip(expected.rows) {
            assert_close(a, b);
        }
    }
}

#[test]
fn a_million_steps_leave_a_rotation() {
    let step = UnitQuat::from_rotation_vector(Vec3::new(0.01, 0.02, -0.015));
    let turned = (0..1_000_000).fold(UnitQuat::IDENTITY, |q, _| q * step);
    let norm: f64 = turned.components().iter().map(|c| c * c).sum();
    assert!((norm - 1.0).abs() <= 4.0 * f64::EPSILON, "{norm}");
}

#[test]
fn directions_and_quaternions_are_normalized_at_any_scale() {
    for scale in [1e-320, 1e-200, 1.0, 1e200, 1e308] {
        let axis = UnitVec3::new(Vec3::new(scale, 0.0, -scale)).unwrap();
        let half = 0.5f64.sqrt();
        assert_close(axis.get(), Vec3::new(half, 0.0, -half));
        let [w, x, y, z] = UnitQuat::new(scale, scale, -scale, scale)
            .unwrap()
            .components();
        assert_close(Vec3::new(x, y, z), Vec3::new(0.5, -0.5, 0.5));
        assert_close(Vec3::new(w, 0.0, 0.0), Vec3::new(0.5, 0.0, 0.0));
    }
}

#[test]
fn directions_and_quaternions_reject_nonsense() {
    for bad in [0.0, f64::NAN, f64::INFINITY] {
        for place in [Vec3::X, Vec3::Y, Vec3::Z] {
            // `0 * inf` también es NaN, así que cada componente se pone a mano.
            let pick = |unit: f64| if unit == 1.0 { bad } else { 0.0 };
            let v = Vec3::new(pick(place.x), pick(place.y), pick(place.z));
            assert_eq!(UnitVec3::new(v), Err(MathError::InvalidDirection));
            assert_eq!(
                UnitQuat::new(0.0, v.x, v.y, v.z),
                Err(MathError::InvalidQuaternion)
            );
        }
        assert_eq!(
            UnitQuat::new(bad, 0.0, 0.0, 0.0),
            Err(MathError::InvalidQuaternion)
        );
    }
}

/// La punta de un brazo de un metro que gira a 1 rad/s: el caso con el que se entiende el convenio.
#[test]
fn the_tip_of_a_spinning_arm() {
    let tip = Transform::new(Rotation::from_axis_angle(UnitVec3::Z, FRAC_PI_2), Vec3::X);
    let spin = MotionVec::new(Vec3::Z, Vec3::ZERO);
    // La punta va hacia +Y del padre, que es el +X del marco de la punta.
    let seen_at_tip = tip.motion_to_child(spin);
    assert_close(seen_at_tip.angular, Vec3::Z);
    assert_close(seen_at_tip.linear, Vec3::X);
    // Un newton hacia ese lado hace un newton metro en el hombro.
    let push = tip.force_to_parent(ForceVec::new(Vec3::ZERO, Vec3::X));
    assert_close(push.angular, Vec3::Z);
    assert_close(push.linear, Vec3::Y);
}

#[test]
fn a_rod_weighs_more_from_its_end() {
    // Varilla de 3 kg y 2 m a lo largo de X: m l²/12 = 1 en el centro, m l²/3 = 4 en el extremo.
    let rod = RigidInertia::new(3.0, Vec3::X, SymMat3::diagonal(0.0, 1.0, 1.0)).unwrap();
    assert_eq!(rod.mass(), 3.0);
    assert_eq!(rod.first_moment(), Vec3::new(3.0, 0.0, 0.0));
    assert_eq!(rod.rotational(), SymMat3::diagonal(0.0, 4.0, 4.0));
    let spin = MotionVec::new(Vec3::Z, Vec3::ZERO);
    assert_eq!(rod.kinetic_energy(spin), 2.0);
}

#[test]
fn limit_shapes_are_accepted_in_any_orientation() {
    let slanted = Rotation::from_axis_angle(UnitVec3::new(Vec3::new(1.0, 2.0, -0.5)).unwrap(), 0.7);
    // Punto, varilla, placa y esfera, también con tamaños de tornillo y de edificio.
    for shape in [
        SymMat3::ZERO,
        SymMat3::diagonal(0.0, 1.0, 1.0),
        SymMat3::diagonal(1.0, 2.0, 3.0),
        SymMat3::diagonal(1.0, 1.0, 1.0),
    ] {
        for scale in [1e-12, 1.0, 1e12] {
            let inertia = (shape * scale).congruence(slanted.matrix());
            assert!(
                RigidInertia::new(1.0, Vec3::ZERO, inertia).is_ok(),
                "{inertia:?}"
            );
        }
    }
}

#[test]
fn impossible_inertias_are_rejected() {
    let slanted = Rotation::from_axis_angle(UnitVec3::new(Vec3::new(1.0, 2.0, -0.5)).unwrap(), 0.7);
    for shape in [
        // Pasada por una millonésima: lejos del redondeo, y ya no hay cuerpo que la tenga.
        SymMat3::diagonal(1.0, 1.0, 2.000_001),
        SymMat3::diagonal(1.0, 2.000_001, 1.0),
        SymMat3::diagonal(2.000_001, 1.0, 1.0),
        SymMat3::diagonal(-1.0, 1.0, 1.0),
        SymMat3::diagonal(-1.0, -1.0, -1.0),
        SymMat3::diagonal(1.0, -1.0, 0.0),
        SymMat3::diagonal(0.0, 0.0, 1.0),
    ] {
        for inertia in [shape, shape.congruence(slanted.matrix())] {
            assert_eq!(
                RigidInertia::new(1.0, Vec3::ZERO, inertia),
                Err(MathError::ImpossibleInertia),
                "{inertia:?}"
            );
        }
    }
    // Una placa no tiene grosor, así que el determinante es cero diga lo que diga el producto de
    // inercia: solo lo ve el menor de su plano.
    for inertia in [
        SymMat3 {
            xy: 1.2,
            ..SymMat3::diagonal(1.0, 1.0, 2.0)
        },
        SymMat3 {
            xz: 1.2,
            ..SymMat3::diagonal(1.0, 2.0, 1.0)
        },
        SymMat3 {
            yz: 1.2,
            ..SymMat3::diagonal(2.0, 1.0, 1.0)
        },
    ] {
        assert_eq!(
            RigidInertia::new(1.0, Vec3::ZERO, inertia),
            Err(MathError::ImpossibleInertia),
            "{inertia:?}"
        );
    }
    // Diagonal correcta y productos de inercia que no caben en ella.
    let ball = SymMat3::diagonal(1.0, 1.0, 1.0);
    for inertia in [
        SymMat3 { xy: 0.6, ..ball },
        SymMat3 { xz: 0.6, ..ball },
        SymMat3 { yz: 0.6, ..ball },
        // Aquí cada pareja cabe por separado y solo el determinante lo ve.
        SymMat3 {
            xy: 0.4,
            xz: 0.4,
            yz: 0.4,
            ..ball
        },
    ] {
        assert_eq!(
            RigidInertia::new(1.0, Vec3::ZERO, inertia),
            Err(MathError::ImpossibleInertia),
            "{inertia:?}"
        );
    }
}

#[test]
fn bodies_with_bad_numbers_are_rejected() {
    let ball = SymMat3::diagonal(1.0, 1.0, 1.0);
    for mass in [0.0, -1.0, f64::INFINITY] {
        assert_eq!(
            RigidInertia::new(mass, Vec3::ZERO, ball),
            Err(MathError::InvalidMass(mass))
        );
    }
    // NaN no es igual a sí mismo: se mira solo la variante.
    assert!(matches!(
        RigidInertia::new(f64::NAN, Vec3::ZERO, ball),
        Err(MathError::InvalidMass(_))
    ));
    // El segundo es finito, pero su distancia al cuadrado no.
    for x in [f64::NAN, 1e200] {
        assert_eq!(
            RigidInertia::new(1.0, Vec3::new(x, 0.0, 0.0), ball),
            Err(MathError::InvalidCenterOfMass)
        );
    }
    // El segundo es finito, pero su traza no.
    for inertia in [
        SymMat3 {
            yz: f64::NAN,
            ..ball
        },
        SymMat3::diagonal(1e308, 1e308, 1e308),
    ] {
        assert_eq!(
            RigidInertia::new(1.0, Vec3::ZERO, inertia),
            Err(MathError::NonFiniteInertia)
        );
    }
}

#[test]
fn a_pose_is_finite_only_if_both_halves_are() {
    let turned = Rotation::from_axis_angle(UnitVec3::X, 1.0);
    let broken = Rotation::from_axis_angle(UnitVec3::X, f64::NAN);
    let far = Vec3::new(0.0, f64::INFINITY, 0.0);
    assert!(turned.is_finite());
    assert!(!broken.is_finite());
    assert!(Transform::new(turned, Vec3::X).is_finite());
    assert!(!Transform::new(broken, Vec3::X).is_finite());
    assert!(!Transform::new(turned, far).is_finite());
}

#[test]
fn a_denser_body_weighs_more_everywhere() {
    let body = |mass: f64| {
        RigidInertia::new(
            mass,
            Vec3::new(0.1, -0.2, 0.3),
            SymMat3::diagonal(0.3, 0.2, 0.4) * mass,
        )
    };
    let twice = body(1.0).unwrap().scaled(2.0).unwrap();
    let expected = body(2.0).unwrap();
    // Una multiplicación más o menos.
    assert!((twice.mass() - 2.0).abs() < 1e-15);
    assert!((twice.first_moment() - expected.first_moment()).norm() < 1e-15);
    let apart = (twice.rotational() + expected.rotational() * -1.0) * Vec3::new(1.0, 2.0, 3.0);
    assert!(apart.norm() < 1e-14);
    for factor in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            body(1.0).unwrap().scaled(factor),
            Err(MathError::InvalidMass(_))
        ));
    }
    // La masa cabe, pero lo demás ya no.
    let far = RigidInertia::new(1.0, Vec3::X * 1e150, SymMat3::ZERO).unwrap();
    assert_eq!(far.scaled(1e100), Err(MathError::NonFiniteInertia));
}
