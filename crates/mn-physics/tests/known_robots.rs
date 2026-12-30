//! Robots cuya aceleración se sabe escribir a mano, y lo que se rechaza.
#![allow(clippy::unwrap_used)]

use mn_math::{ForceVec, MotionVec, RigidInertia, Rotation, SymMat3, Transform, UnitVec3, Vec3};
use mn_model::{Base, JointKind, JointLimits, JointSpec, LinkSpec, Model, ModelSpec};
use mn_physics::{Acceleration, Dynamics, DynamicsError, Efforts, Loads, MassMatrix, State};

const GRAVITY: Vec3 = Vec3::new(0.0, 0.0, -9.81);
/// Unas decenas de operaciones con números de hasta unas decenas.
const TOLERANCE: f64 = 1e-13;

const HINGE: JointKind = JointKind::Revolute {
    axis: UnitVec3::Y,
    limits: JointLimits::UNLIMITED,
};
const SLIDER: JointKind = JointKind::Prismatic {
    axis: UnitVec3::Z,
    limits: JointLimits::UNLIMITED,
};

fn body(mass: f64, center: Vec3, moment: f64) -> RigidInertia {
    RigidInertia::new(mass, center, SymMat3::diagonal(moment, moment, moment)).unwrap()
}

/// Eslabones en fila, cada uno a `offset` del anterior. La base se llama `base`.
fn chain(
    base: Base,
    base_inertia: RigidInertia,
    links: &[(&str, JointKind, Vec3, RigidInertia)],
) -> Model {
    let mut spec = ModelSpec {
        name: "chain".to_owned(),
        base,
        links: vec![LinkSpec {
            name: "base".to_owned(),
            inertia: base_inertia,
        }],
        joints: Vec::new(),
    };
    for &(name, kind, offset, inertia) in links {
        let parent = spec.links.last().unwrap().name.clone();
        spec.joints.push(JointSpec {
            name: format!("{name} joint"),
            parent,
            child: name.to_owned(),
            origin: Transform::new(Rotation::IDENTITY, offset),
            kind,
        });
        spec.links.push(LinkSpec {
            name: name.to_owned(),
            inertia,
        });
    }
    Model::new(&spec).unwrap()
}

const BOLTED: Base = Base::Fixed(Transform::IDENTITY);

fn pendulum() -> Model {
    let bob = body(2.0, Vec3::Z * -0.5, 0.1);
    chain(BOLTED, RigidInertia::ZERO, &[("bob", HINGE, Vec3::Z, bob)])
}

fn forward(
    model: &Model,
    state: &State,
    loads: &Loads,
    efforts: &[f64],
) -> Result<Acceleration, DynamicsError> {
    let mut result = Acceleration::new(model);
    Dynamics::new(model.clone()).forward(state, loads, efforts, &mut result)?;
    Ok(result)
}

fn inverse(
    model: &Model,
    state: &State,
    loads: &Loads,
    acceleration: &Acceleration,
) -> Result<Efforts, DynamicsError> {
    let mut result = Efforts::new(model);
    Dynamics::new(model.clone()).inverse(state, loads, acceleration, &mut result)?;
    Ok(result)
}

fn mass_matrix(model: &Model, state: &State) -> Result<MassMatrix, DynamicsError> {
    let mut result = MassMatrix::new(model);
    Dynamics::new(model.clone()).mass_matrix(state, &mut result)?;
    Ok(result)
}

#[track_caller]
fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= TOLERANCE,
        "{actual} != {expected}"
    );
}

#[test]
fn a_pendulum_swings_back_with_its_weight() {
    let model = pendulum();
    let loads = Loads::new(&model, GRAVITY);
    let mut state = State::new(&model);
    // La velocidad no cambia nada: tira del eje, no lo gira.
    state.velocities[0] = 3.0;
    for angle in [-2.0, -0.3, 0.0, 0.7, 3.0f64] {
        state.positions[0] = angle;
        let found = forward(&model, &state, &loads, &[0.4]).unwrap();
        let expected = (0.4 - 2.0 * 9.81 * 0.5 * angle.sin()) / (0.1 + 2.0 * 0.5 * 0.5);
        assert_close(found.joints[0], expected);
        assert_eq!(found.base, MotionVec::ZERO);
    }
}

/// Brazo plano de dos eslabones, con las ecuaciones de cualquier libro. Los ángulos se miden desde la
/// vertical hacia abajo y el segundo es relativo al primero.
#[test]
fn a_two_link_arm_matches_its_equations() {
    let (m1, m2, length, c1, c2, i1, i2) = (1.5, 0.8, 0.6, 0.25, 0.2, 0.03, 0.01);
    let model = chain(
        BOLTED,
        RigidInertia::ZERO,
        &[
            ("upper", HINGE, Vec3::ZERO, body(m1, Vec3::Z * -c1, i1)),
            (
                "lower",
                HINGE,
                Vec3::Z * -length,
                body(m2, Vec3::Z * -c2, i2),
            ),
        ],
    );
    let (q1, q2, v1, v2, a1, a2) = (0.4f64, -1.1f64, 1.3, -2.0, 0.7, 3.0);
    let mut state = State::new(&model);
    state.positions = vec![q1, q2];
    state.velocities = vec![v1, v2];
    let loads = Loads::new(&model, GRAVITY);

    let h22 = i2 + m2 * c2 * c2;
    let h12 = h22 + m2 * length * c2 * q2.cos();
    let h11 = i1 + m1 * c1 * c1 + h22 + m2 * (length * length + 2.0 * length * c2 * q2.cos());
    let coriolis = m2 * length * c2 * q2.sin();
    let g2 = 9.81 * m2 * c2 * (q1 + q2).sin();
    let g1 = 9.81 * (m1 * c1 + m2 * length) * q1.sin() + g2;
    let t1 = h11 * a1 + h12 * a2 - coriolis * (2.0 * v1 * v2 + v2 * v2) + g1;
    let t2 = h12 * a1 + h22 * a2 + coriolis * v1 * v1 + g2;

    let matrix = mass_matrix(&model, &state).unwrap();
    assert_eq!((matrix.size(), matrix.base_size()), (2, 0));
    assert_close(matrix.row(0)[0], h11);
    assert_close(matrix.row(0)[1], h12);
    assert_close(matrix.row(1)[1], h22);

    let mut wanted = Acceleration::new(&model);
    wanted.joints = vec![a1, a2];
    let efforts = inverse(&model, &state, &loads, &wanted).unwrap();
    assert_close(efforts.joints[0], t1);
    assert_close(efforts.joints[1], t2);

    let found = forward(&model, &state, &loads, &[t1, t2]).unwrap();
    // Aquí se divide por el momento de inercia, de centésimas.
    assert!((found.joints[0] - a1).abs() < 100.0 * TOLERANCE);
    assert!((found.joints[1] - a2).abs() < 100.0 * TOLERANCE);
}

#[test]
fn a_slider_lifts_and_its_bolts_hold_the_weight() {
    let model = chain(
        BOLTED,
        body(3.0, Vec3::ZERO, 0.1),
        &[("cart", SLIDER, Vec3::X, body(2.0, Vec3::ZERO, 0.1))],
    );
    let state = State::new(&model);
    let loads = Loads::new(&model, GRAVITY);
    let found = forward(&model, &state, &loads, &[30.0]).unwrap();
    assert_close(found.joints[0], 30.0 / 2.0 - 9.81);

    let held = inverse(&model, &state, &loads, &Acceleration::new(&model)).unwrap();
    assert_close(held.joints[0], 2.0 * 9.81);
    assert_close(held.base.linear.z, 5.0 * 9.81);
    // El carro está a un metro en X: su peso vuelca la base alrededor de -Y.
    assert_close(held.base.angular.y, -2.0 * 9.81);
}

#[test]
fn a_loose_robot_falls_without_moving_its_joints() {
    let model = chain(
        Base::Floating,
        body(1.0, Vec3::X * 0.1, 0.1),
        &[("arm", HINGE, Vec3::X, body(1.0, Vec3::X * 0.3, 0.1))],
    );
    let mut state = State::new(&model);
    state.positions[0] = 0.8;
    let base = state.base.as_mut().unwrap();
    base.orientation = mn_math::UnitQuat::from_rotation_vector(Vec3::new(1.0, -0.4, 0.3));
    let down = base.orientation.to_rotation().inverse_mul(GRAVITY);
    let found = forward(&model, &state, &Loads::new(&model, GRAVITY), &[0.0]).unwrap();
    assert_close(found.joints[0], 0.0);
    assert_close(found.base.angular.norm(), 0.0);
    assert_close((found.base.linear - down).norm(), 0.0);
}

/// Ecuaciones de Euler, y el origen de la aceleración espacial: con el centro en el origen y sin
/// fuerzas, `a + ω × v` es cero.
#[test]
fn a_spinning_body_follows_euler() {
    let inertia = RigidInertia::new(2.0, Vec3::ZERO, SymMat3::diagonal(0.3, 0.4, 0.5)).unwrap();
    let model = chain(Base::Floating, inertia, &[]);
    let mut state = State::new(&model);
    let (w, v) = (Vec3::new(1.0, 2.0, -3.0), Vec3::new(0.5, -1.0, 2.0));
    state.base.as_mut().unwrap().velocity = MotionVec::new(w, v);
    let found = forward(&model, &state, &Loads::new(&model, Vec3::ZERO), &[]).unwrap();
    assert_close(found.base.angular.x, (0.4 - 0.5) * w.y * w.z / 0.3);
    assert_close(found.base.angular.y, (0.5 - 0.3) * w.z * w.x / 0.4);
    assert_close(found.base.angular.z, (0.3 - 0.4) * w.x * w.y / 0.5);
    assert_close((found.base.linear + w.cross(v)).norm(), 0.0);
}

fn non_finite<T>(what: &'static str, link: &str) -> Result<T, DynamicsError> {
    Err(DynamicsError::NonFinite {
        what,
        link: link.to_owned(),
    })
}

#[test]
fn numbers_that_are_not_finite_name_their_link() {
    let model = pendulum();
    let fine = State::new(&model);
    let loads = Loads::new(&model, GRAVITY);
    let still = Acceleration::new(&model);

    let mut state = fine.clone();
    state.positions[0] = f64::NAN;
    assert_eq!(
        forward(&model, &state, &loads, &[0.0]),
        non_finite("position", "bob")
    );
    assert_eq!(
        inverse(&model, &state, &loads, &still),
        non_finite("position", "bob")
    );
    assert_eq!(mass_matrix(&model, &state), non_finite("position", "bob"));

    let mut state = fine.clone();
    state.velocities[0] = f64::INFINITY;
    assert_eq!(
        forward(&model, &state, &loads, &[0.0]),
        non_finite("velocity", "bob")
    );

    assert_eq!(
        forward(&model, &fine, &loads, &[f64::NAN]),
        non_finite("effort", "bob")
    );

    let mut wanted = still.clone();
    wanted.joints[0] = f64::NAN;
    assert_eq!(
        inverse(&model, &fine, &loads, &wanted),
        non_finite("acceleration", "bob")
    );
    let mut wanted = still.clone();
    wanted.base.linear.x = f64::NAN;
    assert_eq!(
        inverse(&model, &fine, &loads, &wanted),
        non_finite("acceleration", "base")
    );

    let mut bad = loads.clone();
    bad.gravity.z = f64::NAN;
    assert_eq!(
        forward(&model, &fine, &bad, &[0.0]),
        non_finite("gravity", "base")
    );
    let mut bad = loads.clone();
    bad.external[1] = ForceVec::new(Vec3::ZERO, Vec3::new(f64::NAN, 0.0, 0.0));
    assert_eq!(
        forward(&model, &fine, &bad, &[0.0]),
        non_finite("external force", "bob")
    );
    assert_eq!(
        inverse(&model, &fine, &bad, &still),
        non_finite("external force", "bob")
    );
}

#[test]
fn a_loose_base_has_to_be_finite_too() {
    let model = chain(Base::Floating, body(1.0, Vec3::ZERO, 0.1), &[]);
    let mut state = State::new(&model);
    state.base.as_mut().unwrap().position.y = f64::INFINITY;
    assert_eq!(mass_matrix(&model, &state), non_finite("position", "base"));
    let mut state = State::new(&model);
    state.base.as_mut().unwrap().velocity.angular.y = f64::NAN;
    assert_eq!(mass_matrix(&model, &state), non_finite("velocity", "base"));
}

/// Los datos son finitos pero las cuentas se desbordan.
#[test]
fn overflowing_is_an_error_and_not_a_result() {
    let model = pendulum();
    let loads = Loads::new(&model, GRAVITY);
    let still = Acceleration::new(&model);
    let mut fast = State::new(&model);
    fast.velocities[0] = 1e200;
    assert_eq!(
        forward(&model, &fast, &loads, &[0.0]),
        non_finite("force", "bob")
    );
    assert_eq!(
        inverse(&model, &fast, &loads, &still),
        non_finite("force", "bob")
    );

    // 0.6 de inercia: el esfuerzo cabe en un f64 y la aceleración no.
    let state = State::new(&model);
    assert_eq!(
        forward(&model, &state, &loads, &[1.5e308]),
        non_finite("acceleration", "bob")
    );

    // Una corredera a 1e200 metros: su inercia respecto a la bisagra no cabe.
    let load = body(1.0, Vec3::ZERO, 0.1);
    for (base, culprit) in [(BOLTED, "arm"), (Base::Floating, "arm")] {
        let model = chain(
            base,
            load,
            &[
                ("arm", HINGE, Vec3::X, load),
                ("far", SLIDER, Vec3::X, load),
            ],
        );
        let mut state = State::new(&model);
        state.positions[1] = 1e200;
        let loads = Loads::new(&model, GRAVITY);
        assert_eq!(
            forward(&model, &state, &loads, &[0.0, 0.0]),
            non_finite("inertia", culprit)
        );
        assert_eq!(mass_matrix(&model, &state), non_finite("inertia", culprit));
    }
    let model = chain(Base::Floating, load, &[("far", SLIDER, Vec3::X, load)]);
    let mut state = State::new(&model);
    state.positions[0] = 1e200;
    assert_eq!(mass_matrix(&model, &state), non_finite("inertia", "base"));
}

/// Un brazo de gramos que lleva una mole en su mismo eje: al dejarla girar libre queda la inercia del
/// brazo, que no llega ni al último decimal de la otra. Lo que salga es redondeo, de un signo o de otro.
#[test]
fn an_inertia_lost_to_rounding_is_an_error() {
    let hinge = JointKind::Revolute {
        axis: UnitVec3::new(Vec3::new(1.0, 2.0, 3.0)).unwrap(),
        limits: JointLimits::UNLIMITED,
    };
    let arm = body(1e-3, Vec3::ZERO, 1e-6);
    let mut errors = 0;
    for step in 0..50 {
        let moment = 1e20 * (1.0 + 0.01 * f64::from(step));
        let moments = SymMat3::diagonal(moment, 1.1 * moment, 1.3 * moment);
        let load = RigidInertia::new(1.0, Vec3::ZERO, moments).unwrap();
        let model = chain(
            BOLTED,
            RigidInertia::ZERO,
            &[
                ("arm", hinge, Vec3::ZERO, arm),
                ("load", hinge, Vec3::ZERO, load),
            ],
        );
        let loads = Loads::new(&model, GRAVITY);
        if let Err(error) = forward(&model, &State::new(&model), &loads, &[1.0, 0.0]) {
            let link = "arm".to_owned();
            assert_eq!(error, DynamicsError::Singular { link });
            errors += 1;
        }
    }
    assert!(errors > 0);
}

#[test]
fn data_from_another_robot_is_rejected() {
    let model = pendulum();
    let other = chain(Base::Floating, body(1.0, Vec3::ZERO, 0.1), &[]);
    let mismatch = |what| DynamicsError::Mismatch { what };
    let state = State::new(&model);
    let loads = Loads::new(&model, GRAVITY);
    let still = Acceleration::new(&model);
    let mut dynamics = Dynamics::new(model.clone());
    assert_eq!(dynamics.model(), &model);

    let base = mismatch("coordinates of the base");
    assert_eq!(
        forward(&model, &State::new(&other), &loads, &[0.0]),
        Err(base.clone())
    );
    assert_eq!(mass_matrix(&other, &state), Err(base));

    let mut long = state.clone();
    long.positions.push(0.0);
    assert_eq!(
        forward(&model, &long, &loads, &[0.0]),
        Err(mismatch("positions"))
    );
    let mut long = state.clone();
    long.velocities.push(0.0);
    assert_eq!(
        forward(&model, &long, &loads, &[0.0]),
        Err(mismatch("velocities"))
    );
    let few = Loads::new(&other, GRAVITY);
    assert_eq!(
        forward(&model, &state, &few, &[0.0]),
        Err(mismatch("external forces"))
    );
    assert_eq!(
        forward(&model, &state, &loads, &[]),
        Err(mismatch("efforts"))
    );

    let mut small = Acceleration::new(&other);
    assert_eq!(
        dynamics.forward(&state, &loads, &[0.0], &mut small),
        Err(mismatch("accelerations"))
    );
    assert_eq!(
        inverse(&model, &state, &loads, &small),
        Err(mismatch("accelerations"))
    );
    assert_eq!(
        dynamics.inverse(&state, &loads, &still, &mut Efforts::new(&other)),
        Err(mismatch("efforts"))
    );
    assert_eq!(
        dynamics.mass_matrix(&state, &mut MassMatrix::new(&other)),
        Err(mismatch("sizes of the mass matrix"))
    );
}

/// Los búferes se reutilizan: lo que dejó otra cuenta no puede cambiar la siguiente.
#[test]
fn an_answer_does_not_depend_on_the_previous_ones() {
    let load = body(1.0, Vec3::X * 0.2, 0.1);
    let model = chain(
        Base::Floating,
        load,
        &[
            ("arm", HINGE, Vec3::X, load),
            ("hand", SLIDER, Vec3::X, load),
        ],
    );
    let loads = Loads::new(&model, GRAVITY);
    let mut state = State::new(&model);
    state.positions = vec![0.5, 0.2];
    state.velocities = vec![1.0, -1.0];
    let mut fresh = Acceleration::new(&model);
    let mut dynamics = Dynamics::new(model.clone());
    dynamics
        .forward(&state, &loads, &[1.0, 2.0], &mut fresh)
        .unwrap();

    let mut matrix = MassMatrix::new(&model);
    dynamics
        .mass_matrix(&State::new(&model), &mut matrix)
        .unwrap();
    dynamics.mass_matrix(&state, &mut matrix).unwrap();
    assert_eq!(matrix, mass_matrix(&model, &state).unwrap());

    dynamics
        .inverse(
            &State::new(&model),
            &loads,
            &fresh,
            &mut Efforts::new(&model),
        )
        .unwrap();
    let mut again = Acceleration::new(&model);
    dynamics
        .forward(&state, &loads, &[1.0, 2.0], &mut again)
        .unwrap();
    assert_eq!(again, fresh);
}

/// Dos bisagras en fila se notan una a otra y en ramas distintas no, aunque la matriz sea igual de
/// grande.
#[test]
fn a_mass_matrix_can_be_reused_with_another_robot() {
    let load = body(1.0, Vec3::X * 0.2, 0.1);
    let spec = |second_parent: &str| ModelSpec {
        name: "pair".to_owned(),
        base: BOLTED,
        links: ["base", "first", "second"]
            .map(|name| LinkSpec {
                name: name.to_owned(),
                inertia: load,
            })
            .to_vec(),
        joints: [("base", "first"), (second_parent, "second")]
            .map(|(parent, child)| JointSpec {
                name: format!("{child} joint"),
                parent: parent.to_owned(),
                child: child.to_owned(),
                origin: Transform::IDENTITY,
                kind: HINGE,
            })
            .to_vec(),
    };
    let row = Model::new(&spec("first")).unwrap();
    let branches = Model::new(&spec("base")).unwrap();
    let mut matrix = MassMatrix::new(&row);
    let mut dynamics = Dynamics::new(row.clone());
    dynamics
        .mass_matrix(&State::new(&row), &mut matrix)
        .unwrap();
    assert!(matrix.row(0)[1] > 0.0);
    let mut dynamics = Dynamics::new(branches.clone());
    dynamics
        .mass_matrix(&State::new(&branches), &mut matrix)
        .unwrap();
    assert_eq!((matrix.row(0)[1], matrix.row(1)[0]), (0.0, 0.0));
}
