//! Lo que hace el robot con el paso del tiempo, contra soluciones exactas y cantidades que se conservan.
#![allow(clippy::unwrap_used)]

mod common;

use std::f64::consts::PI;

use common::{BOLTED, HINGE, SLIDER, Solo, body, chain, scene};
use mn_math::{ForceVec, MotionVec, RigidInertia, SymMat3, UnitQuat, Vec3};
use mn_model::{Base, Model};
use mn_physics::{Dynamics, DynamicsError, Loads, Settings, State, WorldError};
use proptest::prelude::*;

const G: f64 = 9.81;
const GRAVITY: Vec3 = Vec3::new(0.0, 0.0, -G);

fn simulation(model: &Model, state: &State, timestep: f64) -> Solo {
    let mut simulation = Solo::new(model.clone(), Settings::new(timestep)).unwrap();
    simulation.state_mut().clone_from(state);
    simulation
}

/// Avanza `steps` pasos sin motores, llamando a `watch` tras cada uno.
fn run(simulation: &mut Solo, gravity: Vec3, steps: usize, mut watch: impl FnMut(&Solo)) {
    let loads = Loads::new(simulation.model(), gravity);
    let efforts = vec![0.0; simulation.model().coordinate_count()];
    for _ in 0..steps {
        simulation.step(&loads, &efforts).unwrap();
        watch(simulation);
    }
}

/// Lo más que se aparta la energía de la que había al empezar.
fn worst_energy_error(model: &Model, state: &State, timestep: f64, steps: usize) -> f64 {
    let mut dynamics = Dynamics::new(model.clone());
    let start = dynamics.energy(state, GRAVITY).unwrap().total();
    let mut worst = 0.0f64;
    run(
        &mut simulation(model, state, timestep),
        GRAVITY,
        steps,
        |now| {
            let energy = dynamics.energy(now.state(), GRAVITY).unwrap().total();
            worst = worst.max((energy - start).abs());
        },
    );
    worst
}

/// El error tiene que caer por `factor` al partir el paso por dos. El 10 % de holgura es para los
/// términos de orden superior, que con estos pasos son pequeños pero no cero.
#[track_caller]
fn assert_falls_by(factor: f64, coarse: f64, fine: f64) {
    let ratio = coarse / fine;
    assert!(
        (ratio / factor - 1.0).abs() < 0.1,
        "{coarse} / {fine} = {ratio}, not {factor}"
    );
}

fn pendulum() -> Model {
    let bob = body(2.0, Vec3::Z * -0.5, 0.1);
    chain(BOLTED, RigidInertia::ZERO, &[("bob", HINGE, Vec3::Z, bob)])
}

/// Periodo exacto: `4 K(sin(θ/2)) / ω₀`, con la integral elíptica por la media aritmético-geométrica.
fn exact_period(amplitude: f64) -> f64 {
    let frequency = (2.0 * G * 0.5 / (0.1 + 2.0 * 0.5 * 0.5f64)).sqrt();
    let (mut a, mut b) = (1.0, (0.5 * amplitude).cos());
    // Dobla las cifras buenas en cada vuelta.
    for _ in 0..8 {
        (a, b) = (0.5 * (a + b), (a * b).sqrt());
    }
    2.0 * PI / (frequency * a)
}

/// Periodo medio de `swings` idas y vueltas, entre pasos por la vertical en el mismo sentido.
fn simulated_period(amplitude: f64, timestep: f64, swings: usize) -> f64 {
    let model = pendulum();
    let mut state = State::new(&model);
    state.positions[0] = amplitude;
    let mut simulation = simulation(&model, &state, timestep);
    let mut before = amplitude;
    let mut crossings = Vec::new();
    // Con tope: un péndulo que no se mueve tiene que fallar, no dejar la prueba colgada.
    for _ in 0..100_000 {
        if crossings.len() > swings {
            break;
        }
        run(&mut simulation, GRAVITY, 1, |_| {});
        let now = simulation.state().positions[0];
        if before > 0.0 && now <= 0.0 {
            // Abajo no hay aceleración, así que la recta entre los dos pasos basta.
            let since = before / (before - now);
            crossings.push((simulation.steps() as f64 - 1.0 + since) * timestep);
        }
        before = now;
    }
    (crossings[swings] - crossings[0]) / swings as f64
}

#[test]
fn a_pendulum_takes_its_exact_period() {
    for amplitude in [0.01, 1.0, 2.0, 3.0] {
        let exact = exact_period(amplitude);
        let coarse = (simulated_period(amplitude, 2e-3, 10) / exact - 1.0).abs();
        let fine = (simulated_period(amplitude, 1e-3, 10) / exact - 1.0).abs();
        assert!(fine < 1e-5, "{amplitude} rad: off by {fine}");
        assert_falls_by(4.0, coarse, fine);
    }
}

#[test]
fn a_small_swing_has_the_period_of_the_textbook() {
    // Comprueba la propia `exact_period`: con 0,01 rad, la corrección θ²/16 son seis millonésimas.
    let textbook = 2.0 * PI * (0.6 / (2.0 * G * 0.5f64)).sqrt();
    let correction = 1.0 + 0.01f64.powi(2) / 16.0;
    assert!((exact_period(0.01) / (textbook * correction) - 1.0).abs() < 1e-9);
}

#[test]
fn the_energy_of_a_pendulum_oscillates_without_drifting() {
    let model = pendulum();
    let mut state = State::new(&model);
    state.positions[0] = 2.0;
    let short = worst_energy_error(&model, &state, 1e-3, 5_000);
    let long = worst_energy_error(&model, &state, 1e-3, 200_000);
    assert!(long < 1.01 * short, "{short} J in 5 s, {long} J in 200 s");
    let fine = worst_energy_error(&model, &state, 5e-4, 10_000);
    assert_falls_by(2.0, short, fine);
}

const DOUBLE: (f64, f64, f64, f64, f64, f64, f64) = (1.5, 0.8, 0.6, 0.25, 0.2, 0.03, 0.01);

fn double_pendulum() -> Model {
    let (m1, m2, length, c1, c2, i1, i2) = DOUBLE;
    let upper = body(m1, Vec3::Z * -c1, i1);
    let lower = body(m2, Vec3::Z * -c2, i2);
    chain(
        BOLTED,
        RigidInertia::ZERO,
        &[
            ("upper", HINGE, Vec3::ZERO, upper),
            ("lower", HINGE, Vec3::Z * -length, lower),
        ],
    )
}

/// El péndulo doble con las ecuaciones de los libros y Runge-Kutta de orden cuatro: no comparte nada
/// con el motor. Con pasos de 0,1 ms su error es de redondeo.
fn double_pendulum_by_hand(start: [f64; 4], seconds: f64) -> [f64; 4] {
    let (m1, m2, length, c1, c2, i1, i2) = DOUBLE;
    let slope = |[q1, q2, v1, v2]: [f64; 4]| {
        let h22 = i2 + m2 * c2 * c2;
        let h12 = h22 + m2 * length * c2 * q2.cos();
        let h11 = i1 + m1 * c1 * c1 + h22 + m2 * (length * length + 2.0 * length * c2 * q2.cos());
        let coriolis = m2 * length * c2 * q2.sin();
        let g2 = G * m2 * c2 * (q1 + q2).sin();
        let g1 = G * (m1 * c1 + m2 * length) * q1.sin() + g2;
        let t1 = coriolis * (2.0 * v1 * v2 + v2 * v2) - g1;
        let t2 = -coriolis * v1 * v1 - g2;
        let det = h11 * h22 - h12 * h12;
        [
            v1,
            v2,
            (h22 * t1 - h12 * t2) / det,
            (h11 * t2 - h12 * t1) / det,
        ]
    };
    let ahead = |x: [f64; 4], k: [f64; 4], h: f64| std::array::from_fn(|i| x[i] + k[i] * h);
    let h = 1e-4;
    let mut x = start;
    for _ in 0..(seconds / h).round() as usize {
        let a = slope(x);
        let b = slope(ahead(x, a, h / 2.0));
        let c = slope(ahead(x, b, h / 2.0));
        let d = slope(ahead(x, c, h));
        x = std::array::from_fn(|i| x[i] + h / 6.0 * (a[i] + 2.0 * b[i] + 2.0 * c[i] + d[i]));
    }
    x
}

#[test]
fn a_double_pendulum_approaches_its_true_path() {
    let start = [1.2, 0.5, 0.0, 0.0];
    let truth = double_pendulum_by_hand(start, 1.0);
    let model = double_pendulum();
    let mut state = State::new(&model);
    state.positions.copy_from_slice(&start[..2]);
    let error = |timestep: f64| {
        let mut simulation = simulation(&model, &state, timestep);
        run(
            &mut simulation,
            GRAVITY,
            (1.0 / timestep).round() as usize,
            |_| {},
        );
        let State {
            positions,
            velocities,
            ..
        } = simulation.state();
        let found = positions.iter().chain(velocities);
        found
            .zip(truth)
            .map(|(x, t)| (x - t).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let fine = error(1.25e-4);
    assert!(fine < 1e-2, "off by {fine}");
    assert_falls_by(2.0, error(2.5e-4), fine);
}

#[test]
fn the_energy_error_of_a_double_pendulum_halves_with_the_step() {
    let model = double_pendulum();
    let mut state = State::new(&model);
    state.positions.copy_from_slice(&[1.2, 0.5]);
    let coarse = worst_energy_error(&model, &state, 5e-4, 4_000);
    let fine = worst_energy_error(&model, &state, 2.5e-4, 8_000);
    assert_falls_by(2.0, coarse, fine);
}

/// La velocidad se actualiza antes que la posición: tras `n` pasos se ha caído `g dt² n(n+1)/2`.
#[test]
fn falling_uses_the_new_velocity() {
    let slider = chain(
        BOLTED,
        RigidInertia::ZERO,
        &[("cart", SLIDER, Vec3::X, body(2.0, Vec3::ZERO, 0.1))],
    );
    let loose = chain(Base::Floating, body(2.0, Vec3::ZERO, 0.1), &[]);
    let expected = -G * 0.01 * 0.01 * (100.0 * 101.0 / 2.0);
    for model in [slider, loose] {
        let mut simulation = simulation(&model, &State::new(&model), 0.01);
        run(&mut simulation, GRAVITY, 100, |_| {});
        let state = simulation.state();
        let fallen = state
            .base
            .map_or_else(|| state.positions[0], |base| base.position.z);
        assert!((fallen - expected).abs() < 1e-12, "{fallen} != {expected}");
        assert_eq!(simulation.steps(), 100);
    }
}

/// Un cuerpo de tres inercias distintas, que al girar da tumbos.
fn brick(center: Vec3) -> Model {
    let inertia = RigidInertia::new(1.5, center, SymMat3::diagonal(0.02, 0.05, 0.06)).unwrap();
    chain(Base::Floating, inertia, &[])
}

fn thrown(model: &Model) -> State {
    let mut state = State::new(model);
    let base = state.base.as_mut().unwrap();
    base.orientation = UnitQuat::from_rotation_vector(Vec3::new(0.3, -1.0, 0.4));
    base.position = Vec3::new(1.0, 2.0, 3.0);
    base.velocity = MotionVec::new(Vec3::new(0.5, 6.0, 1.0), Vec3::new(2.0, -1.0, 4.0));
    state
}

#[test]
fn a_tumbling_body_flies_straight() {
    let model = brick(Vec3::ZERO);
    let state = thrown(&model);
    let base = state.base.unwrap();
    let velocity = base.orientation.to_rotation() * base.velocity.linear;
    let mut simulation = simulation(&model, &state, 1e-3);
    run(&mut simulation, Vec3::ZERO, 5_000, |_| {});
    let error = simulation.state().base.unwrap().position - (base.position + velocity * 5.0);
    // Redondeo de 5000 sumas de números de hasta 20.
    assert!(error.norm() < 5_000.0 * 20.0 * f64::EPSILON, "{error:?}");
}

/// Un cuerpo de inercia redonda gira a velocidad constante: su orientación se sabe en cada instante.
#[test]
fn a_spinning_ball_turns_what_it_should() {
    let model = chain(Base::Floating, body(1.0, Vec3::ZERO, 0.1), &[]);
    let state = thrown(&model);
    let base = state.base.unwrap();
    let mut simulation = simulation(&model, &state, 1e-3);
    run(&mut simulation, Vec3::ZERO, 2_000, |_| {});
    let found = simulation.state().base.unwrap();
    let expected = base.orientation * UnitQuat::from_rotation_vector(base.velocity.angular * 2.0);
    for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
        let error = found.orientation.to_rotation() * axis - expected.to_rotation() * axis;
        assert!(error.norm() < 1e-12, "{error:?}");
    }
}

fn worst_momentum_error(model: &Model, state: &State, timestep: f64, steps: usize) -> f64 {
    let mut dynamics = Dynamics::new(model.clone());
    let start = dynamics.momentum(state).unwrap();
    let mut worst = 0.0f64;
    run(
        &mut simulation(model, state, timestep),
        Vec3::ZERO,
        steps,
        |now| {
            let ForceVec { angular, linear } = dynamics.momentum(now.state()).unwrap() - start;
            worst = worst.max(angular.norm() + linear.norm());
        },
    );
    worst
}

/// Con el origen fuera del centro de masas, para que girar y avanzar se mezclen.
#[test]
fn a_loose_robot_keeps_its_momentum_better_with_a_smaller_step() {
    let arm = body(0.7, Vec3::new(0.1, 0.0, -0.2), 0.01);
    let model = chain(
        Base::Floating,
        RigidInertia::new(
            1.5,
            Vec3::new(0.05, 0.1, -0.02),
            SymMat3::diagonal(0.02, 0.05, 0.06),
        )
        .unwrap(),
        &[("arm", HINGE, Vec3::X * 0.2, arm)],
    );
    for model in [brick(Vec3::new(0.05, 0.1, -0.02)), model] {
        let mut state = thrown(&model);
        state.velocities.fill(3.0);
        let coarse = worst_momentum_error(&model, &state, 2e-4, 2_500);
        let fine = worst_momentum_error(&model, &state, 1e-4, 5_000);
        assert!(fine < 2e-2, "off by {fine}");
        assert_falls_by(2.0, coarse, fine);
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]

    /// Sin motores ni fuerzas de fuera la energía solo cambia por el error del paso, sea cual sea el robot.
    #[test]
    fn a_smaller_step_keeps_the_energy_better(scene in scene(6)) {
        let coarse = worst_energy_error(&scene.model, &scene.state, 2e-4, 100);
        let fine = worst_energy_error(&scene.model, &scene.state, 1e-4, 200);
        // Un robot atornillado que no se mueve no tiene error que comparar: solo redondeo.
        if fine <= 1e-9 {
            prop_assert!(coarse <= 1e-8);
            return Ok(());
        }
        let ratio = coarse / fine;
        prop_assert!((1.8..2.2).contains(&ratio), "{coarse} / {fine} = {ratio}");
    }
}

#[test]
fn a_time_step_has_to_be_positive() {
    for timestep in [0.0, -1e-3, f64::INFINITY] {
        let error = Solo::new(pendulum(), Settings::new(timestep)).unwrap_err();
        assert_eq!(error, WorldError::InvalidTimestep(timestep));
    }
    assert!(Solo::new(pendulum(), Settings::new(f64::NAN)).is_err());
    assert_eq!(
        Solo::new(pendulum(), Settings::new(0.5))
            .unwrap()
            .settings()
            .timestep,
        0.5
    );
}

#[test]
fn a_failed_step_says_which_one_and_changes_nothing() {
    let model = pendulum();
    let mut simulation = Solo::new(model.clone(), Settings::new(1e-3)).unwrap();
    run(&mut simulation, GRAVITY, 3, |_| {});
    let before = simulation.state().clone();
    let loads = Loads::new(&model, GRAVITY);
    let error = simulation.step(&loads, &[f64::NAN]).unwrap_err();
    let source = DynamicsError::NonFinite {
        what: "effort",
        link: "bob".to_owned(),
    };
    assert_eq!(
        error,
        WorldError::Step {
            step: 3,
            robot: "chain".to_owned(),
            source
        }
    );
    assert_eq!(
        error.to_string(),
        "step 3 failed in \"chain\": the effort of link \"bob\" is not finite"
    );
    assert_eq!((simulation.state(), simulation.steps()), (&before, 3));
}

#[test]
fn a_step_that_ends_beyond_the_numbers_changes_nothing() {
    // La aceleración aún cabe en un f64; la velocidad tras un paso de cien segundos, no.
    let model = pendulum();
    let mut simulation = Solo::new(model.clone(), Settings::new(100.0)).unwrap();
    let error = simulation
        .step(&Loads::new(&model, Vec3::ZERO), &[1e307])
        .unwrap_err();
    let source = DynamicsError::NonFinite {
        what: "position",
        link: "bob".to_owned(),
    };
    assert_eq!(
        error,
        WorldError::Step {
            step: 0,
            robot: "chain".to_owned(),
            source
        }
    );
    assert_eq!(
        (simulation.state(), simulation.steps()),
        (&State::new(&model), 0)
    );
}

#[test]
fn energy_and_momentum_reject_what_is_not_a_number() {
    let model = pendulum();
    let mut dynamics = Dynamics::new(model.clone());
    let mut state = State::new(&model);
    let not_finite = |what, link: &str| DynamicsError::NonFinite {
        what,
        link: link.to_owned(),
    };
    assert_eq!(
        dynamics.energy(&state, Vec3::X * f64::NAN),
        Err(not_finite("gravity", "base"))
    );
    state.velocities[0] = 1e200;
    assert_eq!(
        dynamics.energy(&state, GRAVITY),
        Err(not_finite("energy", "bob"))
    );
    state.velocities[0] = f64::NAN;
    assert_eq!(
        dynamics.energy(&state, GRAVITY),
        Err(not_finite("velocity", "bob"))
    );
    assert_eq!(
        dynamics.momentum(&state),
        Err(not_finite("velocity", "bob"))
    );

    // Dos kilos a la mayor velocidad que se puede escribir.
    let model = chain(
        BOLTED,
        RigidInertia::ZERO,
        &[("cart", SLIDER, Vec3::X, body(2.0, Vec3::ZERO, 0.1))],
    );
    state.velocities[0] = f64::MAX;
    assert_eq!(
        Dynamics::new(model).momentum(&state),
        Err(not_finite("momentum", "cart"))
    );
}
