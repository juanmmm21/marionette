//! Los tres algoritmos, entre sí y contra masas puntuales movidas con vectores corrientes.
#![allow(clippy::unwrap_used)]

mod common;

use common::{Scene, scene, world_poses};
use mn_math::{ForceVec, MotionVec, UnitQuat, Vec3};
use mn_physics::{Acceleration, Dynamics, Efforts, FloatingBase, Loads, MassMatrix, State};
use proptest::prelude::*;

fn mass_matrix(scene: &Scene) -> MassMatrix {
    let mut result = MassMatrix::new(&scene.model);
    Dynamics::new(scene.model.clone())
        .mass_matrix(&scene.state, &mut result)
        .unwrap();
    result
}

fn inverse(scene: &Scene, state: &State, loads: &Loads, acceleration: &Acceleration) -> Efforts {
    let mut result = Efforts::new(&scene.model);
    Dynamics::new(scene.model.clone())
        .inverse(state, loads, acceleration, &mut result)
        .unwrap();
    result
}

fn motion_array(m: MotionVec) -> [f64; 6] {
    let (w, v) = (m.angular, m.linear);
    [w.x, w.y, w.z, v.x, v.y, v.z]
}

fn motion_from(x: [f64; 6]) -> MotionVec {
    MotionVec::new(Vec3::new(x[0], x[1], x[2]), Vec3::new(x[3], x[4], x[5]))
}

/// En el orden de la matriz de masas.
fn stack(floats: bool, base: [f64; 6], joints: &[f64]) -> Vec<f64> {
    let base = if floats { &base[..] } else { &[] };
    [base, joints].concat()
}

fn stack_efforts(floats: bool, efforts: &Efforts) -> Vec<f64> {
    let base = motion_array(MotionVec::new(efforts.base.angular, efforts.base.linear));
    stack(floats, base, &efforts.joints)
}

fn unstack(scene: &Scene, values: &[f64]) -> Acceleration {
    let mut result = Acceleration::new(&scene.model);
    let base = values.len() - result.joints.len();
    if base == 6 {
        result.base = motion_from(std::array::from_fn(|i| values[i]));
    }
    result.joints.copy_from_slice(&values[base..]);
    result
}

/// Dónde está el robot al cabo de `time`, saliendo con la velocidad del estado y la aceleración dada.
/// La fórmula de la base es exacta hasta la segunda derivada en cero, que es la que se mide.
fn state_after(scene: &Scene, time: f64) -> State {
    let mut state = scene.state.clone();
    let half = 0.5 * time * time;
    if let Some(base) = &mut state.base {
        let MotionVec { angular, linear } = base.velocity;
        let acceleration = scene.acceleration.base;
        let turned = angular * time + acceleration.angular * half;
        // La aceleración corriente del origen es la espacial más ω × v (ADR 0004).
        let moved = linear * time + (acceleration.linear + angular.cross(linear)) * half;
        base.position = base.position + base.orientation.to_rotation() * moved;
        base.orientation = base.orientation * UnitQuat::from_rotation_vector(turned);
    }
    for (c, position) in state.positions.iter_mut().enumerate() {
        *position += scene.state.velocities[c] * time + scene.acceleration.joints[c] * half;
    }
    state
}

/// El estado con una sola coordenada, la `index` de la matriz de masas, movida `step`.
fn state_nudged(scene: &Scene, index: usize, step: f64) -> State {
    let mut state = scene.state.clone();
    let size = if state.base.is_some() { 6 } else { 0 };
    match &mut state.base {
        Some(base) if index < 6 => {
            let nudge = motion_from(std::array::from_fn(|i| if i == index { step } else { 0.0 }));
            *base = FloatingBase {
                position: base.position + base.orientation.to_rotation() * nudge.linear,
                orientation: base.orientation * UnitQuat::from_rotation_vector(nudge.angular),
                ..*base
            };
        }
        _ => state.positions[index - size] += step,
    }
    state
}

/// Cada masa del robot en el mundo.
fn world_points(scene: &Scene, state: &State) -> Vec<(f64, Vec3)> {
    let poses = world_poses(&scene.model, state);
    poses
        .iter()
        .zip(&scene.points)
        .flat_map(|(pose, points)| points.iter().map(|&(m, p)| (m, pose.point_to_parent(p))))
        .collect()
}

/// Paso de las diferencias finitas de orden cuatro. Dejan h⁴/90 por la sexta derivada, que aquí llega
/// a unos miles por metro, y un redondeo de `EPSILON / h²`: como mucho, unas pocas veces 1e-9.
const STEP: f64 = 2e-3;
const DIFFERENCE_ERROR: f64 = 1e-7;

fn first_derivative(at: impl Fn(f64) -> Vec<(f64, Vec3)>) -> Vec<Vec3> {
    let [a, b, c, d] = [-2.0, -1.0, 1.0, 2.0].map(|k| at(k * STEP));
    (0..a.len())
        .map(|i| ((c[i].1 - b[i].1) * 8.0 + a[i].1 - d[i].1) * (1.0 / (12.0 * STEP)))
        .collect()
}

fn second_derivative(at: impl Fn(f64) -> Vec<(f64, Vec3)>) -> Vec<Vec3> {
    let [a, b, c, d, e] = [-2.0, -1.0, 0.0, 1.0, 2.0].map(|k| at(k * STEP));
    (0..a.len())
        .map(|i| {
            ((b[i].1 + d[i].1) * 16.0 - a[i].1 - e[i].1 - c[i].1 * 30.0)
                * (1.0 / (12.0 * STEP * STEP))
        })
        .collect()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1000))]

    /// Basta esta dirección: `inverse` es una función afín de la aceleración con la matriz de masas,
    /// que se puede invertir, así que solo una aceleración da los esfuerzos de partida.
    #[test]
    fn forward_finds_the_acceleration_that_needs_the_efforts(scene in scene(10)) {
        let mut found = Acceleration::new(&scene.model);
        Dynamics::new(scene.model.clone())
            .forward(&scene.state, &scene.loads, &scene.efforts, &mut found)
            .unwrap();
        let needed = inverse(&scene, &scene.state, &scene.loads, &found);

        // El redondeo va con las fuerzas que se cancelan por el camino: las que hacen falta para esa
        // aceleración, columna a columna, y las que hay sin ella.
        let matrix = mass_matrix(&scene);
        let floats = scene.state.base.is_some();
        let still = Acceleration::new(&scene.model);
        let bias = inverse(&scene, &scene.state, &scene.loads, &still);
        let bias = stack_efforts(floats, &bias);
        let values = stack(floats, motion_array(found.base), &found.joints);
        let scale = (0..matrix.size())
            .map(|r| {
                let row = matrix.row(r).iter().zip(&values);
                bias[r].abs() + row.map(|(h, a)| (h * a).abs()).sum::<f64>()
            })
            .fold(100.0, f64::max);
        let tolerance = 512.0 * f64::EPSILON * scale;

        for (needed, given) in needed.joints.iter().zip(&scene.efforts) {
            prop_assert!((needed - given).abs() <= tolerance, "{} > {tolerance}", needed - given);
        }
        if floats {
            // Nadie sujeta la base.
            let left = needed.base.angular.norm() + needed.base.linear.norm();
            prop_assert!(left <= tolerance, "{left} > {tolerance}");
        } else {
            prop_assert_eq!(found.base, MotionVec::ZERO);
        }
    }

    /// Parado y sin gravedad, acelerar una sola coordenada necesita justo su columna.
    #[test]
    fn each_column_of_the_mass_matrix_is_an_inverse_dynamics(scene in scene(10)) {
        let matrix = mass_matrix(&scene);
        let floats = scene.state.base.is_some();
        prop_assert_eq!(matrix.base_size(), if floats { 6 } else { 0 });
        let mut state = scene.state.clone();
        state.velocities.fill(0.0);
        if let Some(base) = &mut state.base {
            base.velocity = MotionVec::ZERO;
        }
        let loads = Loads::new(&scene.model, Vec3::ZERO);
        // Robots de hasta 50 kg y pocos metros.
        let tolerance = 64.0 * f64::EPSILON * 1000.0;
        for column in 0..matrix.size() {
            let mut unit = vec![0.0; matrix.size()];
            unit[column] = 1.0;
            let needed = inverse(&scene, &state, &loads, &unstack(&scene, &unit));
            for (row, needed) in stack_efforts(floats, &needed).into_iter().enumerate() {
                let entry = matrix.row(row)[column];
                prop_assert!((entry - needed).abs() <= tolerance);
                prop_assert_eq!(entry, matrix.row(column)[row]);
            }
        }
    }

    #[test]
    fn the_mass_matrix_is_positive_definite(scene in scene(10)) {
        let matrix = mass_matrix(&scene);
        let mut rows: Vec<Vec<f64>> =
            (0..matrix.size()).map(|r| matrix.row(r).to_vec()).collect();
        for column in 0..rows.len() {
            let pivot_row = rows[column].clone();
            prop_assert!(pivot_row[column] > 0.0);
            for row in &mut rows[column + 1..] {
                let scale = row[column] / pivot_row[column];
                for (value, pivot) in row.iter_mut().zip(&pivot_row) {
                    *value -= scale * pivot;
                }
            }
        }
    }

    /// `½ vᵀ H v` contra `½ m |ẋ|²` de cada masa.
    #[test]
    fn the_mass_matrix_gives_the_energy_of_the_points(scene in scene(5)) {
        let matrix = mass_matrix(&scene);
        let base = scene.state.base.map_or(MotionVec::ZERO, |base| base.velocity);
        let speeds = stack(scene.state.base.is_some(), motion_array(base), &scene.state.velocities);
        let energy: f64 = (0..matrix.size())
            .map(|r| {
                let momentum: f64 = matrix.row(r).iter().zip(&speeds).map(|(h, v)| h * v).sum();
                0.5 * speeds[r] * momentum
            })
            .sum();
        let velocities = first_derivative(|t| world_points(&scene, &state_after(&scene, t)));
        let masses = world_points(&scene, &scene.state);
        let expected: f64 = masses
            .iter()
            .zip(&velocities)
            .map(|((m, _), v)| 0.5 * m * v.norm_squared())
            .sum();
        prop_assert!((energy - expected).abs() <= DIFFERENCE_ERROR * (1.0 + expected));
    }

    /// Lo mismo que sumar las masas una a una.
    #[test]
    fn energy_and_momentum_are_those_of_the_points(scene in scene(5)) {
        let mut dynamics = Dynamics::new(scene.model.clone());
        let gravity = scene.loads.gravity;
        let energy = dynamics.energy(&scene.state, gravity).unwrap();
        let momentum = dynamics.momentum(&scene.state).unwrap();

        let velocities = first_derivative(|t| world_points(&scene, &state_after(&scene, t)));
        let (mut kinetic, mut potential, mut expected) = (0.0, 0.0, ForceVec::ZERO);
        for ((mass, at), velocity) in world_points(&scene, &scene.state).iter().zip(&velocities) {
            kinetic += 0.5 * mass * velocity.norm_squared();
            potential -= mass * gravity.dot(*at);
            expected += ForceVec::at_point(*velocity * *mass, *at);
        }
        let tolerance = DIFFERENCE_ERROR * (1.0 + kinetic);
        prop_assert!((energy.kinetic - kinetic).abs() <= tolerance);
        // Aquí no hay derivadas: solo redondeo, con masas y alturas de unas decenas.
        prop_assert!((energy.potential - potential).abs() <= 1e-10);
        let error = momentum - expected;
        // El momento crece además con la distancia al origen, de unos metros.
        prop_assert!(error.linear.norm() <= tolerance);
        prop_assert!(error.angular.norm() <= 10.0 * tolerance);
    }

    /// Principio de d'Alembert: el esfuerzo de una coordenada es el trabajo que hacen, al moverla sola,
    /// `m (ẍ − g)` de cada masa menos las fuerzas de fuera.
    #[test]
    fn inverse_dynamics_does_the_work_that_the_points_need(scene in scene(5)) {
        let efforts = inverse(&scene, &scene.state, &scene.loads, &scene.acceleration);
        let efforts = stack_efforts(scene.state.base.is_some(), &efforts);

        let accelerations = second_derivative(|t| world_points(&scene, &state_after(&scene, t)));
        let masses = world_points(&scene, &scene.state);
        let mut pushes: Vec<Vec3> = masses
            .iter()
            .zip(&accelerations)
            .map(|((m, _), a)| (*a - scene.loads.gravity) * *m)
            .collect();

        // Las fuerzas de fuera, como fuerzas corrientes: una en el origen del eslabón y, por cada eje,
        // un par de fuerzas opuestas en las puntas de un brazo de un metro.
        let poses = world_poses(&scene.model, &scene.state);
        let arms = [(Vec3::Y, Vec3::Z), (Vec3::Z, Vec3::X), (Vec3::X, Vec3::Y)];
        for (pose, ForceVec { angular, linear }) in poses.iter().zip(&scene.loads.external) {
            pushes.push(-(pose.rotation * *linear));
            for ((_, push), moment) in arms.iter().zip([angular.x, angular.y, angular.z]) {
                let push = pose.rotation * *push * moment;
                pushes.extend([-push, push]);
            }
        }
        let places = |state: &State| {
            let mut places = world_points(&scene, state);
            for pose in world_poses(&scene.model, state) {
                places.push((0.0, pose.translation));
                for (arm, _) in arms {
                    places.push((0.0, pose.point_to_parent(arm)));
                    places.push((0.0, pose.translation));
                }
            }
            places
        };

        for (index, effort) in efforts.iter().enumerate() {
            let moves = first_derivative(|step| places(&state_nudged(&scene, index, step)));
            prop_assert_eq!(moves.len(), pushes.len());
            let work: f64 = moves.iter().zip(&pushes).map(|(m, p)| m.dot(*p)).sum();
            let scale: f64 = moves.iter().zip(&pushes).map(|(m, p)| m.norm() * p.norm()).sum();
            prop_assert!(
                (effort - work).abs() <= DIFFERENCE_ERROR * (1.0 + scale),
                "coordinate {index}: {effort} != {work}, scale {scale}"
            );
        }
    }
}
