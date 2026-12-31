//! Lo que ve la página, sin página.
#![allow(clippy::unwrap_used)]

use mn_wasm::{ROBOTS, Stage, StageError};

/// Lo más bajo y lo más alto a lo que llega el centro de una forma.
fn heights(stage: &Stage) -> (f32, f32) {
    let poses = stage.poses();
    let heights = poses.as_chunks::<12>().0.iter().map(|pose| pose[11]);
    heights.fold((f32::MAX, f32::MIN), |(low, high), z| {
        (low.min(z), high.max(z))
    })
}

#[test]
fn every_robot_has_a_pose_for_each_shape() {
    for entry in ROBOTS {
        let mut stage = Stage::new(entry.name).unwrap();
        let shapes = stage.shapes();
        assert_eq!(shapes.len() / 4 * 12, stage.poses().len());
        assert!(shapes.as_chunks::<4>().0.iter().all(|shape| shape[1] > 0.0));
        stage.step(500).unwrap();
        assert!(heights(&stage).0 > 0.0, "{} sinks", entry.name);
        assert!((stage.time() - 0.5).abs() < 1e-12);
    }
    let error = Stage::new("dragon").unwrap_err();
    assert!(matches!(error, StageError::UnknownRobot(_)));
    assert_eq!(error.to_string(), "there is no robot called \"dragon\"");
}

#[test]
fn a_pose_is_a_rotation_and_a_place() {
    let stage = Stage::new("quadruped").unwrap();
    let shapes = stage.shapes();
    let poses = stage.poses();
    // El tronco, que está recto a la altura a la que empieza.
    assert_eq!(shapes[0], 2.0);
    assert_eq!(
        poses[..12],
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.25]
    );
    // Los discos van a lo largo de su eje, que en las patas es de lado a lado.
    let discs = shapes
        .as_chunks::<4>()
        .0
        .iter()
        .zip(poses.as_chunks::<12>().0)
        .filter(|(shape, _)| shape[0] == 3.0);
    let axes: Vec<_> = discs
        .map(|(_, pose)| [pose[6].abs().round(), pose[7].abs().round()])
        .collect();
    assert_eq!(axes, [[0.0, 1.0]; 8]);
}

#[test]
fn only_joints_with_a_motor_get_a_disc() {
    let discs = |name| {
        let shapes = Stage::new(name).unwrap().shapes();
        let kinds = shapes.as_chunks::<4>().0.iter().map(|shape| shape[0]);
        kinds.filter(|kind| *kind == 3.0).count()
    };
    // El cabeceo del saltador gira libre, y los dedos del brazo no giran.
    assert_eq!(discs("hopper"), 3);
    assert_eq!(discs("arm"), 4);
}

#[test]
fn motors_hold_the_robot_and_let_it_go() {
    let mut stage = Stage::new("quadruped").unwrap();
    stage.step(1500).unwrap();
    assert!(heights(&stage).1 > 0.18);
    stage.set_powered(false).unwrap();
    stage.step(1500).unwrap();
    assert!(heights(&stage).1 < 0.12);
}

#[test]
fn starting_again_repeats_the_same_movement() {
    let mut stage = Stage::new("hopper").unwrap();
    let start = stage.poses();
    stage.step(700).unwrap();
    let first = stage.poses();
    assert_ne!(start, first);
    stage.reset().unwrap();
    assert_eq!(stage.time(), 0.0);
    assert_eq!(stage.poses(), start);
    stage.step(700).unwrap();
    assert_eq!(stage.poses(), first);
    // Sin motores sigue sin ellos.
    stage.set_powered(false).unwrap();
    stage.reset().unwrap();
    stage.step(700).unwrap();
    assert_ne!(stage.poses(), first);
}
