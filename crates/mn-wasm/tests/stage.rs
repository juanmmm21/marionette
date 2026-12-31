//! Lo que ve la página, sin página.
#![allow(clippy::unwrap_used)]

use mn_math::Vec3;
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

/// El centro del tronco, que es la primera forma.
fn trunk(stage: &Stage) -> Vec3 {
    let pose = stage.poses();
    Vec3::new(pose[9].into(), pose[10].into(), pose[11].into())
}

/// La suma de lo que empujan los contactos, en pesos del robot.
fn support(stage: &Stage) -> f32 {
    let contacts = stage.contacts();
    let forces = contacts.as_chunks::<6>().0.iter().map(|c| c[5]);
    forces.sum()
}

#[test]
fn robots_start_in_the_pose_they_hold() {
    // Con los motores puestos, nadie se aleja de como empieza más que lo que cede al apoyarse.
    for (entry, seconds) in ROBOTS.iter().zip([1.0, 1.0, 0.3]) {
        let mut stage = Stage::new(entry.name).unwrap();
        let start = stage.robot().state().positions.clone();
        stage.step((seconds / 1e-3) as u32).unwrap();
        for (now, start) in stage.robot().state().positions.iter().zip(&start) {
            assert!((now - start).abs() < 0.08, "{}: {now} {start}", entry.name);
        }
    }
}

#[test]
fn discs_stick_out_a_little_from_what_they_move() {
    let shapes = Stage::new("quadruped").unwrap().shapes();
    let shapes = shapes.as_chunks::<4>().0;
    let discs = shapes.iter().enumerate().filter(|(_, s)| s[0] == 3.0);
    for (index, disc) in discs {
        // La forma del mismo eslabón va justo antes, con la bola del pie en medio si la hay.
        let limb = shapes[..index].iter().rfind(|s| s[0] == 1.0).unwrap();
        assert!(disc[1] < limb[1] && disc[2] > limb[1] && disc[2] < 1.5 * limb[1]);
    }
}

#[test]
fn a_hand_lifts_the_robot_and_lets_it_fall() {
    let mut stage = Stage::new("quadruped").unwrap();
    stage.step(1000).unwrap();
    assert!((support(&stage) - 1.0).abs() < 1e-3);
    let hold = trunk(&stage) + Vec3::Z * 0.03;
    assert!(stage.grab(0, hold).unwrap());
    assert!((stage.grabbed().unwrap() - hold).norm() < 1e-6);
    let up = hold + Vec3::Z * 0.4;
    stage.drag(up).unwrap();
    stage.step(2000).unwrap();
    // Cuelga por debajo de la mano lo que da de sí el muelle: g / 12² = 7 cm.
    let hangs = up.z - stage.grabbed().unwrap().z;
    assert!((hangs - 9.81 / 144.0).abs() < 1e-3, "{hangs}");
    assert_eq!(stage.contacts(), []);
    stage.release().unwrap();
    assert_eq!(stage.grabbed(), None);
    stage.drag(up).unwrap();
    stage.step(1500).unwrap();
    assert!(trunk(&stage).z < 0.25);
    assert!((support(&stage) - 1.0).abs() < 0.05);

    assert!(!stage.grab(1000, hold).unwrap());
    assert!(stage.grab(0, Vec3::X * f64::NAN).is_err());
    // Empezar de nuevo también suelta.
    assert!(stage.grab(0, hold).unwrap());
    stage.reset().unwrap();
    assert_eq!(stage.grabbed(), None);
}

#[test]
fn a_shove_moves_the_robot_and_ends() {
    let mut stage = Stage::new("quadruped").unwrap();
    stage.set_gravity(0.0).unwrap();
    let speed = |stage: &Stage| {
        let start = trunk(stage);
        let mut later = stage.clone();
        later.step(500).unwrap();
        (trunk(&later) - start) * 2.0
    };
    assert!(stage.shove(0, trunk(&stage), Vec3::Y * 7.0));
    stage.step(40).unwrap();
    // Sin suelo que lo frene, todo el robot se va a 0,6 m/s; el tronco, a algo parecido.
    let shoved = speed(&stage);
    assert!((shoved.y - 0.6).abs() < 0.12, "{shoved:?}");
    stage.step(200).unwrap();
    assert!((speed(&stage).y - 0.6).abs() < 0.06);

    assert!(!stage.shove(1000, Vec3::ZERO, Vec3::Y));
    assert!(!stage.shove(0, Vec3::ZERO, Vec3::ZERO));
    assert!(!stage.shove(0, Vec3::X * f64::NAN, Vec3::Y));
    // Empezar de nuevo se lo quita de encima.
    assert!(stage.shove(0, trunk(&stage), Vec3::Y));
    stage.reset().unwrap();
    stage.step(40).unwrap();
    assert!(trunk(&stage).y.abs() < 1e-6);
}

#[test]
fn the_floor_and_the_gravity_can_change() {
    let slid = |friction: f64| {
        let mut stage = Stage::new("quadruped").unwrap();
        stage.set_friction(friction).unwrap();
        stage.step(500).unwrap();
        assert!(stage.shove(0, trunk(&stage), Vec3::X));
        stage.step(1000).unwrap();
        trunk(&stage).x
    };
    assert!(slid(0.0) > 0.4, "{}", slid(0.0));
    assert!(slid(1.0) < 0.15, "{}", slid(1.0));

    let mut stage = Stage::new("quadruped").unwrap();
    stage.set_gravity(1.62).unwrap();
    stage.step(2000).unwrap();
    assert!((support(&stage) - 1.62 / 9.81).abs() < 1e-3);
    assert!(stage.set_gravity(f64::NAN).is_err());
    assert!(stage.set_friction(-1.0).is_err());
}
