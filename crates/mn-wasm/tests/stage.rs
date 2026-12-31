//! Lo que ve la página, sin página.
#![allow(clippy::unwrap_used)]

use mn_learn::{Level, LevelError, Policy, pack};
use mn_math::Vec3;
use mn_wasm::{Mind, Stage, StageError, TASKS};
use serde_json::Value;

const SECOND: u32 = 500;

/// Uno que solo aguanta la postura de la que parten las acciones.
fn still(task: &str) -> Stage {
    let mut stage = Stage::new(task).unwrap();
    stage.set_mind(Mind::Still).unwrap();
    stage
}

fn learned(text: &str) -> Vec<u8> {
    let lesson: Value = serde_json::from_str(text).unwrap();
    let policy: Policy = serde_json::from_value(lesson["policy"].clone()).unwrap();
    let level = Level {
        policy,
        solved: 9,
        exams: 10,
    };
    pack(&[level])
}

/// Uno que ya sabe.
fn skilled(task: &str) -> Stage {
    let mut stage = Stage::new(task).unwrap();
    let levels = match task {
        "hop" => learned(include_str!("../../../policies/hop.json")),
        _ => learned(include_str!("../../../policies/reach.json")),
    };
    stage.teach(&levels).unwrap();
    stage.set_mind(Mind::Learned(0)).unwrap();
    stage
}

/// Lo que hace cada forma, y dónde está su centro.
fn places(stage: &Stage) -> Vec<(f32, Vec3)> {
    let (shapes, poses) = (stage.shapes(), stage.poses());
    let poses = poses.as_chunks::<12>().0;
    let shapes = shapes.as_chunks::<5>().0;
    assert_eq!(shapes.len(), poses.len());
    let place = |p: &[f32; 12]| Vec3::new(p[9].into(), p[10].into(), p[11].into());
    let both = shapes.iter().zip(poses);
    both.map(|(shape, pose)| (shape[4], place(pose))).collect()
}

/// Lo más bajo y lo más alto a lo que llega el centro de una forma.
fn heights(stage: &Stage) -> (f64, f64) {
    let heights = places(stage).into_iter().map(|(_, place)| place.z);
    heights.fold((f64::MAX, f64::MIN), |(low, high), z| {
        (low.min(z), high.max(z))
    })
}

fn find(stage: &Stage, role: f32) -> (usize, Vec3) {
    let places = places(stage);
    let index = places.iter().position(|place| place.0 == role).unwrap();
    (index, places[index].1)
}

/// El centro del tronco, que es la primera forma.
fn trunk(stage: &Stage) -> Vec3 {
    places(stage)[0].1
}

/// El centro de masas del robot.
fn center(stage: &Stage) -> Vec3 {
    let robot = stage.robot();
    let links = robot.model().link_ids().zip(robot.model().links());
    let (sum, mass) = links.fold((Vec3::ZERO, 0.0), |(sum, mass), (id, link)| {
        let (pose, inertia) = (robot.link_pose(id), link.inertia);
        let moment = pose.rotation * inertia.first_moment() + pose.translation * inertia.mass();
        (sum + moment, mass + inertia.mass())
    });
    sum * f64::recip(mass)
}

/// La suma de lo que empujan los contactos, en pesos del robot.
fn support(stage: &Stage) -> f32 {
    let contacts = stage.contacts();
    let forces = contacts.as_chunks::<6>().0.iter().map(|c| c[5]);
    forces.sum()
}

#[test]
fn every_robot_has_a_pose_for_each_shape() {
    for task in TASKS {
        let mut stage = still(task);
        let shapes = stage.shapes();
        assert!(shapes.as_chunks::<5>().0.iter().all(|shape| shape[1] > 0.0));
        stage.step(SECOND / 2).unwrap();
        assert!(heights(&stage).0 > 0.0, "{task} sinks");
        assert!((stage.time() - 0.5).abs() < 1e-12);
    }
    let error = Stage::new("swim").err().unwrap();
    assert!(matches!(error, StageError::UnknownTask(_)));
    assert_eq!(error.to_string(), "no robot has learned to \"swim\"");
}

#[test]
fn a_pose_is_a_rotation_and_a_place() {
    let stage = still("walk");
    let (shapes, poses) = (stage.shapes(), stage.poses());
    for pose in poses.as_chunks::<12>().0 {
        let column = |i: usize| Vec3::new(pose[i].into(), pose[i + 1].into(), pose[i + 2].into());
        let (x, y, z) = (column(0), column(3), column(6));
        // Un giro a derechas, con lo que redondea `f32`.
        assert!((x.cross(y) - z).norm() < 1e-6);
        assert!((x.norm() - 1.0).abs() < 1e-6 && x.dot(y).abs() < 1e-6);
    }
    // El tronco, recto y a la altura a la que lo dejan las patas.
    assert_eq!((shapes[0], shapes[4]), (2.0, 0.0));
    assert_eq!(poses[6..9], [0.0, 0.0, 1.0]);
    assert!((0.2..0.25).contains(&poses[11]));
}

#[test]
fn discs_mark_the_joints_that_turn_with_a_motor() {
    let discs = |task| {
        let shapes = Stage::new(task).unwrap().shapes();
        let discs = shapes.as_chunks::<5>().0.iter().filter(|s| s[0] == 3.0);
        discs.inspect(|disc| assert_eq!(disc[4], 1.0)).count()
    };
    // El cabeceo del saltador gira libre, los dedos del brazo no giran, y la primera articulación de cada
    // pata no lleva nada que choque.
    assert_eq!(
        [discs("walk"), discs("hop"), discs("reach"), discs("pick")],
        [8, 3, 4, 4]
    );

    let shapes = Stage::new("walk").unwrap().shapes();
    let shapes = shapes.as_chunks::<5>().0;
    for (index, disc) in shapes.iter().enumerate().filter(|(_, s)| s[0] == 3.0) {
        // La forma del mismo eslabón va justo antes, con la bola del pie en medio si la hay.
        let limb = shapes[..index].iter().rfind(|s| s[0] == 1.0).unwrap();
        assert!(disc[1] < limb[1] && disc[2] > limb[1] && disc[2] < 1.5 * limb[1]);
    }
}

#[test]
fn each_thing_says_what_it_is() {
    let roles = |task| {
        let places = places(&Stage::new(task).unwrap());
        let count = |role| places.iter().filter(|place| place.0 == role).count();
        [count(2.0), count(3.0), count(4.0)]
    };
    // Un cubo y su pedestal; una bola; y nada más en los otros dos.
    assert_eq!(roles("pick"), [1, 1, 0]);
    assert_eq!(roles("reach"), [0, 0, 1]);
    assert_eq!(roles("walk"), [0; 3]);
    assert_eq!(roles("hop"), [0; 3]);
}

#[test]
fn motors_hold_the_robot_and_let_it_go() {
    let mut stage = still("walk");
    stage.step(2 * SECOND).unwrap();
    assert!(heights(&stage).1 > 0.18);
    stage.set_powered(false).unwrap();
    // Sin motores se queda en el suelo: nadie lo devuelve al principio.
    stage.step(4 * SECOND).unwrap();
    assert!(heights(&stage).1 < 0.12);
    stage.set_powered(true).unwrap();
    stage.step(3 * SECOND).unwrap();
    assert!(heights(&stage).1 > 0.18);
}

#[test]
fn starting_again_repeats_the_same_movement() {
    for task in TASKS {
        let mut stage = Stage::new(task).unwrap();
        let start = stage.poses();
        // Cinco segundos al azar: a los que andan les da tiempo a caerse y a que los levanten.
        stage.step(5 * SECOND).unwrap();
        let first = stage.poses();
        assert_ne!(start, first);
        stage.reset().unwrap();
        assert_eq!(stage.time(), 0.0);
        assert_eq!(stage.poses(), start);
        // Da igual cómo se repartan los pasos.
        for steps in [3, 30, 467, 4 * SECOND] {
            stage.step(steps).unwrap();
        }
        assert_eq!(stage.poses(), first, "{task}");
    }
}

#[test]
fn nobody_walks_by_chance_and_who_falls_starts_again() {
    let mut stage = Stage::new("hop").unwrap();
    let (mut lowest, mut highest_after) = (f64::MAX, 0.0f64);
    for _ in 0..60 {
        stage.step(SECOND / 10).unwrap();
        let height = trunk(&stage).z;
        lowest = lowest.min(height);
        if lowest < 0.2 {
            highest_after = highest_after.max(height);
        }
    }
    assert!(lowest < 0.2, "{lowest}");
    assert!(highest_after > 0.35, "{highest_after}");
    assert!((stage.time() - 6.0).abs() < 1e-9);
}

#[test]
fn nobody_is_lifted_while_held_or_without_power() {
    let low = |stage: &Stage| trunk(stage).z < 0.15;
    let mut stage = still("hop");
    let body = trunk(&stage);
    assert!(stage.grab(0, body).unwrap());
    stage.drag(Vec3::new(body.x + 0.3, body.y, 0.05)).unwrap();
    stage.step(4 * SECOND).unwrap();
    assert!(low(&stage), "{:?}", trunk(&stage));
    stage.release().unwrap();
    stage.step(2 * SECOND).unwrap();
    assert!(!low(&stage));

    stage.set_powered(false).unwrap();
    stage.step(4 * SECOND).unwrap();
    assert!(low(&stage), "{:?}", trunk(&stage));
}

#[test]
fn what_was_learned_shows() {
    let mut stage = skilled("hop");
    for (asked, order) in [(0.5, 0.5), (0.9, 0.9), (1.0, 5.0)] {
        stage.steer(order, 0.0);
        stage.step(3 * SECOND).unwrap();
        let start = trunk(&stage).x;
        stage.step(4 * SECOND).unwrap();
        let speed = (trunk(&stage).x - start) / 4.0;
        // El mismo margen que en su examen. Lo que no ha aprendido se queda en lo más parecido.
        assert!((speed - asked).abs() < 0.2 * asked, "{speed} {asked}");
    }
    // Lleva 21 segundos: el episodio de diez no se le acaba.
    assert!((stage.time() - 21.0).abs() < 1e-9);
    stage.steer(f64::NAN, 0.0);
    stage.step(SECOND).unwrap();
}

#[test]
fn levels_have_to_be_of_the_same_robot() {
    let mut stage = skilled("hop");
    assert_eq!((stage.levels()[0].solved, stage.levels().len()), (9, 1));
    let other = learned(include_str!("../../../policies/reach.json"));
    assert!(matches!(stage.teach(&other), Err(StageError::Misfit)));
    let broken = stage.teach(b"MNL1");
    assert!(matches!(
        broken,
        Err(StageError::Levels(LevelError::TooShort))
    ));
    assert_eq!(stage.levels().len(), 1);
    let missing = stage.set_mind(Mind::Learned(1));
    assert!(matches!(missing, Err(StageError::NoSuchLevel(1))));
    // Si le quitan lo que sabía, sigue como al principio.
    stage.teach(&pack(&[])).unwrap();
    stage.step(SECOND).unwrap();
}

/// Lo que hay de la mano a la bola. La mano está entre los dedos, que son las dos últimas formas del brazo.
fn miss(stage: &Stage) -> f64 {
    let places = places(stage);
    let (index, ball) = find(stage, 4.0);
    let fingers = (places[index - 1].1 + places[index - 2].1) * 0.5;
    (fingers - ball).norm()
}

#[test]
fn the_arm_follows_the_ball() {
    let mut stage = skilled("reach");
    let (ball, start) = find(&stage, 4.0);
    stage.step(2 * SECOND).unwrap();
    let near = miss(&stage);
    // Las puntas de los dedos no están justo donde se mide, pero siempre a lo mismo.
    assert!(near < 0.05, "{near}");
    // Pasado un rato, la bola se va sola a otra parte.
    stage.step(3 * SECOND).unwrap();
    assert!((find(&stage, 4.0).1 - start).norm() > 0.02);

    // La mano se la lleva sin tirones, aunque la coja por el borde, y la bola se queda donde se deja.
    let (_, now) = find(&stage, 4.0);
    let edge = Vec3::X * 0.01;
    assert!(stage.grab(ball, now + edge).unwrap());
    assert_eq!(stage.grabbed(), None);
    let place = Vec3::new(0.2, 0.1, 0.2);
    stage.drag(place + edge).unwrap();
    stage.release().unwrap();
    stage.step(15 * SECOND).unwrap();
    assert!((find(&stage, 4.0).1 - place).norm() < 1e-6);
    assert!((miss(&stage) - near).abs() < 0.01, "{}", miss(&stage));

    assert!(!stage.grab(ball, Vec3::X * f64::NAN).unwrap());
    // Ni bajo la mesa ni donde no llega.
    assert!(stage.grab(ball, place).unwrap());
    stage.drag(Vec3::new(3.0, 0.0, -1.0)).unwrap();
    let ball = find(&stage, 4.0).1;
    assert!(ball.z > 0.069 && ball.norm() < 0.42, "{ball:?}");
}

#[test]
fn the_cube_can_be_moved_and_the_pedestal_cannot() {
    let mut stage = still("pick");
    let (pedestal, place) = find(&stage, 3.0);
    assert!(!stage.grab(pedestal, place).unwrap());
    assert!(!stage.shove(pedestal, place, Vec3::X));
    let (cube, place) = find(&stage, 2.0);
    assert!(stage.grab(cube, place).unwrap());
    let up = Vec3::new(place.x, place.y, 0.3);
    stage.drag(up).unwrap();
    stage.step(2 * SECOND).unwrap();
    // El muelle va con lo que pesa el cubo, así que cede lo mismo que con un robot entero: g / 12².
    let hangs = up.z - find(&stage, 2.0).1.z;
    assert!((hangs - 9.81 / 144.0).abs() < 1e-3, "{hangs}");
    // Mientras alguien lo tiene, no se lo cambia de sitio nadie.
    stage.step(15 * SECOND).unwrap();
    assert!((stage.grabbed().unwrap() - find(&stage, 2.0).1).norm() < 1e-6);
    stage.release().unwrap();
    stage.step(SECOND).unwrap();
    let fallen = find(&stage, 2.0).1;
    // En la mesa, de pie: se mete lo que deja el motor de contactos.
    assert!((fallen.z - 0.02).abs() < 1e-3, "{fallen:?}");
    // Y si pasa el tiempo sin que nadie lo coja, aparece en otra parte.
    stage.step(11 * SECOND).unwrap();
    assert!((find(&stage, 2.0).1 - fallen).norm() > 0.01);
}

#[test]
fn a_hand_lifts_the_robot_and_lets_it_fall() {
    let mut stage = still("walk");
    stage.step(SECOND).unwrap();
    assert!((support(&stage) - 1.0).abs() < 1e-2, "{}", support(&stage));
    let hold = trunk(&stage) + Vec3::Z * 0.03;
    assert!(stage.grab(0, hold).unwrap());
    assert!((stage.grabbed().unwrap() - hold).norm() < 1e-6);
    let up = hold + Vec3::Z * 0.4;
    stage.drag(up).unwrap();
    stage.step(2 * SECOND).unwrap();
    // Cuelga por debajo de la mano lo que da de sí el muelle: g / 12² = 7 cm.
    let hangs = up.z - stage.grabbed().unwrap().z;
    assert!((hangs - 9.81 / 144.0).abs() < 1e-3, "{hangs}");
    assert!(stage.contacts().is_empty());
    stage.release().unwrap();
    assert_eq!(stage.grabbed(), None);
    stage.drag(up).unwrap();
    stage.step(2 * SECOND).unwrap();
    assert!(trunk(&stage).z < 0.25);
    assert!((support(&stage) - 1.0).abs() < 0.05);

    assert!(!stage.grab(1000, hold).unwrap());
    assert!(stage.grab(0, Vec3::X * f64::NAN).is_err());
    // Empezar de nuevo también suelta.
    assert!(stage.grab(0, hold).unwrap());
    stage.reset().unwrap();
    assert_eq!(stage.grabbed(), None);
    let start = trunk(&stage).z;
    stage.step(SECOND).unwrap();
    assert!((trunk(&stage).z - start).abs() < 0.04);
}

#[test]
fn a_shove_moves_the_robot_and_ends() {
    let mut stage = still("walk");
    stage.set_gravity(0.0).unwrap();
    // Primero, a un metro del suelo. Al soltarlo aún se balancea un poco: lo que cuenta es lo que cambia.
    assert!(stage.grab(0, trunk(&stage)).unwrap());
    stage.drag(Vec3::Z).unwrap();
    stage.step(8 * SECOND).unwrap();
    stage.release().unwrap();
    let speed = |stage: &mut Stage, steps: u32| {
        let start = center(stage);
        stage.step(steps).unwrap();
        (center(stage) - start) * (f64::from(SECOND) / f64::from(steps))
    };
    let before = speed(&mut stage, 50);
    assert!(stage.shove(0, trunk(&stage), Vec3::Y * 7.0));
    let during = speed(&mut stage, 20) - before;
    let after = speed(&mut stage, 100) - before;
    // Sin nada que lo frene, el robot entero se va a 0,6 m/s y sigue; mientras le empujan, va por la mitad. El
    // margen es lo que se pierde la cantidad de movimiento con este paso (ADR 0007).
    assert!((after - Vec3::Y * 0.6).norm() < 2e-3, "{after:?}");
    assert!((during - Vec3::Y * 0.3).norm() < 0.02, "{during:?}");

    let mut stage = still("walk");
    assert!(!stage.shove(1000, Vec3::ZERO, Vec3::Y));
    assert!(!stage.shove(0, Vec3::ZERO, Vec3::ZERO));
    assert!(!stage.shove(0, Vec3::X * f64::NAN, Vec3::Y));
    // Empezar de nuevo se lo quita de encima.
    let mut calm = still("walk");
    assert!(stage.shove(0, trunk(&stage), Vec3::Y));
    stage.reset().unwrap();
    stage.step(40).unwrap();
    calm.step(40).unwrap();
    assert_eq!(stage.poses(), calm.poses());
}

#[test]
fn the_floor_and_the_gravity_can_change() {
    let slid = |friction: f64| {
        let mut stage = still("walk");
        stage.set_friction(friction).unwrap();
        // El suelo elegido sigue ahí al empezar de nuevo.
        stage.reset().unwrap();
        stage.step(SECOND).unwrap();
        let start = trunk(&stage);
        assert!(stage.shove(0, start, Vec3::X));
        stage.step(SECOND).unwrap();
        (trunk(&stage) - start).norm()
    };
    assert!(slid(0.0) > 0.4, "{}", slid(0.0));
    assert!(slid(1.0) < 0.15, "{}", slid(1.0));

    let mut stage = still("walk");
    stage.set_gravity(1.62).unwrap();
    stage.reset().unwrap();
    stage.step(3 * SECOND).unwrap();
    assert!((support(&stage) - 1.62 / 9.81).abs() < 2e-3);
    assert!(stage.set_gravity(f64::NAN).is_err());
    assert!(stage.set_friction(-1.0).is_err());
}

#[test]
fn nothing_changes_place_until_the_arm_is_done_or_gives_up() {
    let mut stage = still("pick");
    let start = find(&stage, 2.0).1;
    // Nadie lo coge, pero aún está a tiempo.
    stage.step(5 * SECOND).unwrap();
    assert!((find(&stage, 2.0).1 - start).norm() < 1e-3);
}

#[test]
fn discs_turn_around_their_joints() {
    let stage = still("walk");
    let (shapes, poses) = (stage.shapes(), stage.poses());
    let pieces = shapes.as_chunks::<5>().0.iter();
    let mut seen = 0;
    for (_, pose) in pieces
        .zip(poses.as_chunks::<12>().0)
        .filter(|(shape, _)| shape[0] == 3.0)
    {
        // Los muslos y las rodillas giran alrededor del eje que va de un lado a otro del tronco.
        let along: f32 = (0..3).map(|i| poses[3 + i] * pose[6 + i]).sum();
        assert!(along.abs() > 0.99, "{along}");
        seen += 1;
    }
    assert_eq!(seen, 8);
}
