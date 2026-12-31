//! Coger el cubo: que se puede, sosteniéndolo solo con rozamiento, y que empujarlo no vale.
#![allow(clippy::unwrap_used)]

use mn_learn::tasks::{Pick, Start, Variety};
use mn_learn::{Audit, Environment, Random};
use mn_math::Vec3;

const SIZE: usize = 41;

/// Los pasos de quien sabe hacerlo: adónde va la mano, lo abierta que está y cuántos pasos de control tarda.
fn by_hand(task: &Pick, step: u32, cube: Vec3) -> [f32; 5] {
    let over = |place: Vec3, up: f64| place + Vec3::Z * up;
    let goal = Pick::goal();
    let (place, grip) = match step {
        0..90 => (over(cube, 0.08), 1.0),
        90..125 => (over(cube, 0.012), 1.0),
        125..145 => (over(cube, 0.012), -1.0),
        145..180 => (over(cube, 0.12), -1.0),
        180..265 => (over(goal, 0.07), -1.0),
        265..305 => (over(goal, 0.014), -1.0),
        305..325 => (over(goal, 0.014), 1.0),
        _ => (over(goal, 0.1), 1.0),
    };
    let wanted = Pick::from_above(place).unwrap();
    let now = &task.robot().state().positions;
    let mut action = [0.0; 5];
    for i in 0..4 {
        action[i] = (0.5 * (wanted[i] - now[i]) / 0.06) as f32;
    }
    action[4] = grip;
    action
}

fn play(task: &mut Pick, random: &mut Random, grip: bool) -> (bool, f64) {
    let mut sight = vec![0.0; SIZE];
    task.reset(random, &mut sight).unwrap();
    let cube = task.cube().position;
    let mut total = 0.0;
    for step in 0..400 {
        let mut action = by_hand(task, step, cube);
        if !grip {
            action[4] = 1.0;
        }
        total += f64::from(task.step(&action, random, &mut sight).unwrap().reward);
    }
    (task.solved(), total)
}

#[test]
fn the_steps_of_the_manual_work() {
    let mut task = Pick::new(Variety::USUAL, Start::Beginning).unwrap();
    task.watch(true);
    assert_eq!((task.observation_size(), task.action_size()), (SIZE, 5));
    let mut random = Random::new(0, 0);
    let mut worst = Audit::default();
    let (mut solved, mut paid, mut idle) = (0, 0.0, 0.0);
    for _ in 0..30 {
        let (good, total) = play(&mut task, &mut random, true);
        solved += u32::from(good);
        paid += total;
        worst = worst.worst(task.audit().unwrap());
    }
    println!("solved {solved} paid {} {worst:?}", paid / 30.0);
    for _ in 0..10 {
        // Lo mismo sin cerrar la mano: el cubo se queda en la mesa.
        let (good, total) = play(&mut task, &mut random, false);
        assert!(!good && task.cube().position.z < 0.05);
        idle += total;
    }
    println!("without gripping {}", idle / 10.0);
    assert!(solved >= 24, "{solved}");
    assert!(paid / 30.0 > 2.0 * idle / 10.0);
}

#[test]
fn from_above_puts_the_hand_there_looking_down() {
    let mut task = Pick::new(Variety::NONE, Start::Beginning).unwrap();
    let mut random = Random::new(1, 0);
    let mut sight = vec![0.0; SIZE];
    for _ in 0..50 {
        task.reset(&mut random, &mut sight).unwrap();
        // Al principio la mano está sobre la mesa y quieta: sus ángulos son los de su sitio.
        let wanted = Pick::from_above(task.tool()).unwrap();
        for (wanted, now) in wanted.iter().zip(&task.robot().state().positions) {
            assert!((wanted - now).abs() < 1e-9);
        }
        let palm = task.robot().model().find_link("palm").unwrap();
        let down = task.robot().link_pose(palm).rotation * Vec3::Z;
        assert!((down.z + 1.0).abs() < 1e-12);
    }
    assert_eq!(Pick::from_above(Vec3::new(0.5, 0.0, 0.1)), None);
    assert_eq!(Pick::from_above(Vec3::new(0.0, 0.0, 0.05)), None);
}

#[test]
fn exams_start_from_the_beginning_and_trainings_anywhere() {
    let mut random = Random::new(2, 0);
    let mut sight = vec![0.0; SIZE];
    let mut starts = |start: Start| {
        let mut task = Pick::new(Variety::USUAL, start).unwrap();
        // Lejos, encima y ya en la mano.
        let mut found = [0; 3];
        for _ in 0..400 {
            task.reset(&mut random, &mut sight).unwrap();
            let (cube, tool) = (task.cube().position, task.tool());
            let away = (cube - tool).norm();
            let fingers = &task.robot().state().positions[4..];
            let kind = if (away - 0.012).abs() < 1e-9 && fingers == [0.02, 0.02] {
                // Cogido de verdad: un paso después, los dos dedos lo tocan y no se ha movido.
                task.step(&[0.0, 0.0, 0.0, 0.0, -1.0], &mut random, &mut sight)
                    .unwrap();
                assert_eq!(sight[38], 1.0);
                assert!((task.cube().position - cube).norm() < 0.01);
                2
            } else {
                assert!((cube.z - 0.02).abs() < 1e-12);
                assert!(cube.x.hypot(cube.y) > 0.139 && cube.x.hypot(cube.y) < 0.271);
                usize::from(away < 0.061 && cube.x.hypot(cube.y) - tool.x.hypot(tool.y) < 1e-9)
            };
            found[kind] += 1;
        }
        found
    };
    let exams = starts(Start::Beginning);
    assert!(exams[0] > 395 && exams[2] == 0, "{exams:?}");
    let trainings = starts(Start::Anywhere);
    // Doscientas, cien y cien, con desviación de diez como mucho.
    assert!((150..250).contains(&trainings[0]), "{trainings:?}");
    assert!((60..140).contains(&trainings[1]) && (60..140).contains(&trainings[2]));
}

#[test]
fn it_sees_the_cube_from_the_hand() {
    let mut task = Pick::new(Variety::USUAL, Start::Anywhere).unwrap();
    let mut random = Random::new(3, 0);
    let mut sight = vec![0.0; SIZE];
    let close = |a: f32, b: f64| (f64::from(a) - b).abs() < 1e-5 * (1.0 + b.abs());
    let same =
        |seen: &[f32], v: Vec3| close(seen[0], v.x) && close(seen[1], v.y) && close(seen[2], v.z);
    for _ in 0..30 {
        task.reset(&mut random, &mut sight).unwrap();
        let mut before = task.cube().position;
        for _ in 0..10 {
            let action: [f32; 5] = std::array::from_fn(|_| random.between(-1.5, 1.5) as f32);
            task.step(&action, &mut random, &mut sight).unwrap();
            let state = task.robot().state();
            for joint in 0..6 {
                assert!(close(sight[3 * joint], state.positions[joint]));
                assert!(close(sight[3 * joint + 1], state.velocities[joint]));
            }
            // Lo abierta que se pide la mano: de cero a tres centímetros y medio.
            let asked = 0.0175 * (1.0 + f64::from(action[4].clamp(-1.0, 1.0)));
            for finger in 4..6 {
                assert!(close(
                    sight[3 * finger + 2],
                    asked - state.positions[finger]
                ));
            }
            let (tool, cube) = (task.tool(), task.cube().position);
            let (reach, carry) = (cube - tool, Pick::goal() - cube);
            assert!(same(&sight[18..], tool) && same(&sight[21..], reach));
            assert!(same(&sight[24..], reach * (reach.norm() + 0.02).recip()));
            assert!(same(&sight[27..], carry));
            assert!(same(&sight[30..], carry * (carry.norm() + 0.02).recip()));
            // La velocidad, en los ejes de la mesa: la de ahora se parece a la media del paso.
            let speed = (cube - before) * 50.0;
            let seen = Vec3::new(
                f64::from(sight[33]),
                f64::from(sight[34]),
                f64::from(sight[35]),
            );
            assert!((speed - seen).norm() < 0.6, "{speed:?} {seen:?}");
            assert!(close(sight[36].hypot(sight[37]), 1.0));
            before = cube;
        }
    }
}
