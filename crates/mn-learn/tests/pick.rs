//! Coger el cubo: que se puede, sosteniéndolo solo con rozamiento, y que empujarlo no vale.
#![allow(clippy::unwrap_used)]

use mn_learn::tasks::{Pick, Start, Variety};
use mn_learn::{Audit, End, Environment, Random};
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
    assert!(worst.work > 1.0);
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
            // Cuánto está girado el cubo respecto a la mano, contando que cada cuarto de vuelta es igual.
            let palm = task.robot().model().find_link("palm").unwrap();
            let hand = task.robot().link_pose(palm).rotation * Vec3::Y;
            let edge = task.cube().orientation.to_rotation() * Vec3::X;
            let along = Vec3::new(
                edge.x * hand.x + edge.y * hand.y,
                edge.y * hand.x - edge.x * hand.y,
                0.0,
            );
            // Doblar el ángulo dos veces: (c² - s², 2cs).
            let twice = |v: Vec3| Vec3::new(v.x * v.x - v.y * v.y, 2.0 * v.x * v.y, 0.0);
            let turned = twice(twice(along * along.norm().recip()));
            assert!(close(sight[36], turned.x) && close(sight[37], turned.y));
            before = cube;
        }
    }
}

#[test]
fn it_is_paid_for_what_was_decided() {
    let near = |distance: f64, scale: f64| 1.0 - (distance / scale).tanh();
    let mut task = Pick::new(Variety::USUAL, Start::Beginning).unwrap();
    assert_eq!(task.longest_episode(), 400);
    let mut random = Random::new(4, 0);
    let mut sight = vec![0.0; SIZE];
    let (mut carried, mut left) = (0, 0);
    for _ in 0..12 {
        task.reset(&mut random, &mut sight).unwrap();
        let start = task.cube().position;
        let mut resting = 0;
        for step in 0..400 {
            let action = by_hand(&task, step, start);
            let outcome = task.step(&action, &mut random, &mut sight).unwrap();
            let end = (step == 399).then_some(End::TimeUp);
            assert_eq!(outcome.end, end);

            let (tool, cube) = (task.tool(), task.cube().position);
            let away = cube - Pick::goal();
            let placed = away.x.hypot(away.y) < 0.025 && away.z.abs() < 0.004;
            let (gripped, touched) = (sight[38] == 1.0, sight[39] == 1.0);
            assert_eq!(sight[40] == 1.0, placed);
            assert!(touched || !gripped);
            let up = cube.z - 0.02;
            // En el aire solo lo pueden sostener los dos dedos.
            if (150..180).contains(&step) && up > 0.03 {
                assert!(gripped);
            }
            let reach = (cube - tool).norm();
            let earned = if placed {
                let free = if touched { 0.0 } else { 0.5 };
                left += 1;
                1.2 + free + 0.3 * (reach / 0.08).min(1.0)
            } else {
                let holding = if gripped { 1.0 } else { 0.0 };
                let lift = holding * (up.max(0.0) / 0.06).min(1.0);
                carried += u32::from(lift > 0.0);
                0.2 * near(reach, 0.1)
                    + 0.1 * holding
                    + lift * (0.3 + 0.5 * near(away.norm(), 0.15))
            };
            let abrupt: f64 = action[..4]
                .iter()
                .map(|&a| f64::from(a.clamp(-1.0, 1.0)).powi(2))
                .sum();
            let expected = earned - 0.01 * abrupt;
            assert!(
                (f64::from(outcome.reward) - expected).abs() < 1e-6,
                "{} {expected}",
                outcome.reward
            );
            resting = if placed && !touched { resting + 1 } else { 0 };
            assert_eq!(task.solved(), resting >= 25);
        }
    }
    println!("carried {carried} left {left}");
    assert!(carried > 500 && left > 500);
}

#[test]
fn fingers_that_close_on_nothing_hold_nothing() {
    let mut task = Pick::new(Variety::NONE, Start::Beginning).unwrap();
    let mut random = Random::new(5, 0);
    let mut sight = vec![0.0; SIZE];
    task.reset(&mut random, &mut sight).unwrap();
    for _ in 0..50 {
        task.step(&[0.0, 0.0, 0.0, 0.0, -1.0], &mut random, &mut sight)
            .unwrap();
        assert_eq!(sight[38..41], [0.0; 3]);
    }
    // Y se han cerrado de verdad.
    assert!(task.robot().state().positions[4] < 0.002);
}

#[test]
fn cubes_and_hands_start_all_over_the_table() {
    let mut task = Pick::new(Variety::USUAL, Start::Beginning).unwrap();
    let mut random = Random::new(6, 0);
    let mut sight = vec![0.0; SIZE];
    // Distancia y ángulo del cubo, y altura de la mano sobre él.
    let limits = [(0.14, 0.27), (-0.7, 2.4), (0.08, 0.2)];
    let mut seen = [(f64::INFINITY, f64::NEG_INFINITY); 3];
    let mut turned = 0.0f64;
    for _ in 0..1000 {
        task.reset(&mut random, &mut sight).unwrap();
        let (cube, tool) = (task.cube(), task.tool());
        let place = cube.position;
        let numbers = [
            place.x.hypot(place.y),
            place.y.atan2(place.x),
            tool.z - 0.02,
        ];
        for (seen, number) in seen.iter_mut().zip(numbers) {
            *seen = (seen.0.min(number), seen.1.max(number));
        }
        let edge = cube.orientation.to_rotation() * Vec3::X;
        assert!(edge.y >= 0.0);
        turned = turned.max(edge.y.atan2(edge.x));
    }
    for ((least, most), (low, high)) in seen.into_iter().zip(limits) {
        let near = 0.02 * (high - low);
        assert!(least > low - 1e-9 && least < low + near, "{least} {low}");
        assert!(most < high + 1e-9 && most > high - near, "{most} {high}");
    }
    assert!(turned > 3.0);
}
