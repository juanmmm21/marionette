//! El brazo que llega a un punto: que la tarea es lo que dice, y que se puede hacer.
#![allow(clippy::unwrap_used)]

use mn_learn::tasks::{Reach, TaskError, Variety};
use mn_learn::{End, Environment, Outcome, Random};
use mn_math::Vec3;

/// Las posiciones de las cuatro articulaciones del brazo.
fn angles(task: &Reach) -> [f64; 4] {
    std::array::from_fn(|i| task.robot().state().positions[i])
}

/// La mano según las medidas del dibujo: tres tramos en un plano que gira con la cintura.
fn tool_at([waist, shoulder, elbow, wrist]: [f64; 4]) -> Vec3 {
    let (one, two, three) = (shoulder, shoulder + elbow, shoulder + elbow + wrist);
    let out = 0.18 * one.sin() + 0.16 * two.sin() + 0.08 * three.sin();
    let up = 0.12 + 0.18 * one.cos() + 0.16 * two.cos() + 0.08 * three.cos();
    Vec3::new(out * waist.cos(), out * waist.sin(), up)
}

/// Lleva la mano en línea recta hacia el punto, corrigiendo poco a poco. No sabe lo que pesa nada.
fn straight(task: &Reach) -> [f32; 4] {
    let now = angles(task);
    let away = task.target() - tool_at(now);
    let away = away * (0.03 / away.norm()).min(0.25);
    let columns: [Vec3; 4] = std::array::from_fn(|i| {
        let mut moved = now;
        moved[i] += 1e-6;
        (tool_at(moved) - tool_at(now)) * 1e6
    });
    // Mínimos cuadrados amortiguados, por descenso: son solo cuatro números.
    let mut turn = [0.0; 4];
    for _ in 0..200 {
        let left = (0..4).fold(away, |left, i| left - columns[i] * turn[i]);
        for i in 0..4 {
            turn[i] += 2.0 * (columns[i].dot(left) - 1e-4 * turn[i]);
        }
    }
    turn.map(|turn| (turn / 0.06) as f32)
}

fn play(
    task: &mut Reach,
    random: &mut Random,
    mut control: impl FnMut(&Reach) -> [f32; 4],
) -> Vec<Outcome> {
    let mut sight = vec![0.0; task.observation_size()];
    task.reset(random, &mut sight).unwrap();
    let mut outcomes = Vec::new();
    loop {
        let action = control(task);
        let outcome = task.step(&action, random, &mut sight).unwrap();
        outcomes.push(outcome);
        if outcome.end.is_some() {
            return outcomes;
        }
    }
}

#[test]
fn the_tool_is_where_the_drawing_says() {
    let mut task = Reach::new(Variety::USUAL).unwrap();
    let mut random = Random::new(3, 0);
    let mut sight = vec![0.0; 21];
    for _ in 0..50 {
        task.reset(&mut random, &mut sight).unwrap();
        assert!((task.tool() - tool_at(angles(&task))).norm() < 1e-12);
    }
}

#[test]
fn slow_corrections_are_enough_with_almost_any_arm() {
    let mut task = Reach::new(Variety::USUAL).unwrap();
    let mut random = Random::new(0, 0);
    let mut solved = 0;
    let mut worst = 0.0f64;
    for _ in 0..200 {
        let outcomes = play(&mut task, &mut random, straight);
        assert_eq!(outcomes.len(), 200);
        assert_eq!(outcomes.last().unwrap().end, Some(End::TimeUp));
        solved += u32::from(task.solved());
        worst = worst.max((task.target() - task.tool()).norm());
    }
    println!("solved {solved}, worst {worst}");
    assert!(solved > 160, "{solved}");
}

#[test]
fn doing_nothing_does_not_solve_it() {
    let mut task = Reach::new(Variety::USUAL).unwrap();
    let mut random = Random::new(1, 0);
    let solved = (0..100).filter(|_| {
        play(&mut task, &mut random, |_| [0.0; 4]);
        task.solved()
    });
    assert_eq!(solved.count(), 0);
}

#[test]
fn arms_start_in_the_clear_and_are_all_different() {
    let mut task = Reach::new(Variety::USUAL).unwrap();
    let mut random = Random::new(2, 0);
    let mut sight = vec![0.0; 21];
    let (mut masses, mut strengths, mut targets) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..300 {
        task.reset(&mut random, &mut sight).unwrap();
        let start = task.tool();
        let robot = task.robot();
        let shoulder = robot.model().find_joint("shoulder").unwrap();
        let palm = robot.model().find_link("palm").unwrap();
        masses.push(robot.model().links()[palm.index()].inertia.mass());
        strengths.push(robot.joint(shoulder).unwrap().motor.unwrap().stall_effort);
        targets.push(task.target());
        // Se queda donde está: en cinco centésimas no da tiempo a que nada caiga ni choque.
        let outcome = task.step(&[0.0; 4], &mut random, &mut sight).unwrap();
        assert!(outcome.reward > 0.0, "empieza tocando algo");
        assert!((task.tool() - start).norm() < 0.02);
        assert!(task.target().z > 0.03);
    }
    let range = |numbers: &[f64]| {
        let low = numbers.iter().copied().fold(f64::INFINITY, f64::min);
        (low, numbers.iter().copied().fold(0.0, f64::max))
    };
    // La palma pesa 0,12 ± 20 % más hasta 0,15 de carga. Con 300 tiradas se llega cerca de los extremos.
    let (low, high) = range(&masses);
    assert!(
        (0.096..0.125).contains(&low) && (0.255..0.294).contains(&high),
        "{low} {high}"
    );
    let (low, high) = range(&strengths);
    assert!(
        (2.4..2.45).contains(&low) && (3.55..3.6).contains(&high),
        "{low} {high}"
    );
    let far = targets.iter().map(|t| t.x.hypot(t.y)).fold(0.0, f64::max);
    assert!(far > 0.35 && targets.iter().any(|t| t.x < -0.2) && targets.iter().any(|t| t.x > 0.2));
}

#[test]
fn without_variety_the_arm_is_the_one_in_its_file() {
    let mut task = Reach::new(Variety::NONE).unwrap();
    let mut random = Random::new(2, 0);
    let mut sight = vec![0.0; 21];
    let before = task.robot().model().clone();
    let motors = |task: &Reach| {
        let robot = task.robot();
        robot
            .model()
            .link_ids()
            .map(|link| robot.joint(link))
            .collect::<Vec<_>>()
    };
    let bought = motors(&task);
    task.reset(&mut random, &mut sight).unwrap();
    assert_eq!(task.robot().model(), &before);
    assert_eq!(motors(&task), bought);
}

#[test]
fn variety_has_a_limit() {
    let more = Variety::USUAL.times(1.5).unwrap();
    assert!((more.mass - 0.3).abs() < 1e-12 && (more.load - 0.225).abs() < 1e-12);
    assert_eq!(Variety::USUAL.times(0.0), Ok(Variety::NONE));
    for factor in [2.0, -1.0, f64::INFINITY] {
        assert_eq!(
            Variety::USUAL.times(factor),
            Err(TaskError::TooVaried(factor))
        );
    }
    assert!(Variety::USUAL.times(f64::NAN).is_err());
}

#[test]
fn it_sees_its_joints_and_what_is_left() {
    let mut task = Reach::new(Variety::USUAL).unwrap();
    let mut random = Random::new(8, 0);
    let mut sight = vec![0.0; 21];
    task.reset(&mut random, &mut sight).unwrap();
    let close = |a: f32, b: f64| (f64::from(a) - b).abs() < 1e-6 * (1.0 + b.abs());
    let start = angles(&task);
    for turns in 1..=3 {
        // Lo que se pasa de uno no cuenta.
        task.step(&[1.0, -5.0, 0.5, 0.0], &mut random, &mut sight)
            .unwrap();
        let (now, speeds) = (angles(&task), &task.robot().state().velocities);
        let asked = [0.06, -0.06, 0.03, 0.0].map(|turn| turn * f64::from(turns));
        for i in 0..4 {
            assert!(close(sight[3 * i], now[i]) && close(sight[3 * i + 1], speeds[i]));
            assert!(close(sight[3 * i + 2], start[i] + asked[i] - now[i]), "{i}");
        }
        let (tool, away) = (task.tool(), task.target() - task.tool());
        let fine = away * (away.norm() + 0.02).recip();
        for (i, vector) in [tool, away, fine].into_iter().enumerate() {
            let seen = &sight[12 + 3 * i..][..3];
            assert!(
                close(seen[0], vector.x) && close(seen[1], vector.y) && close(seen[2], vector.z)
            );
        }
    }
}

#[test]
fn the_reward_is_for_being_near_without_touching_or_jerking() {
    let mut task = Reach::new(Variety::USUAL).unwrap();
    assert_eq!((task.observation_size(), task.action_size()), (21, 4));
    assert_eq!(task.longest_episode(), 200);
    let mut random = Random::new(4, 0);
    let mut sight = vec![0.0; 21];
    let near = |task: &Reach| {
        let away = (task.target() - task.tool()).norm();
        1.0 - 0.5 * (away / 0.2).tanh() - 0.5 * (away / 0.02).tanh()
    };
    // De lejos a cerca, con quien sabe llegar.
    let mut best = 0.0f64;
    task.reset(&mut random, &mut sight).unwrap();
    for _ in 0..200 {
        let action = straight(&task);
        let outcome = task.step(&action, &mut random, &mut sight).unwrap();
        let abrupt: f64 = action
            .iter()
            .map(|a| f64::from(a.clamp(-1.0, 1.0)).powi(2))
            .sum();
        assert!((near(&task) - 0.02 * abrupt - f64::from(outcome.reward)).abs() < 1e-6);
        best = best.max(near(&task));
    }
    assert!(best > 0.9, "{best}");
    let mut touched = 0;
    for _ in 0..5 {
        task.reset(&mut random, &mut sight).unwrap();
        // El hombro y el codo, hacia abajo hasta dar con la mesa.
        let side = angles(&task)[1].signum() as f32;
        for step in 0..60 {
            let action = [0.0, 0.5 * side, 0.3 * side, 0.0];
            let outcome = task.step(&action, &mut random, &mut sight).unwrap();
            let missing = near(&task) - 0.02 * (0.25 + 0.09) - f64::from(outcome.reward);
            let touches = (missing - 0.5).abs() < 1e-6;
            assert!(touches || missing.abs() < 1e-6, "{missing}");
            assert!(step > 0 || !touches);
            touched += u32::from(touches);
        }
    }
    assert!(touched > 20, "{touched}");
}

#[test]
fn postures_keep_away_from_the_table_and_the_base() {
    let mut task = Reach::new(Variety::NONE).unwrap();
    let mut random = Random::new(6, 0);
    let mut sight = vec![0.0; 21];
    let (mut lowest, mut inner, mut above) = (f64::INFINITY, f64::INFINITY, 0);
    for _ in 0..3000 {
        task.reset(&mut random, &mut sight).unwrap();
        let [_, shoulder, elbow, wrist] = angles(&task);
        let (one, two, three) = (shoulder, shoulder + elbow, shoulder + elbow + wrist);
        let elbow = (0.18 * one.sin(), 0.12 + 0.18 * one.cos());
        let wrist = (elbow.0 + 0.16 * two.sin(), elbow.1 + 0.16 * two.cos());
        let tip = (wrist.0 + 0.11 * three.sin(), wrist.1 + 0.11 * three.cos());
        for (out, up) in [elbow, wrist, tip] {
            lowest = lowest.min(up);
            if up < 0.25 {
                inner = inner.min(out.abs());
            } else {
                above += u32::from(out.abs() < 0.1);
            }
        }
    }
    // Hay tantas posturas que algunas quedan justo en el borde de lo que se permite.
    assert!((0.07..0.071).contains(&lowest), "{lowest}");
    assert!((0.15..0.151).contains(&inner), "{inner}");
    // Por encima de la base sí se puede pasar.
    assert!(above > 100, "{above}");
}
