//! El saltador: que la tarea es lo que dice, y que el vigilante no ve trampas donde no las hay.
#![allow(clippy::unwrap_used)]

use mn_learn::tasks::{Hop, Variety};
use mn_learn::{Audit, End, Environment, Random};

const REST: [f64; 3] = [-0.4, 0.8, -0.4];
const SWING: [f64; 3] = [0.7, 0.7, 0.4];

fn sight() -> Vec<f32> {
    vec![0.0; 16]
}

/// Su sitio en el estado: avance, altura, giro, cadera, rodilla y tobillo.
fn state(task: &Hop) -> ([f64; 6], [f64; 6]) {
    let state = task.robot().state();
    (
        std::array::from_fn(|i| state.positions[i]),
        std::array::from_fn(|i| state.velocities[i]),
    )
}

#[test]
fn it_starts_just_above_the_ground_and_goes_nowhere_without_help() {
    let mut task = Hop::new(Variety::USUAL).unwrap();
    assert_eq!((task.observation_size(), task.action_size()), (16, 3));
    assert_eq!(task.longest_episode(), 500);
    let mut random = Random::new(0, 0);
    let mut sight = sight();
    let (mut speeds, mut falls) = (Vec::new(), 0);
    for _ in 0..100 {
        task.reset(&mut random, &mut sight).unwrap();
        speeds.push(task.asked_speed());
        assert_eq!(task.average_speed(), 0.0);
        assert!(!task.is_on_the_ground());
        // En dos décimas ha llegado al suelo, y solo con el pie.
        let mut landed = false;
        for _ in 0..10 {
            let outcome = task.step(&[0.0; 3], &mut random, &mut sight).unwrap();
            assert_eq!(outcome.end, None);
            landed |= task.is_on_the_ground();
        }
        assert!(landed);
        let end = loop {
            let outcome = task.step(&[0.0; 3], &mut random, &mut sight).unwrap();
            if let Some(end) = outcome.end {
                break end;
            }
        };
        // Con suerte se queda de pie sobre la planta, pero no avanza.
        falls += u32::from(end == End::Failed);
        assert!(!task.solved());
    }
    // Alguna vez se cae. Si dobla la cadera sin parar, siempre.
    assert!((1..50).contains(&falls), "{falls}");
    for _ in 0..20 {
        task.reset(&mut random, &mut sight).unwrap();
        let fall = (0..500).find_map(|_| {
            let outcome = task.step(&[1.0, 0.0, 0.0], &mut random, &mut sight);
            outcome.unwrap().end
        });
        assert_eq!(fall, Some(End::Failed));
    }
    let low = speeds.iter().copied().fold(f64::INFINITY, f64::min);
    let high = speeds.iter().copied().fold(0.0, f64::max);
    assert!(
        (0.4..0.45).contains(&low) && (0.95..1.0).contains(&high),
        "{low} {high}"
    );
}

#[test]
fn it_sees_itself_and_is_paid_for_the_speed_it_is_asked() {
    let mut task = Hop::new(Variety::USUAL).unwrap();
    let mut random = Random::new(1, 0);
    let mut sight = sight();
    let close = |a: f32, b: f64| (f64::from(a) - b).abs() < 1e-5 * (1.0 + b.abs());
    let mut both = [0; 2];
    for _ in 0..10 {
        task.reset(&mut random, &mut sight).unwrap();
        let mut last = [0.0; 3];
        let mut start = task.place();
        let first = start;
        for step in 1..=25 {
            let action: [f32; 3] = std::array::from_fn(|_| random.between(-1.5, 1.5) as f32);
            let outcome = task.step(&action, &mut random, &mut sight).unwrap();
            let held = action.map(|a| f64::from(a).clamp(-1.0, 1.0));
            let (at, moving) = state(&task);
            assert_eq!(task.place(), at[0]);
            let ground = task.is_on_the_ground();
            both[usize::from(ground)] += 1;
            let mut expected = vec![at[1], at[2], moving[0], moving[1], moving[2]];
            expected.extend([task.asked_speed(), f64::from(u8::from(ground))]);
            for i in 0..3 {
                expected.extend([at[3 + i], moving[3 + i], held[i]]);
            }
            for (seen, expected) in sight.iter().zip(expected) {
                assert!(close(*seen, expected), "{seen} {expected}");
            }

            let off = ((task.place() - start) / 0.02 - task.asked_speed()) / 0.3;
            let abrupt: f64 = (0..3).map(|i| (held[i] - last[i]).powi(2)).sum();
            let straight = 1.0 - (at[2] / 0.8).powi(2);
            let reward = 0.8 * (-off * off).exp() + 0.2 * straight - 0.02 * abrupt;
            assert!(close(outcome.reward, reward), "{} {reward}", outcome.reward);
            let average = (task.place() - first) / (0.02 * f64::from(step));
            assert!((task.average_speed() - average).abs() < 1e-9);
            (start, last) = (task.place(), held);
            if outcome.end.is_some() {
                break;
            }
        }
    }
    assert!(both.iter().all(|&count| count > 20), "{both:?}");
}

#[test]
fn motors_go_where_the_action_says() {
    let mut task = Hop::new(Variety::NONE).unwrap();
    let mut random = Random::new(1, 0);
    let mut sight = sight();
    task.reset(&mut random, &mut sight).unwrap();
    // En el aire las tres articulaciones llegan a donde se les pide, antes de caer.
    let action = [0.3f32, -0.4, 0.5];
    for _ in 0..4 {
        task.step(&action, &mut random, &mut sight).unwrap();
    }
    let (at, _) = state(&task);
    for i in 0..3 {
        let asked = REST[i] + SWING[i] * f64::from(action[i]);
        assert!(
            (at[3 + i] - asked).abs() < 0.12,
            "{i}: {} {asked}",
            at[3 + i]
        );
    }
}

/// Lo que ve el vigilante mientras el saltador patalea.
fn flail() -> Audit {
    let mut task = Hop::new(Variety::USUAL).unwrap();
    assert_eq!(task.audit(), None);
    task.watch(true);
    let mut random = Random::new(2, 0);
    let mut sight = sight();
    let mut worst = Audit::default();
    for _ in 0..40 {
        task.reset(&mut random, &mut sight).unwrap();
        assert_eq!(task.audit(), Some(Audit::default()));
        for _ in 0..100 {
            let action: [f32; 3] = std::array::from_fn(|_| random.between(-1.0, 1.0) as f32);
            let outcome = task.step(&action, &mut random, &mut sight).unwrap();
            if outcome.end.is_some() {
                break;
            }
        }
        worst = worst.worst(task.audit().unwrap());
    }
    worst
}

#[test]
fn the_auditor_finds_nothing_in_an_honest_robot() {
    let audit = flail();
    // m g Δv dt / 2 con menos de dos kilos y dos metros por segundo: 0,04 J.
    assert!(audit.created_energy < 0.04, "{audit:?}");
    assert!(audit.work > 100.0, "{audit:?}");
    // Lo que se deja meter una forma antes de empujar.
    assert!(audit.overlap < 1e-3, "{audit:?}");
    // Lo que falta por converger en el peor golpe: milésimas de cinco newtons metro.
    assert!(audit.excess_effort < 0.02, "{audit:?}");
}

#[test]
fn it_starts_crouched_in_a_different_way_each_time() {
    let mut task = Hop::new(Variety::USUAL).unwrap();
    let mut random = Random::new(3, 0);
    let mut sight = sight();
    // Lo menos y lo más que se aparta cada ángulo de la postura de partida: el cuerpo y los tres motores.
    let (mut low, mut high) = ([0.0f64; 4], [0.0f64; 4]);
    for _ in 0..500 {
        task.reset(&mut random, &mut sight).unwrap();
        let ([forward, lift, tilt, hip, knee, ankle], speeds) = state(&task);
        assert_eq!((forward, speeds), (0.0, [0.0; 6]));
        // Del pie al cuerpo: suela, espinilla y muslo, y dos centímetros de aire.
        let height = 0.035 + 0.16 * (tilt + hip).cos() + 0.16 * (tilt + hip + knee).cos();
        assert!((lift - height).abs() < 1e-12);
        for (i, off) in [tilt, hip + 0.4, knee - 0.8, ankle + 0.4]
            .into_iter()
            .enumerate()
        {
            low[i] = low[i].min(off);
            high[i] = high[i].max(off);
        }
    }
    for (i, spread) in [0.05, 0.1, 0.1, 0.1].into_iter().enumerate() {
        assert!((low[i] + spread).abs() < 0.04 * spread, "{low:?}");
        assert!((high[i] - spread).abs() < 0.04 * spread, "{high:?}");
    }
}
