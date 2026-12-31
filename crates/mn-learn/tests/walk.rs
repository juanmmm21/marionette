//! El cuadrúpedo: que la tarea es lo que dice, y que los empujones empujan.
#![allow(clippy::unwrap_used)]

use mn_learn::tasks::{Order, Variety, Walk};
use mn_learn::{Audit, End, Environment, Random};
use mn_math::Vec3;

const SIZE: usize = 52;

fn start(variety: Variety, seed: u64) -> (Walk, Random, Vec<f32>) {
    let mut task = Walk::new(variety).unwrap();
    let mut random = Random::new(seed, 0);
    let mut sight = vec![0.0; SIZE];
    task.reset(&mut random, &mut sight).unwrap();
    (task, random, sight)
}

#[test]
fn it_stands_still_when_nothing_is_done() {
    let (mut task, mut random, mut sight) = start(Variety::NONE, 0);
    assert_eq!((task.observation_size(), task.action_size()), (SIZE, 12));
    assert_eq!(task.longest_episode(), 500);
    // Antes del primer empujón, que no llega hasta el segundo.
    for _ in 0..50 {
        let outcome = task.step(&[0.0; 12], &mut random, &mut sight).unwrap();
        assert_eq!(outcome.end, None);
    }
    let base = task.robot().state().base.unwrap();
    let height = 0.24 * 0.7f64.cos() + 0.015;
    assert!(
        (base.position.z - height).abs() < 0.015,
        "{}",
        base.position.z
    );
    // De pie, con los cuatro pies y sin inclinarse.
    assert_eq!(sight[12..16], [1.0; 4]);
    assert!(sight[2] > 0.999);
}

#[test]
fn standing_solves_only_the_order_to_stand() {
    // Los empujones más flojos no lo mueven del sitio, así que lo que decide es la orden.
    let (mut solved, mut wrong) = (0, 0);
    let (mut task, mut random, mut sight) = start(Variety::NONE, 1);
    for _ in 0..60 {
        task.reset(&mut random, &mut sight).unwrap();
        let end = loop {
            let outcome = task.step(&[0.0; 12], &mut random, &mut sight).unwrap();
            if let Some(end) = outcome.end {
                break end;
            }
        };
        let order = task.order();
        let still = order.forward.hypot(order.sideways) < 0.09 && order.turn.abs() < 0.19;
        let moving = order.forward.hypot(order.sideways) > 0.11 || order.turn.abs() > 0.21;
        if end == End::TimeUp && still {
            assert!(task.solved(), "{order:?}");
            solved += 1;
        } else if moving {
            assert!(!task.solved(), "{order:?}");
            wrong += 1;
        }
    }
    assert!(solved > 0 && wrong > 30, "{solved} {wrong}");
}

#[test]
fn it_sees_itself_from_the_inside() {
    let (mut task, mut random, mut sight) = start(Variety::USUAL, 3);
    let close = |a: f32, b: f64| (f64::from(a) - b).abs() < 1e-5 * (1.0 + b.abs());
    for _ in 0..40 {
        let action: [f32; 12] = std::array::from_fn(|_| random.between(-1.5, 1.5) as f32);
        let outcome = task.step(&action, &mut random, &mut sight).unwrap();
        assert!(outcome.reward >= 0.0);
        let state = task.robot().state();
        let base = state.base.unwrap();
        let up = base.orientation.to_rotation().inverse() * Vec3::Z;
        let (linear, angular) = (base.velocity.linear, base.velocity.angular);
        let order = task.order();
        let mut expected = Vec::new();
        for v in [up, linear, angular] {
            expected.extend([v.x, v.y, v.z]);
        }
        expected.extend([order.forward, order.sideways, order.turn]);
        for (seen, expected) in sight.iter().zip(&expected) {
            assert!(close(*seen, *expected));
        }
        for joint in 0..12 {
            let seen = &sight[16 + 3 * joint..][..3];
            assert!(close(seen[0], state.positions[joint]));
            assert!(close(seen[1], state.velocities[joint]));
            assert_eq!(seen[2], action[joint].clamp(-1.0, 1.0));
        }
        let doing = task.doing();
        assert_eq!(
            (doing.forward, doing.sideways, doing.turn),
            (linear.x, linear.y, angular.z)
        );
        if outcome.end.is_some() {
            task.reset(&mut random, &mut sight).unwrap();
        }
    }
}

#[test]
fn orders_are_all_sorts_and_change_half_way() {
    let (mut task, mut random, mut sight) = start(Variety::NONE, 4);
    let mut orders = Vec::new();
    let mut changes = 0;
    for _ in 0..1000 {
        task.reset(&mut random, &mut sight).unwrap();
        orders.push(task.order());
    }
    for _ in 0..10 {
        task.reset(&mut random, &mut sight).unwrap();
        let first = task.order();
        for step in 1..=500 {
            let outcome = task.step(&[0.0; 12], &mut random, &mut sight).unwrap();
            if step < 250 {
                assert_eq!(task.order(), first);
            }
            if step == 250 {
                changes += u32::from(task.order() != first);
            }
            if outcome.end.is_some() {
                break;
            }
        }
    }
    assert!(changes >= 5, "{changes}");
    let still = orders
        .iter()
        .filter(|&&order| order == Order::default())
        .count();
    // Cien de mil, con desviación diez.
    assert!((60..140).contains(&still), "{still}");
    for (value, low, high) in [
        ((|o| o.forward) as fn(&Order) -> f64, -0.3, 0.6),
        (|o| o.sideways, -0.2, 0.2),
        (|o| o.turn, -0.8, 0.8),
    ] {
        let least = orders.iter().map(value).fold(f64::INFINITY, f64::min);
        let most = orders.iter().map(value).fold(f64::NEG_INFINITY, f64::max);
        let near = 0.02 * (high - low);
        assert!(least >= low && least < low + near && most <= high && most > high - near);
    }
}

#[test]
fn pushes_push_and_the_auditor_knows_whose_energy_it_is() {
    let (mut task, mut random, mut sight) = start(Variety::NONE, 5);
    task.watch(true);
    let mut worst = Audit::default();
    let (mut shoved, mut fastest) = (0, 0.0f64);
    for _ in 0..40 {
        task.reset(&mut random, &mut sight).unwrap();
        let mut peak = 0.0f64;
        for step in 0..260 {
            let outcome = task.step(&[0.0; 12], &mut random, &mut sight).unwrap();
            let doing = task.doing();
            if step >= 45 {
                peak = peak.max(doing.forward.hypot(doing.sideways));
            }
            if outcome.end.is_some() {
                break;
            }
        }
        worst = worst.worst(task.audit().unwrap());
        shoved += u32::from(peak > 0.05);
        fastest = fastest.max(peak);
    }
    // De pie sobre las cuatro patas, el suelo se queda con la mitad larga del empujón.
    assert!(
        shoved > 20 && (0.3..0.7).contains(&fastest),
        "{shoved} {fastest}"
    );
    assert!(worst.created_energy < 0.05, "{worst:?}");
    assert!(
        worst.overlap < 1e-3 && worst.excess_effort < 0.02,
        "{worst:?}"
    );
}

#[test]
fn lying_down_is_a_failure() {
    let (mut task, mut random, mut sight) = start(Variety::USUAL, 6);
    // Las cuatro patas abiertas hacia delante: el tronco baja hasta el suelo.
    let action: [f32; 12] = std::array::from_fn(|i| [0.0, 1.0, -1.0][i % 3]);
    for _ in 0..10 {
        task.reset(&mut random, &mut sight).unwrap();
        let end = (0..500).find_map(|_| {
            let flat: [f32; 12] =
                std::array::from_fn(|i| if i < 6 { action[i] } else { -action[i] });
            task.step(&flat, &mut random, &mut sight).unwrap().end
        });
        assert_eq!(end, Some(End::Failed));
        assert!(!task.solved());
    }
}
