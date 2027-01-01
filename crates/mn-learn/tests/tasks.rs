//! Las dos tareas de prueba, contra sus ecuaciones de libro y contra quien sabe resolverlas.
#![allow(clippy::unwrap_used)]

use std::f64::consts::PI;

use mn_learn::tasks::{
    CartPole, Exhibit, Hop, Pendulum, Pick, Reach, SECONDS_PER_ACTION, Start, Variety, Walk,
};
use mn_learn::{End, Environment, Outcome, Random};

/// Un episodio entero con lo que diga `policy` a partir de lo que ve.
fn play<E: Environment>(
    task: &mut E,
    seed: u64,
    mut policy: impl FnMut(&[f32]) -> f32,
) -> Vec<Outcome> {
    let mut random = Random::new(seed, 0);
    let mut sight = vec![0.0; task.observation_size()];
    task.reset(&mut random, &mut sight).unwrap();
    let mut outcomes = Vec::new();
    loop {
        let outcome = task
            .step(&[policy(&sight)], &mut random, &mut sight)
            .unwrap();
        outcomes.push(outcome);
        if outcome.end.is_some() {
            return outcomes;
        }
    }
}

fn total(outcomes: &[Outcome]) -> f32 {
    outcomes.iter().map(|outcome| outcome.reward).sum()
}

/// Lo que se sabe hacer con un péndulo: darle energía hasta la que tiene de pie, y allí sujetarlo.
fn swing_up(sight: &[f32]) -> f32 {
    let (cos, sin, speed) = (sight[0], sight[1], 8.0 * sight[2]);
    let angle = sin.atan2(cos);
    if angle.abs() < 0.35 && speed.abs() < 2.5 {
        return -(12.0 * angle + 3.5 * speed) / 2.0;
    }
    // ½ I ω² + m g l/2 (cos θ − 1), con I = 1/3: cero es lo justo para llegar arriba.
    let energy = speed * speed / 6.0 + 4.905 * (cos - 1.0);
    if energy < 0.0 { speed.signum() } else { 0.0 }
}

#[test]
fn a_pendulum_can_be_raised_but_not_by_force() {
    let mut task = Pendulum::new().unwrap();
    for seed in 0..10 {
        let outcomes = play(&mut task, seed, swing_up);
        assert_eq!(outcomes.len(), 200);
        assert_eq!(outcomes.last().unwrap().end, Some(End::TimeUp));
        assert!(
            task.angle().abs() < 0.1,
            "seed {seed} ends at {}",
            task.angle()
        );
        assert!(total(&outcomes) > 120.0);
    }
    // Empujar siempre hacia arriba no llega: se queda donde el peso iguala al motor, a sen θ = 2/4,9.
    let mut random = Random::new(0, 0);
    let mut sight = [0.0; 3];
    task.reset(&mut random, &mut sight).unwrap();
    let mut highest = -1.0f64;
    let mut hung = false;
    for _ in 0..2000 {
        // Primero se frena hasta que cuelga quieto.
        let resting = sight[0] < -0.9999 && sight[2].abs() < 1e-3;
        hung |= resting;
        let action = if hung {
            1.0
        } else {
            -sight[2].signum() * sight[2].abs().min(0.3) * 3.0
        };
        task.step(&[action], &mut random, &mut sight).unwrap();
        if hung {
            highest = highest.max(task.angle().cos());
        }
    }
    assert!(hung && highest < 0.0, "reached {highest}");
}

#[test]
fn a_pendulum_moves_as_its_equation_says() {
    // Sin motor: I θ'' = m g l/2 sen θ, con I = 1/3. Se integra aparte con Runge-Kutta y pasos diminutos.
    let mut task = Pendulum::new().unwrap();
    let mut random = Random::new(1, 0);
    let mut sight = [0.0; 3];
    task.reset(&mut random, &mut sight).unwrap();
    let (mut angle, mut speed) = (task.angle(), task.speed());
    let pull = |angle: f64| 1.5 * 9.81 * angle.sin();
    let h = 1e-4;
    for _ in 0..5000 {
        let (a1, v1) = (pull(angle), speed);
        let (a2, v2) = (pull(angle + 0.5 * h * v1), speed + 0.5 * h * a1);
        let (a3, v3) = (pull(angle + 0.5 * h * v2), speed + 0.5 * h * a2);
        let (a4, v4) = (pull(angle + h * v3), speed + h * a3);
        angle += h / 6.0 * (v1 + 2.0 * v2 + 2.0 * v3 + v4);
        speed += h / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4);
    }
    for _ in 0..10 {
        task.step(&[0.0], &mut random, &mut sight).unwrap();
    }
    // Medio segundo a pasos de 5 ms y de primer orden: centésimas de radián.
    let apart = (task.angle() - angle + PI).rem_euclid(2.0 * PI) - PI;
    assert!(apart.abs() < 0.05, "{apart}");
}

#[test]
fn the_reward_of_a_pendulum_says_how_high_it_is() {
    let mut task = Pendulum::new().unwrap();
    let mut random = Random::new(2, 0);
    let mut sight = [0.0; 3];
    task.reset(&mut random, &mut sight).unwrap();
    for (step, action) in [0.5f32, 1.0, -3.0, 0.0].into_iter().enumerate() {
        let outcome = task.step(&[action], &mut random, &mut sight).unwrap();
        let used = f64::from(action).clamp(-1.0, 1.0);
        let speed = task.speed() / 8.0;
        let expected = 0.5 * (1.0 + task.angle().cos()) - 0.1 * speed * speed - 0.01 * used * used;
        assert!(
            (f64::from(outcome.reward) - expected).abs() < 1e-6,
            "step {step}"
        );
        assert!((f64::from(sight[2]) - speed).abs() < 1e-6);
        assert!((f64::from(sight[1]) - task.angle().sin()).abs() < 1e-6);
    }
}

#[test]
fn a_pole_falls_alone_and_stands_with_help() {
    let mut task = CartPole::new().unwrap();
    for seed in 0..10 {
        let alone = play(&mut task, seed, |_| 0.0);
        assert_eq!(alone.last().unwrap().end, Some(End::Failed));
        assert!(alone.len() < 200);
        assert_eq!(total(&alone), alone.len() as f32);

        // Correr hacia donde se cae, con las ganancias de siempre.
        let helped = play(&mut task, seed, |sight| {
            let (place, lean) = (2.4 * sight[0], 0.209 * sight[1]);
            let (speed, fall) = (2.0 * sight[2], 2.0 * sight[3]);
            (1.0 * place + 2.0 * speed + 30.0 * lean + 6.0 * fall) / 10.0
        });
        assert_eq!(helped.len(), 500, "seed {seed}");
        assert_eq!(helped.last().unwrap().end, Some(End::TimeUp));
        assert!(task.solved());
    }
    // Sin parar de empujar, el palo se cae hacia atrás enseguida.
    let pushed = play(&mut task, 0, |_| 1.0);
    assert!(pushed.len() < 20 && task.position().1 < 0.0);
}

#[test]
fn a_cart_that_leaves_its_track_fails() {
    let mut task = CartPole::new().unwrap();
    // Sostiene el palo, pero sin dejar de irse hacia un lado.
    let away = play(&mut task, 3, |sight| {
        let (lean, speed, fall) = (0.209 * sight[1], 2.0 * sight[2], 2.0 * sight[3]);
        (2.0 * (speed - 1.0) + 30.0 * lean + 6.0 * fall) / 10.0
    });
    let (place, lean) = task.position();
    assert_eq!(away.last().unwrap().end, Some(End::Failed));
    assert!((2.4..2.5).contains(&place), "{place}");
    assert!(lean.abs() < 0.1);
}

#[test]
fn a_cart_pole_shows_where_it_is_and_how_fast_it_goes() {
    let mut task = CartPole::new().unwrap();
    let mut random = Random::new(5, 0);
    let mut sight = [0.0; 4];
    task.reset(&mut random, &mut sight).unwrap();
    let mut before = task.position();
    for action in [1.0, 0.5, -1.0] {
        task.step(&[action], &mut random, &mut sight).unwrap();
        let now = task.position();
        assert!((f64::from(sight[0]) * 2.4 - now.0).abs() < 1e-6);
        assert!((f64::from(sight[1]) * 0.209 - now.1).abs() < 1e-6);
        // En 20 ms, lo avanzado es la velocidad media: se aparta de la final media aceleración, 0,1 m/s.
        assert!((f64::from(sight[2]) * 2.0 - (now.0 - before.0) / 0.02).abs() < 0.11);
        assert!((f64::from(sight[3]) * 2.0 - (now.1 - before.1) / 0.02).abs() < 0.17);
        before = now;
    }
}

#[test]
fn a_pendulum_starts_anywhere() {
    let mut task = Pendulum::new().unwrap();
    let mut random = Random::new(0, 0);
    let mut sight = [0.0; 3];
    let mut sides = [0; 4];
    for _ in 0..200 {
        task.reset(&mut random, &mut sight).unwrap();
        sides[usize::from(task.angle() > 0.0)] += 1;
        sides[2 + usize::from(task.speed() > 0.0)] += 1;
    }
    // De cien en cien, con desviación siete.
    assert!(
        sides.iter().all(|count| (65..135).contains(count)),
        "{sides:?}"
    );
}

#[test]
fn a_cart_pole_starts_as_its_equation_says() {
    // En reposo y de pie, F = 10 N da al palo θ'' = −F / (l (4/3 (M + m) − m)), con l la mitad del palo.
    let mut task = CartPole::new().unwrap();
    let mut random = Random::new(0, 0);
    let mut sight = [0.0; 4];
    task.reset(&mut random, &mut sight).unwrap();
    let before = f64::from(sight[3]) * 2.0;
    let lean = task.position().1;
    task.step(&[1.0], &mut random, &mut sight).unwrap();
    let gained = f64::from(sight[3]) * 2.0 - before;
    let slack = 0.5 * (4.0 / 3.0 * 1.1 - 0.1);
    let expected = (1.1 * 9.81 * lean - 10.0) / slack * 0.02;
    assert!(
        (gained / expected - 1.0).abs() < 0.02,
        "{gained} {expected}"
    );
}

#[test]
fn a_pendulum_is_solved_standing_and_still() {
    let mut task = Pendulum::new().unwrap();
    assert_eq!(task.longest_episode(), 200);
    let mut random = Random::new(3, 0);
    let mut sight = [0.0; 3];
    // De pie y quieto, de pie pero con prisa, quieto pero caído, y ninguna de las dos.
    let mut seen = [[0; 2]; 2];
    for _ in 0..5000 {
        task.reset(&mut random, &mut sight).unwrap();
        let (upright, still) = (task.angle().abs() < 0.1, task.speed().abs() < 0.5);
        assert_eq!(task.solved(), upright && still);
        seen[usize::from(upright)][usize::from(still)] += 1;
    }
    assert!(seen.iter().flatten().all(|&times| times > 20), "{seen:?}");
}

#[test]
fn a_cart_pole_is_solved_if_it_lasts_to_the_end() {
    let mut task = CartPole::new().unwrap();
    assert_eq!(task.longest_episode(), 500);
    let mut random = Random::new(1, 0);
    let mut sight = [0.0; 4];
    // Recién empezado está de pie y en su sitio, pero aún no ha aguantado nada.
    task.reset(&mut random, &mut sight).unwrap();
    assert!(!task.solved());
    // Dejar caer el palo sin moverse del sitio, o llevarlo de pie fuera de la pista, tampoco vale por mucho que
    // dure.
    for leaves in [false, true] {
        task.reset(&mut random, &mut sight).unwrap();
        for _ in 0..530 {
            let (lean, speed, fall) = (0.209 * sight[1], 2.0 * sight[2], 2.0 * sight[3]);
            let push = (2.0 * (speed - 1.0) + 30.0 * lean + 6.0 * fall) / 10.0;
            let action = [if leaves { push } else { 0.0 }];
            task.step(&action, &mut random, &mut sight).unwrap();
        }
        let (place, lean) = task.position();
        assert_eq!((place.abs() > 2.4, lean.abs() > 0.209), (leaves, !leaves));
        assert!(!task.solved());
    }
}

#[test]
fn robots_decide_fifty_times_a_second() {
    assert_eq!(SECONDS_PER_ACTION, 0.02);
    // Y quien no busca un punto no dice que lo haya en el origen.
    assert_eq!(Hop::new(Variety::USUAL).unwrap().target(), None);
}

/// Se puede volver a mirar sin mover nada, y mientras se enseña no se le acaba el tiempo.
fn can_be_shown(mut task: impl Exhibit) {
    let mut random = Random::new(8, 0);
    let mut sight = vec![0.0; task.observation_size()];
    let mut again = sight.clone();
    let still = vec![0.0; task.action_size()];
    task.reset(&mut random, &mut sight).unwrap();
    let half = task.longest_episode() / 2 + 1;
    for lingers in [true, false] {
        let mut timed_up = false;
        for _ in 0..half {
            let outcome = task.step(&still, &mut random, &mut sight).unwrap();
            timed_up |= outcome.end == Some(End::TimeUp);
            task.see(&mut again);
            assert_eq!(again, sight);
        }
        assert!(!timed_up);
        if lingers {
            task.linger();
        }
    }
    // Si nadie lo evita, sí.
    let ends = (0..half).filter_map(|_| {
        let outcome = task.step(&still, &mut random, &mut sight);
        outcome.unwrap().end
    });
    assert!(ends.last().is_some());
}

#[test]
fn every_robot_can_be_shown() {
    can_be_shown(Reach::new(Variety::USUAL).unwrap());
    can_be_shown(Hop::new(Variety::USUAL).unwrap());
    can_be_shown(Walk::new(Variety::USUAL).unwrap());
    can_be_shown(Pick::new(Variety::USUAL, Start::Beginning).unwrap());
}

/// Quien vigila solo mira cuando se le pide, y ve trabajar a los motores.
fn can_be_watched(mut task: impl Exhibit) {
    let mut random = Random::new(8, 0);
    let mut sight = vec![0.0; task.observation_size()];
    let action = vec![0.5; task.action_size()];
    for on in [false, true] {
        task.watch(on);
        task.reset(&mut random, &mut sight).unwrap();
        for _ in 0..10 {
            task.step(&action, &mut random, &mut sight).unwrap();
        }
        assert_eq!(
            task.audit().map(|audit| audit.work > 1e-3),
            on.then_some(true)
        );
    }
}

#[test]
fn every_robot_can_be_watched() {
    can_be_watched(Reach::new(Variety::USUAL).unwrap());
    can_be_watched(Hop::new(Variety::USUAL).unwrap());
    can_be_watched(Walk::new(Variety::USUAL).unwrap());
    can_be_watched(Pick::new(Variety::USUAL, Start::Beginning).unwrap());
}

#[test]
fn a_quadruped_is_steered_up_to_what_it_has_learned() {
    let mut task = Walk::new(Variety::USUAL).unwrap();
    for (asked, given) in [
        ((0.4, -0.5), (0.4, -0.5)),
        ((9.0, 9.0), (0.6, 0.8)),
        ((-9.0, -9.0), (-0.3, -0.8)),
    ] {
        task.steer(asked.0, asked.1);
        let order = task.order();
        assert_eq!((order.forward, order.turn), given);
        assert_eq!(order.sideways, 0.0);
    }
}
