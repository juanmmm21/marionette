//! El entrenador, pieza a pieza contra cuentas hechas de otra manera, y entero con tareas que tienen solución.
#![allow(clippy::unwrap_used)]

use mn_learn::tasks::{CartPole, Pendulum};
use mn_learn::{
    Advantages, Config, End, Environment, FleetError, Moment, NetworkError, Normalizer, Outcome,
    Random, Sample, TrainError, Trainer, Trial, evaluate,
};
use mn_physics::WorldError;
use proptest::prelude::*;
use rayon::ThreadPoolBuilder;

#[test]
fn the_normalizer_knows_mean_and_deviation() {
    let mut sight = Normalizer::new(2);
    let mut out = Vec::new();
    sight.apply(&[3.0, -4.0], &mut out);
    assert_eq!(out, [3.0, -4.0], "sin haber visto nada no toca los números");

    // 2, 4, 4, 4, 5, 5, 7, 9: media 5 y desviación 2. El otro no cambia nunca.
    let seen = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
    let samples: Vec<f32> = seen.iter().flat_map(|&x| [x, 6.0]).collect();
    sight.learn(&samples[..6]);
    sight.learn(&samples[6..]);
    assert_eq!((sight.size(), sight.count()), (2, 8.0));
    // Son cuentas de pocos números en f64: solo hay redondeo.
    assert!((sight.means()[0] - 5.0).abs() < 1e-12);
    assert!((sight.spreads()[0] - 32.0).abs() < 1e-12);
    assert!((sight.deviation(0) - 2.0).abs() < 1e-12);
    assert_eq!(sight.deviation(1), 1.0);
    sight.apply(&[9.0, 6.5, -1000.0, 1000.0], &mut out);
    assert_eq!(out, [2.0, 0.5, -10.0, 10.0]);

    let (means, spreads) = (sight.means().to_vec(), sight.spreads().to_vec());
    assert_eq!(Normalizer::from_parts(8.0, means, spreads), Some(sight));
    let bad = [
        (-1.0, vec![0.0], vec![0.0]),
        (f64::NAN, vec![0.0], vec![0.0]),
        (1.0, vec![0.0, 0.0], vec![0.0]),
        (1.0, vec![f64::INFINITY], vec![0.0]),
        (1.0, vec![0.0], vec![-1.0]),
        (1.0, vec![0.0], vec![f64::NAN]),
    ];
    for (count, means, spreads) in bad {
        assert_eq!(Normalizer::from_parts(count, means, spreads), None);
    }
    assert!(Normalizer::from_parts(0.0, vec![0.0], vec![0.0]).is_some());
}

/// La suma de sorpresas descontadas de la definición, sin reutilizar nada de un paso a otro.
fn by_definition(rule: Advantages, moments: &[Moment], next: f32, start: usize) -> f64 {
    let mut total = 0.0;
    let mut weight = 1.0;
    for (index, moment) in moments.iter().enumerate().skip(start) {
        let ahead = match moment.end {
            Some(End::Failed) => 0.0,
            Some(End::TimeUp) => moment.final_value,
            None => moments.get(index + 1).map_or(next, |m| m.value),
        };
        let surprise = f64::from(moment.reward) + rule.discount * f64::from(ahead);
        total += weight * (surprise - f64::from(moment.value));
        if moment.end.is_some() {
            break;
        }
        weight *= rule.discount * rule.smoothing;
    }
    total
}

/// Una campana y una acción, con lo probable que era antes y la ventaja que tuvo.
type Draw = (Vec<(f64, f64, f64)>, f64, f64);

fn draws() -> impl Strategy<Value = Draw> {
    let action = (-2.0..2.0, -1.5..1.0, -2.0..2.0);
    (prop::collection::vec(action, 1..5), -0.5..0.5, -3.0..3.0)
}

fn split(numbers: &[(f64, f64, f64)]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let means = numbers.iter().map(|n| n.0).collect();
    let widths = numbers.iter().map(|n| n.1).collect();
    (means, widths, numbers.iter().map(|n| n.2).collect())
}

/// El logaritmo de la densidad, multiplicando campanas de las de los libros.
fn log_density(means: &[f64], log_widths: &[f64], action: &[f64]) -> f64 {
    let mut density = 1.0;
    for i in 0..means.len() {
        let variance = log_widths[i].exp().powi(2);
        let exponent = -(action[i] - means[i]).powi(2) / (2.0 * variance);
        density *= exponent.exp() / (2.0 * std::f64::consts::PI * variance).sqrt();
    }
    density.ln()
}

proptest! {
    #[test]
    fn advantages_are_the_sum_of_their_definition(
        steps in prop::collection::vec((-2.0f32..2.0, -5.0f32..5.0, 0usize..6, -5.0f32..5.0), 1..40),
        next in -5.0f32..5.0,
        discount in 0.0..1.0,
        smoothing in 0.0..1.0,
    ) {
        let moments: Vec<Moment> = steps
            .into_iter()
            .map(|(reward, value, end, final_value)| Moment {
                reward,
                value,
                end: [Some(End::Failed), Some(End::TimeUp)].get(end).copied().flatten(),
                final_value,
            })
            .collect();
        let rule = Advantages { discount, smoothing };
        let advantages = rule.of(&moments, next);
        prop_assert_eq!(advantages.len(), moments.len());
        for (index, advantage) in advantages.iter().enumerate() {
            let expected = by_definition(rule, &moments, next, index);
            // El resultado se guarda en f32 y no pasa de unos cientos: un redondeo es menos de 1e-4.
            prop_assert!((f64::from(*advantage) - expected).abs() < 1e-4);
        }
    }

    #[test]
    fn the_loss_is_the_one_of_the_paper_and_its_slopes_agree(
        (numbers, shift, advantage) in draws(),
        clip in 0.05..0.4,
        curiosity in 0.0..0.1,
    ) {
        let (means, widths, action) = split(&numbers);
        let trial = Trial { clip, curiosity };
        let sample = Sample {
            action: &action,
            log_chance: log_density(&means, &widths, &action) + shift,
            advantage,
        };
        let size = means.len();
        let value = |means: &[f64], widths: &[f64]| {
            let (mut a, mut b) = (vec![0.0; size], vec![0.0; size]);
            trial.loss(means, widths, sample, &mut a, &mut b)
        };
        let ratio = (-shift).exp();
        let gain = (ratio * advantage).min(ratio.clamp(1.0 - clip, 1.0 + clip) * advantage);
        let expected = -gain - curiosity * widths.iter().sum::<f64>();
        // Densidades de hasta cuatro campanas: solo hay redondeo.
        prop_assert!((value(&means, &widths) - expected).abs() < 1e-9);

        // Justo en la esquina del recorte no hay derivada.
        prop_assume!((ratio - 1.0 + clip).abs() > 1e-3 && (ratio - 1.0 - clip).abs() > 1e-3);
        let (mut mean_slopes, mut width_slopes) = (vec![1.0; size], vec![1.0; size]);
        trial.loss(&means, &widths, sample, &mut mean_slopes, &mut width_slopes);
        let h = 1e-6;
        for i in 0..size {
            let moved = |by: f64, wide: bool| {
                let (mut means, mut widths) = (means.clone(), widths.clone());
                if wide { widths[i] += by } else { means[i] += by }
                value(&means, &widths)
            };
            for (slope, wide) in [(mean_slopes[i], false), (width_slopes[i], true)] {
                let measured = (moved(h, wide) - moved(-h, wide)) / (2.0 * h);
                // Suma sobre el uno que ya había. Diferencias centradas: h² por la tercera derivada, que con
                // campanas de 0.22 de ancho y a 4 de distancia llega a unos cientos de miles de veces la primera.
                let scale = 1.0 + measured.abs();
                prop_assert!((slope - 1.0 - measured).abs() < 1e-5 * scale, "{slope} {measured}");
            }
        }
    }
}

fn pendulums(count: usize) -> Vec<Pendulum> {
    vec![Pendulum::new().unwrap(); count]
}

#[test]
fn training_does_not_depend_on_the_threads() {
    let train = |threads: usize, seed: u64| {
        let pool = ThreadPoolBuilder::new().num_threads(threads).build();
        pool.unwrap().install(|| {
            // Más de una pieza por reparto, para que haya algo que sumar en orden.
            let config = Config {
                minibatches: 2,
                ..Config::default()
            };
            let mut trainer = Trainer::new(pendulums(40), config, seed).unwrap();
            let reports: Vec<_> = (0..4).map(|_| trainer.iterate().unwrap()).collect();
            (trainer.policy().clone(), reports)
        })
    };
    let alone = train(1, 3);
    assert_eq!(train(4, 3), alone);
    assert_eq!(train(13, 3), alone);
    assert_ne!(train(1, 4).0, alone.0);
}

#[test]
fn several_seeds_swing_the_pendulum_up() {
    for seed in 0..3 {
        let mut trainer = Trainer::new(pendulums(256), Config::default(), seed).unwrap();
        for _ in 0..50 {
            trainer.iterate().unwrap();
        }
        let mut upright = 0;
        let mut task = Pendulum::new().unwrap();
        for exam in 0..20 {
            let mut last = (0.0, 0.0);
            let look = |task: &Pendulum| last = (task.angle(), task.speed());
            let played = evaluate(trainer.policy(), &mut task, 1, exam, look).unwrap();
            // Más de lo que saca el mando escrito a mano en `tasks.rs`.
            upright +=
                u32::from(last.0.abs() < 0.15 && last.1.abs() < 0.5 && played[0].reward > 120.0);
        }
        assert_eq!(upright, 20, "semilla {seed}");
    }
}

#[test]
fn several_seeds_keep_the_pole_up() {
    for seed in 0..3 {
        let copies = vec![CartPole::new().unwrap(); 128];
        let mut trainer = Trainer::new(copies, Config::default(), seed).unwrap();
        for _ in 0..50 {
            trainer.iterate().unwrap();
        }
        let mut task = CartPole::new().unwrap();
        let played = evaluate(trainer.policy(), &mut task, 20, 5, |_| {}).unwrap();
        assert!(played.iter().all(|e| e.steps == 500), "semilla {seed}");
    }
}

#[test]
fn reports_count_what_happened() {
    let mut trainer = Trainer::new(pendulums(20), Config::default(), 0).unwrap();
    let mut episodes = 0;
    for iteration in 1..=13 {
        let report = trainer.iterate().unwrap();
        assert_eq!(report.iteration, iteration);
        assert_eq!(report.steps, iteration * 20 * 32);
        assert!(report.divergence >= 0.0 && report.value_error > 0.0);
        assert!(report.episodes.iter().all(|episode| episode.steps == 200));
        episodes += report.episodes.len();
    }
    // Son 416 pasos. Los cortes caen cada diez, así que la primera acaba episodios en 210 y 410, las demás
    // solo uno, y la última, en 200 y 400.
    assert_eq!(episodes, 22);
    let width = trainer.policy().log_widths[0].exp();
    assert!((f64::from(width) - trainer.iterate().unwrap().width).abs() < 0.2);
}

/// Una tarea que da siempre lo mismo.
#[derive(Debug, Clone)]
struct Fixed {
    reward: f32,
    sees: usize,
}

impl Environment for Fixed {
    fn observation_size(&self) -> usize {
        self.sees
    }

    fn action_size(&self) -> usize {
        1
    }

    fn longest_episode(&self) -> u32 {
        8
    }

    fn solved(&self) -> bool {
        false
    }

    fn reset(&mut self, _: &mut Random, observation: &mut [f32]) -> Result<(), WorldError> {
        observation.fill(1.0);
        Ok(())
    }

    fn step(&mut self, _: &[f32], _: &mut Random, _: &mut [f32]) -> Result<Outcome, WorldError> {
        Ok(Outcome {
            reward: self.reward,
            end: None,
        })
    }
}

#[test]
fn a_gradient_that_is_not_finite_stops_everything() {
    let broken = Fixed {
        reward: f32::NAN,
        sees: 1,
    };
    let mut trainer = Trainer::new(vec![broken; 4], Config::default(), 0).unwrap();
    let error = trainer.iterate().unwrap_err();
    assert_eq!(error, TrainError::Diverged { iteration: 1 });
}

#[test]
fn impossible_settings_are_errors() {
    let config = Config::default;
    let nan = f64::NAN;
    let bad = [
        (
            "horizon",
            Config {
                horizon: 0,
                ..config()
            },
        ),
        (
            "epochs",
            Config {
                epochs: 0,
                ..config()
            },
        ),
        (
            "minibatches",
            Config {
                minibatches: 0,
                ..config()
            },
        ),
        (
            "discount",
            Config {
                discount: 1.1,
                ..config()
            },
        ),
        (
            "smoothing",
            Config {
                smoothing: -0.1,
                ..config()
            },
        ),
        (
            "clip",
            Config {
                clip: 0.0,
                ..config()
            },
        ),
        (
            "curiosity",
            Config {
                curiosity: -0.1,
                ..config()
            },
        ),
        (
            "curiosity",
            Config {
                curiosity: f64::INFINITY,
                ..config()
            },
        ),
        (
            "rate",
            Config {
                rate: nan,
                ..config()
            },
        ),
        (
            "divergence",
            Config {
                divergence: 0.0,
                ..config()
            },
        ),
        (
            "longest gradient",
            Config {
                longest_gradient: -1.0,
                ..config()
            },
        ),
        (
            "width",
            Config {
                width: f64::INFINITY,
                ..config()
            },
        ),
    ];
    for (wrong, config) in bad {
        match Trainer::new(pendulums(1), config, 0).unwrap_err() {
            TrainError::InvalidSetting { name, .. } => assert_eq!(name, wrong),
            other => panic!("{wrong}: {other}"),
        }
    }
    let hollow = Config {
        hidden: vec![0],
        ..config()
    };
    let error = Trainer::new(pendulums(1), hollow, 0).unwrap_err();
    assert!(
        matches!(error, TrainError::Network(NetworkError::InvalidSizes(_))),
        "{error:?}"
    );
    let error = Trainer::new(pendulums(0), config(), 0).unwrap_err();
    assert_eq!(error, TrainError::Fleet(FleetError::Empty));
}
