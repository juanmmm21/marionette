//! La prueba del entrenador: el péndulo y el carro con palo, en varias semillas, y se cuentan todas.
//!
//! `cargo run --release -p mn-learn --example proof -- [semillas]`

use std::error::Error;
use std::time::Instant;

use mn_learn::tasks::{CartPole, Pendulum};
use mn_learn::{Config, Environment, Trainer, evaluate};
use rayon::prelude::*;

type Outcome<T> = Result<T, Box<dyn Error + Send + Sync>>;

const COPIES: usize = 256;
const EXAMS: usize = 100;

/// Entrena con cada semilla y examina lo aprendido.
fn prove<E: Environment + Clone + Sync>(
    name: &str,
    task: &E,
    iterations: usize,
    seeds: u64,
) -> Outcome<()> {
    let start = Instant::now();
    let examine = |seed: u64| -> Outcome<String> {
        let mut trainer = Trainer::new(vec![task.clone(); COPIES], Config::default(), seed)?;
        let mut steps = 0;
        for _ in 0..iterations {
            steps = trainer.iterate()?.steps;
        }
        let played = evaluate(trainer.policy(), &mut task.clone(), EXAMS, 1000, |_| {})?;
        let good = played.iter().filter(|episode| episode.solved).count();
        let reward = played.iter().map(|e| e.reward).sum::<f64>() / EXAMS as f64;
        Ok(format!(
            "{name:<10} seed {seed}: {good}/{EXAMS} solved, reward {reward:.1}, {steps} steps"
        ))
    };
    let lines: Vec<_> = (0..seeds).into_par_iter().map(examine).collect();
    for line in lines {
        println!("{}", line?);
    }
    println!("{name:<10} {:.1} s", start.elapsed().as_secs_f64());
    Ok(())
}

fn main() -> Outcome<()> {
    let seeds = std::env::args().nth(1).map_or(Ok(5), |text| text.parse())?;
    prove("pendulum", &Pendulum::new()?, 100, seeds)?;
    prove("cart-pole", &CartPole::new()?, 60, seeds)
}
