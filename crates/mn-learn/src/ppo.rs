use rayon::prelude::*;
use thiserror::Error;

use crate::policy::{divergence, log_chance};
use crate::{
    Adam, Advantages, End, Environment, Episode, Fleet, FleetError, Moment, Network, NetworkError,
    Normalizer, Policy, Random, Sample, Tape, Trial, clip_norm,
};

/// Cómo se entrena.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// Lo que miden las capas de en medio, en las dos redes.
    pub hidden: Vec<usize>,
    /// Pasos que da cada copia antes de aprender de ellos.
    pub horizon: usize,
    /// Veces que se repasa lo mismo.
    pub epochs: usize,
    /// Partes en las que se reparte cada repaso.
    pub minibatches: usize,
    /// Lo que vale algo dentro de un paso respecto a ahora.
    pub discount: f64,
    /// Cuánto se mira hacia delante antes de fiarse de lo esperado.
    pub smoothing: f64,
    /// Lo que se deja cambiar lo probable que es una acción.
    pub clip: f64,
    /// Premio por seguir probando.
    pub curiosity: f64,
    /// Con lo que empieza el ritmo de aprendizaje.
    pub rate: f64,
    /// Lo que se quiere que cambie la política cada vez, en divergencia KL.
    pub divergence: f64,
    /// Lo más que puede medir un gradiente.
    pub longest_gradient: f64,
    /// Desviación con la que empieza cada acción.
    pub width: f64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            hidden: vec![64, 64],
            horizon: 32,
            epochs: 5,
            minibatches: 4,
            discount: 0.99,
            smoothing: 0.95,
            clip: 0.2,
            curiosity: 0.0,
            rate: 1e-3,
            divergence: 0.01,
            longest_gradient: 1.0,
            width: 1.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Error)]
pub enum TrainError {
    #[error("the setting \"{name}\" cannot be {value}")]
    InvalidSetting { name: &'static str, value: f64 },
    #[error(transparent)]
    Network(#[from] NetworkError),
    #[error(transparent)]
    Fleet(#[from] FleetError),
    #[error("the gradient stopped being finite in iteration {iteration}")]
    Diverged { iteration: u64 },
}

/// Cómo fue una vuelta de entrenamiento.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    /// La primera es la uno.
    pub iteration: u64,
    /// Pasos de control que se han dado en total, sumando todas las copias.
    pub steps: u64,
    /// Los episodios que acabaron en esta vuelta.
    pub episodes: Vec<Episode>,
    /// Lo que cambió la política en el último repaso.
    pub divergence: f64,
    /// Lo que se equivocó la red que adivina las ganancias, en cuadrados.
    pub value_error: f64,
    /// Desviación media de las acciones.
    pub width: f64,
    pub rate: f64,
}

/// Enseña a una política a hacer una tarea.
#[derive(Debug)]
pub struct Trainer<E> {
    config: Config,
    fleet: Fleet<E>,
    policy: Policy,
    critic: Network<f32>,
    policy_optimizer: Adam<f32>,
    width_optimizer: Adam<f32>,
    critic_optimizer: Adam<f32>,
    random: Random,
    rate: f64,
    iteration: u64,
    steps: u64,
    /// Lo que lleva ganado cada copia, con descuento.
    earned: Vec<f64>,
    earnings: Normalizer,
    rollout: Rollout,
}

/// Lo que se ha vivido desde la última vez que se aprendió. Un paso de todas las copias tras otro.
#[derive(Debug, Default)]
struct Rollout {
    sights: Vec<f32>,
    actions: Vec<f32>,
    means: Vec<f32>,
    log_chances: Vec<f32>,
    moments: Vec<Moment>,
    advantages: Vec<f32>,
    /// Lo que se ganó de verdad, para corregir a la red que lo adivina.
    returns: Vec<f32>,
}

/// Muestras que lleva cada pieza del trabajo. Es fija para que el orden de las sumas no dependa de los hilos.
const PIECE: usize = 256;
const SLOWEST: f64 = 1e-5;
const FASTEST: f64 = 1e-2;

/// Una parte de un repaso, tal como la ven los hilos.
struct Lesson<'a> {
    policy: &'a Policy,
    critic: &'a Network<f32>,
    rollout: &'a Rollout,
    old_widths: &'a [f32],
    trial: Trial<f32>,
    /// Muestras que lleva entera.
    batch: usize,
}

/// Lo que sale de una pieza.
struct Piece {
    policy: Vec<f32>,
    widths: Vec<f32>,
    critic: Vec<f32>,
    divergence: f64,
    value_error: f64,
}

impl<E: Environment> Trainer<E> {
    /// Prepara el entrenamiento. Con la misma semilla sale siempre lo mismo, haya los hilos que haya.
    ///
    /// # Errors
    ///
    /// Si algún ajuste no puede ser o las copias no pueden empezar.
    pub fn new(environments: Vec<E>, config: Config, seed: u64) -> Result<Self, TrainError> {
        config.check()?;
        let mut fleet = Fleet::new(environments, seed)?;
        // Si van todas a la vez, cada vuelta enseña solo un trozo del episodio y se olvida el resto.
        fleet.stagger();
        // Las copias usan las primeras series; esta queda lejos de todas.
        let mut random = Random::new(seed, 1 << 32);
        let (sees, does) = (fleet.observation_size(), fleet.action_size());
        let sizes = |last: usize| {
            let mut sizes = vec![sees];
            sizes.extend(&config.hidden);
            sizes.push(last);
            sizes
        };
        let policy = Policy {
            network: Network::new(&sizes(does), 0.01, &mut random)?,
            log_widths: vec![config.width.ln() as f32; does],
            sight: Normalizer::new(sees),
        };
        let critic = Network::new(&sizes(1), 1.0, &mut random)?;
        Ok(Self {
            policy_optimizer: Adam::new(policy.network.parameters().len()),
            width_optimizer: Adam::new(does),
            critic_optimizer: Adam::new(critic.parameters().len()),
            policy,
            critic,
            random,
            rate: config.rate,
            iteration: 0,
            steps: 0,
            earned: vec![0.0; fleet.size()],
            earnings: Normalizer::new(1),
            rollout: Rollout::default(),
            fleet,
            config,
        })
    }

    #[must_use]
    pub const fn policy(&self) -> &Policy {
        &self.policy
    }

    /// Prueba, y aprende de lo que ha salido.
    ///
    /// # Errors
    ///
    /// Si falla una copia o el gradiente deja de ser finito.
    pub fn iterate(&mut self) -> Result<Report, TrainError> {
        self.iteration += 1;
        let episodes = self.explore()?;
        self.judge();
        let (divergence, value_error) = self.learn()?;
        let widths = &self.policy.log_widths;
        Ok(Report {
            iteration: self.iteration,
            steps: self.steps,
            episodes,
            divergence,
            value_error,
            width: widths.iter().map(|w| f64::from(w.exp())).sum::<f64>() / widths.len() as f64,
            rate: self.rate,
        })
    }

    /// Da los pasos de una vuelta y los apunta.
    fn explore(&mut self) -> Result<Vec<Episode>, TrainError> {
        let rollout = &mut self.rollout;
        rollout.clear();
        let does = self.fleet.action_size();
        let widths: Vec<f32> = self.policy.log_widths.iter().map(|w| w.exp()).collect();
        let (mut sights, mut finals) = (Vec::new(), Vec::new());
        let mut actions = vec![0.0; self.fleet.size() * does];
        let mut episodes = Vec::new();
        for _ in 0..self.config.horizon {
            self.policy.sight.learn(self.fleet.observations());
            self.policy
                .sight
                .apply(self.fleet.observations(), &mut sights);
            let means = forward(&self.policy.network, &sights);
            let values = forward(&self.critic, &sights);
            for (action, mean) in actions.chunks_exact_mut(does).zip(means.chunks_exact(does)) {
                for ((action, mean), width) in action.iter_mut().zip(mean).zip(&widths) {
                    *action = mean + width * self.random.normal() as f32;
                }
                let chance = log_chance(mean, &self.policy.log_widths, action);
                rollout.log_chances.push(chance);
            }
            self.fleet.step(&actions)?;

            // Solo hace falta adivinar lo que quedaba por ganar si a alguna se le ha acabado el tiempo.
            let cut = self
                .fleet
                .outcomes()
                .any(|(_, end)| end == Some(End::TimeUp));
            let final_values = if cut {
                self.policy.sight.apply(self.fleet.finals(), &mut finals);
                forward(&self.critic, &finals)
            } else {
                vec![0.0; values.len()]
            };
            for (earned, (reward, _)) in self.earned.iter_mut().zip(self.fleet.outcomes()) {
                *earned = self.config.discount * *earned + f64::from(reward);
                self.earnings.learn(&[*earned as f32]);
            }
            let scale = self.earnings.deviation(0).recip() as f32;
            let outcomes = self.fleet.outcomes().zip(&mut self.earned);
            for (((reward, end), earned), (value, final_value)) in
                outcomes.zip(values.iter().zip(&final_values))
            {
                if end.is_some() {
                    *earned = 0.0;
                }
                rollout.moments.push(Moment {
                    reward: reward * scale,
                    value: *value,
                    end,
                    final_value: *final_value,
                });
            }
            rollout.sights.extend_from_slice(&sights);
            rollout.actions.extend_from_slice(&actions);
            rollout.means.extend_from_slice(&means);
            episodes.extend(self.fleet.finished());
            self.steps += self.fleet.size() as u64;
        }
        Ok(episodes)
    }

    /// Mira cuánto mejor de lo esperado salió cada paso.
    fn judge(&mut self) {
        let mut sights = Vec::new();
        self.policy
            .sight
            .apply(self.fleet.observations(), &mut sights);
        let next = forward(&self.critic, &sights);
        let copies = self.fleet.size();
        let rollout = &mut self.rollout;
        let rule = Advantages {
            discount: self.config.discount,
            smoothing: self.config.smoothing,
        };
        rollout.advantages.resize(rollout.moments.len(), 0.0);
        for (copy, next) in next.into_iter().enumerate() {
            let moments = rollout.moments.iter().skip(copy).step_by(copies);
            let moments: Vec<Moment> = moments.copied().collect();
            let places = rollout.advantages.iter_mut().skip(copy).step_by(copies);
            for (place, advantage) in places.zip(rule.of(&moments, next)) {
                *place = advantage;
            }
        }
        rollout.returns.clear();
        let pairs = rollout.moments.iter().zip(&rollout.advantages);
        rollout
            .returns
            .extend(pairs.map(|(moment, advantage)| moment.value + advantage));
        standardize(&mut rollout.advantages);
    }

    /// Repasa lo vivido y mejora las dos redes. Devuelve la divergencia y el error del último repaso.
    fn learn(&mut self) -> Result<(f64, f64), TrainError> {
        let old_widths = self.policy.log_widths.clone();
        let mut order: Vec<usize> = (0..self.rollout.moments.len()).collect();
        // Redondeado hacia arriba, para que no se quede ninguna muestra fuera.
        let size = order.len().div_ceil(self.config.minibatches);
        let mut last = (0.0, 0.0);
        for _ in 0..self.config.epochs {
            self.random.shuffle(&mut order);
            let mut totals = (0.0, 0.0);
            for batch in order.chunks(size) {
                let lesson = Lesson {
                    policy: &self.policy,
                    critic: &self.critic,
                    rollout: &self.rollout,
                    old_widths: &old_widths,
                    trial: Trial {
                        clip: self.config.clip as f32,
                        curiosity: self.config.curiosity as f32,
                    },
                    batch: batch.len(),
                };
                let mut pieces: Vec<Piece> = batch
                    .par_chunks(PIECE)
                    .map(|piece| lesson.slopes(piece))
                    .collect();
                let (sum, rest) = pieces.split_at_mut(1);
                let sum = &mut sum[0];
                for piece in rest {
                    add(&mut sum.policy, &piece.policy);
                    add(&mut sum.widths, &piece.widths);
                    add(&mut sum.critic, &piece.critic);
                    sum.divergence += piece.divergence;
                    sum.value_error += piece.value_error;
                }
                let share = batch.len() as f64 / order.len() as f64;
                totals.0 += sum.divergence * share;
                totals.1 += sum.value_error * share;
                self.follow(sum.divergence);
                self.improve(sum)?;
            }
            last = totals;
        }
        Ok(last)
    }

    /// Cambia el ritmo según lo que se esté moviendo la política.
    fn follow(&mut self, divergence: f64) {
        let wanted = self.config.divergence;
        if divergence > 2.0 * wanted {
            self.rate = (self.rate / 1.5).max(SLOWEST);
        } else if divergence < 0.5 * wanted {
            self.rate = (self.rate * 1.5).min(FASTEST);
        }
    }

    fn improve(&mut self, sum: &mut Piece) -> Result<(), TrainError> {
        let limit = self.config.longest_gradient;
        // El ancho de la campana es de la política: se recortan juntos.
        let split = sum.policy.len();
        sum.policy.extend_from_slice(&sum.widths);
        let norms = clip_norm(&mut sum.policy, limit) + clip_norm(&mut sum.critic, limit);
        if !norms.is_finite() {
            return Err(TrainError::Diverged {
                iteration: self.iteration,
            });
        }
        let (policy, widths) = sum.policy.split_at(split);
        let network = self.policy.network.parameters_mut();
        self.policy_optimizer.step(network, policy, self.rate);
        self.width_optimizer
            .step(&mut self.policy.log_widths, widths, self.rate);
        self.critic_optimizer
            .step(self.critic.parameters_mut(), &sum.critic, self.rate);
        Ok(())
    }
}

impl Lesson<'_> {
    /// Las derivadas de una pieza, ya repartidas entre todas las muestras.
    fn slopes(&self, piece: &[usize]) -> Piece {
        let rollout = self.rollout;
        let (sees, does) = (self.policy.sight.size(), self.policy.log_widths.len());
        let batch = self.batch;
        let mut sights = Vec::with_capacity(piece.len() * sees);
        for &index in piece {
            sights.extend_from_slice(&rollout.sights[index * sees..][..sees]);
        }
        let mut result = Piece {
            policy: vec![0.0; self.policy.network.parameters().len()],
            widths: vec![0.0; does],
            critic: vec![0.0; self.critic.parameters().len()],
            divergence: 0.0,
            value_error: 0.0,
        };
        let widths = &self.policy.log_widths;
        let share = 1.0 / batch as f32;

        let mut tape = Tape::default();
        let means = self.policy.network.forward(&sights, &mut tape);
        let mut mean_slopes = vec![0.0; means.len()];
        let numbers = means
            .chunks_exact(does)
            .zip(mean_slopes.chunks_exact_mut(does));
        for (&index, (means, slopes)) in piece.iter().zip(numbers) {
            let at = index * does;
            let sample = Sample {
                action: &rollout.actions[at..at + does],
                log_chance: rollout.log_chances[index],
                advantage: rollout.advantages[index],
            };
            self.trial
                .loss(means, widths, sample, slopes, &mut result.widths);
            let old = (&rollout.means[at..at + does], self.old_widths);
            result.divergence += divergence(means, widths, old) / batch as f64;
        }
        for slope in mean_slopes.iter_mut().chain(&mut result.widths) {
            *slope *= share;
        }
        self.policy
            .network
            .backward(&mut tape, &mean_slopes, &mut result.policy);

        let mut value_slopes = Vec::with_capacity(piece.len());
        for (&index, value) in piece.iter().zip(self.critic.forward(&sights, &mut tape)) {
            let miss = value - rollout.returns[index];
            result.value_error += f64::from(miss * miss) / batch as f64;
            value_slopes.push(miss * share);
        }
        self.critic
            .backward(&mut tape, &value_slopes, &mut result.critic);
        result
    }
}

impl Rollout {
    fn clear(&mut self) {
        self.sights.clear();
        self.actions.clear();
        self.means.clear();
        self.log_chances.clear();
        self.moments.clear();
    }
}

impl Config {
    fn check(&self) -> Result<(), TrainError> {
        let above_zero = |x: f64| x.is_finite() && x > 0.0;
        let fraction = |x: f64| (0.0..=1.0).contains(&x);
        let settings = [
            ("horizon", self.horizon as f64, self.horizon > 0),
            ("epochs", self.epochs as f64, self.epochs > 0),
            ("minibatches", self.minibatches as f64, self.minibatches > 0),
            ("discount", self.discount, fraction(self.discount)),
            ("smoothing", self.smoothing, fraction(self.smoothing)),
            ("clip", self.clip, above_zero(self.clip)),
            (
                "curiosity",
                self.curiosity,
                self.curiosity.is_finite() && self.curiosity >= 0.0,
            ),
            ("rate", self.rate, above_zero(self.rate)),
            ("divergence", self.divergence, above_zero(self.divergence)),
            (
                "longest gradient",
                self.longest_gradient,
                above_zero(self.longest_gradient),
            ),
            ("width", self.width, above_zero(self.width)),
        ];
        match settings.into_iter().find(|(_, _, fine)| !fine) {
            Some((name, value, _)) => Err(TrainError::InvalidSetting { name, value }),
            None => Ok(()),
        }
    }
}

/// Lo que da una red para muchas muestras, repartidas entre los hilos.
fn forward(network: &Network<f32>, inputs: &[f32]) -> Vec<f32> {
    let width = network.sizes()[0];
    inputs
        .par_chunks(PIECE * width)
        .flat_map_iter(|inputs| {
            let mut tape = Tape::default();
            network.forward(inputs, &mut tape).to_vec()
        })
        .collect()
}

fn add(sum: &mut [f32], other: &[f32]) {
    for (sum, other) in sum.iter_mut().zip(other) {
        *sum += other;
    }
}

/// Las deja con media cero y desviación uno.
fn standardize(numbers: &mut [f32]) {
    let count = numbers.len() as f64;
    let mean = numbers.iter().map(|&x| f64::from(x)).sum::<f64>() / count;
    let squares = numbers.iter().map(|&x| (f64::from(x) - mean).powi(2));
    let deviation = (squares.sum::<f64>() / count).sqrt().max(1e-8);
    for x in numbers {
        *x = ((f64::from(*x) - mean) / deviation) as f32;
    }
}
