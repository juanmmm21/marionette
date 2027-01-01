use std::time::{Duration, Instant};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::policy::{divergence, log_chance};
use crate::{
    Adam, Advantages, End, Environment, Episode, Fleet, FleetError, Moment, Network, NetworkError,
    Normalizer, Policy, Random, Sample, Tape, Trial, clip_norm,
};

/// Cómo se entrena.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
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
    #[error("what was saved does not belong to this training: {0} does not fit")]
    Foreign(&'static str),
}

/// Todo lo que hace falta para seguir un entrenamiento más tarde, salvo los ajustes y las copias.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Checkpoint {
    iteration: u64,
    steps: u64,
    rate: f64,
    /// Con lo que vuelven a empezar las copias.
    fleet_seed: u64,
    random: Random,
    earnings: Normalizer,
    policy: Policy,
    critic: Network<f32>,
    policy_optimizer: Adam<f32>,
    width_optimizer: Adam<f32>,
    critic_optimizer: Adam<f32>,
}

impl Checkpoint {
    /// Las vueltas que se habían dado.
    #[must_use]
    pub const fn iteration(&self) -> u64 {
        self.iteration
    }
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

/// En qué se ha ido el tiempo de un entrenamiento. No es parte del resultado: cambia con la máquina.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Spent {
    /// Mover los mundos, y mirar en ellos.
    pub physics: Duration,
    /// Decidir qué hacer, adivinar lo que se ganará y llevar las cuentas.
    pub deciding: Duration,
    /// Repasar lo vivido y mejorar las redes.
    pub learning: Duration,
}

impl Spent {
    /// Cuenta una vuelta que tardó `explored` en probar, con `physics` dentro, y `whole` en total.
    fn add(&mut self, physics: Duration, explored: Duration, whole: Duration) {
        self.physics += physics;
        self.deciding += explored.saturating_sub(physics);
        self.learning += whole.saturating_sub(explored);
    }

    /// La parte de cada cosa, en tanto por ciento y en el orden de los campos. Ceros, si aún no ha hecho nada.
    #[must_use]
    pub fn shares(&self) -> [f64; 3] {
        let parts = [self.physics, self.deciding, self.learning].map(|part| part.as_secs_f64());
        let whole: f64 = parts.iter().sum();
        parts.map(|part| {
            if whole > 0.0 {
                100.0 * part / whole
            } else {
                0.0
            }
        })
    }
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
    spent: Spent,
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
            spent: Spent::default(),
            fleet,
            config,
        })
    }

    /// Sigue un entrenamiento donde se guardó. Sale lo mismo que si no se hubiera parado.
    ///
    /// # Errors
    ///
    /// Si lo guardado no es de esta tarea y estos ajustes, o si las copias no pueden empezar.
    pub fn resume(
        environments: Vec<E>,
        config: Config,
        saved: Checkpoint,
    ) -> Result<Self, TrainError> {
        let mut trainer = Self::new(environments, config, saved.fleet_seed)?;
        let (sees, does) = (
            trainer.fleet.observation_size(),
            trainer.fleet.action_size(),
        );
        let same = |a: &Network<f32>, b: &Network<f32>| a.sizes() == b.sizes();
        let belongs = [
            (
                "the policy",
                saved.policy.fits(sees, does)
                    && same(&saved.policy.network, &trainer.policy.network),
            ),
            ("the value network", same(&saved.critic, &trainer.critic)),
            (
                "the optimizer",
                saved.policy_optimizer.size() == trainer.policy_optimizer.size()
                    && saved.width_optimizer.size() == trainer.width_optimizer.size()
                    && saved.critic_optimizer.size() == trainer.critic_optimizer.size(),
            ),
            ("the scale of the rewards", saved.earnings.size() == 1),
            (
                "the learning rate",
                saved.rate.is_finite() && saved.rate > 0.0,
            ),
        ];
        if let Some((name, _)) = belongs.into_iter().find(|(_, fine)| !fine) {
            return Err(TrainError::Foreign(name));
        }
        trainer.iteration = saved.iteration;
        trainer.steps = saved.steps;
        trainer.rate = saved.rate;
        trainer.random = saved.random;
        trainer.earnings = saved.earnings;
        trainer.policy = saved.policy;
        trainer.critic = saved.critic;
        trainer.policy_optimizer = saved.policy_optimizer;
        trainer.width_optimizer = saved.width_optimizer;
        trainer.critic_optimizer = saved.critic_optimizer;
        Ok(trainer)
    }

    /// Lo que hay que guardar para seguir más tarde. Todas las copias empiezan un episodio nuevo, también en este
    /// entrenamiento, para que los dos sigan igual sin guardar los mundos (ADR 0018).
    ///
    /// # Errors
    ///
    /// Si alguna copia no puede volver a empezar.
    pub fn checkpoint(&mut self) -> Result<Checkpoint, TrainError> {
        let fleet_seed = self.random.bits();
        self.fleet.restart(fleet_seed)?;
        self.fleet.stagger();
        self.earned.fill(0.0);
        Ok(Checkpoint {
            iteration: self.iteration,
            steps: self.steps,
            rate: self.rate,
            fleet_seed,
            random: self.random.clone(),
            earnings: self.earnings.clone(),
            policy: self.policy.clone(),
            critic: self.critic.clone(),
            policy_optimizer: self.policy_optimizer.clone(),
            width_optimizer: self.width_optimizer.clone(),
            critic_optimizer: self.critic_optimizer.clone(),
        })
    }

    #[must_use]
    pub const fn iteration(&self) -> u64 {
        self.iteration
    }

    #[must_use]
    pub const fn policy(&self) -> &Policy {
        &self.policy
    }

    /// En qué se ha ido el tiempo desde que se creó.
    #[must_use]
    pub const fn spent(&self) -> Spent {
        self.spent
    }

    /// Prueba, y aprende de lo que ha salido.
    ///
    /// # Errors
    ///
    /// Si falla una copia o el gradiente deja de ser finito.
    pub fn iterate(&mut self) -> Result<Report, TrainError> {
        self.iteration += 1;
        let start = Instant::now();
        let (episodes, physics) = self.explore()?;
        self.judge();
        let explored = start.elapsed();
        let (divergence, value_error) = self.learn()?;
        self.spent.add(physics, explored, start.elapsed());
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

    /// Da los pasos de una vuelta y los apunta. Devuelve también lo que han tardado los mundos.
    fn explore(&mut self) -> Result<(Vec<Episode>, Duration), TrainError> {
        let rollout = &mut self.rollout;
        rollout.clear();
        let does = self.fleet.action_size();
        let widths: Vec<f32> = self.policy.log_widths.iter().map(|w| w.exp()).collect();
        let (mut sights, mut finals) = (Vec::new(), Vec::new());
        let mut actions = vec![0.0; self.fleet.size() * does];
        let (mut episodes, mut physics) = (Vec::new(), Duration::ZERO);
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
            let start = Instant::now();
            self.fleet.step(&actions)?;
            physics += start.elapsed();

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
        Ok((episodes, physics))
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
                let mut sum = lesson.whole(batch);
                let share = batch.len() as f64 / order.len() as f64;
                totals.0 += sum.divergence * share;
                totals.1 += sum.value_error * share;
                self.follow(sum.divergence);
                self.improve(&mut sum)?;
            }
            last = totals;
        }
        Ok(last)
    }

    /// Cambia el ritmo según lo que se esté moviendo la política.
    fn follow(&mut self, divergence: f64) {
        let wanted = self.config.divergence;
        // Quien empieza fuera de los límites no vuelve a ellos por ir hacia el otro lado.
        if divergence > 2.0 * wanted {
            self.rate = (self.rate / 1.5).max(SLOWEST).min(self.rate);
        } else if divergence < 0.5 * wanted {
            self.rate = (self.rate * 1.5).min(FASTEST).max(self.rate);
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
    /// Las derivadas del reparto entero.
    fn whole(&self, batch: &[usize]) -> Piece {
        let mut pieces: Vec<Piece> = batch
            .par_chunks(PIECE)
            .map(|piece| self.slopes(piece))
            .collect();
        // Siempre en el mismo orden: sumar decimales en otro daría otro resultado.
        let mut sum = pieces.remove(0);
        for piece in pieces {
            add(&mut sum.policy, &piece.policy);
            add(&mut sum.widths, &piece.widths);
            add(&mut sum.critic, &piece.critic);
            sum.divergence += piece.divergence;
            sum.value_error += piece.value_error;
        }
        sum
    }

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

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use mn_physics::WorldError;

    use super::*;
    use crate::Outcome;

    /// Lo que ve cambia sin parar, premia una acción y castiga la otra, y acaba de las dos maneras.
    #[derive(Debug, Clone, Default)]
    struct Drift {
        step: u32,
        round: u32,
    }

    impl Environment for Drift {
        fn observation_size(&self) -> usize {
            3
        }

        fn action_size(&self) -> usize {
            2
        }

        fn longest_episode(&self) -> u32 {
            6
        }

        fn solved(&self) -> bool {
            true
        }

        fn reset(&mut self, random: &mut Random, sight: &mut [f32]) -> Result<(), WorldError> {
            self.step = 0;
            self.round += 1;
            sight.fill_with(|| random.normal() as f32);
            Ok(())
        }

        fn step(
            &mut self,
            action: &[f32],
            random: &mut Random,
            sight: &mut [f32],
        ) -> Result<Outcome, WorldError> {
            self.step += 1;
            sight.fill_with(|| random.between(-2.0, 5.0) as f32);
            let end = if self.round.is_multiple_of(2) {
                End::Failed
            } else {
                End::TimeUp
            };
            Ok(Outcome {
                reward: 3.0 * action[0] - action[1] + 1.0,
                end: (self.step == 6).then_some(end),
            })
        }
    }

    fn trainer(copies: usize, config: Config) -> Trainer<Drift> {
        Trainer::new(vec![Drift::default(); copies], config, 5).unwrap()
    }

    #[test]
    fn the_time_is_shared_out() {
        let seconds = Duration::from_secs;
        let mut spent = Spent::default();
        assert_eq!(spent.shares(), [0.0; 3]);
        spent.add(seconds(2), seconds(3), seconds(7));
        spent.add(seconds(3), seconds(5), seconds(9));
        let expected = Spent {
            physics: seconds(5),
            deciding: seconds(3),
            learning: seconds(8),
        };
        assert_eq!(spent, expected);
        assert_eq!(spent.shares(), [31.25, 18.75, 50.0]);
    }

    #[test]
    fn what_was_left_to_earn_is_guessed_when_time_runs_out() {
        // Con una copia sola: si el tiempo se le acaba a ella, se le acaba a todas.
        let mut trainer = trainer(1, Config::default());
        trainer.explore().unwrap();
        let moments = &trainer.rollout.moments;
        let ends = moments.iter().filter(|m| m.end == Some(End::TimeUp));
        let guesses: Vec<f32> = ends.map(|m| m.final_value).collect();
        assert!(guesses.len() >= 2);
        assert!(guesses.iter().all(|&guess| guess != 0.0), "{guesses:?}");
    }

    fn close(a: f32, b: f64, tolerance: f64) -> bool {
        (f64::from(a) - b).abs() <= tolerance * (1.0 + b.abs())
    }

    /// Unas cuantas operaciones en f32.
    const ROUNDING: f64 = 1e-5;

    #[test]
    fn exploring_writes_down_what_happened() {
        let config = Config {
            horizon: 1,
            width: 0.5,
            ..Config::default()
        };
        let mut trainer = trainer(200, config);
        let mut tape = Tape::default();
        let (mut earned, mut earnings) = (vec![0.0; 200], Normalizer::new(1));
        let mut ends = (0, 0);
        let mut draws = Vec::new();
        for step in 1..=14 {
            let before = trainer.fleet.observations().to_vec();
            let (episodes, _) = trainer.explore().unwrap();
            assert_eq!(trainer.steps, step * 200);
            assert_eq!(episodes.len(), trainer.fleet.finished().count());

            // Con un solo paso por vuelta, lo que normaliza es todavía lo que se usó.
            let (mut sights, mut finals) = (Vec::new(), Vec::new());
            trainer.policy.sight.apply(&before, &mut sights);
            trainer
                .policy
                .sight
                .apply(trainer.fleet.finals(), &mut finals);
            assert_eq!(trainer.rollout.sights, sights);
            let values = trainer.critic.forward(&sights, &mut tape).to_vec();
            let final_values = trainer.critic.forward(&finals, &mut tape).to_vec();
            let means = trainer.policy.network.forward(&sights, &mut tape).to_vec();
            assert_eq!(trainer.rollout.means, means);

            let outcomes: Vec<_> = trainer.fleet.outcomes().collect();
            for (earned, (reward, _)) in earned.iter_mut().zip(&outcomes) {
                *earned = 0.99 * *earned + f64::from(*reward);
                earnings.learn(&[*earned as f32]);
            }
            for (copy, (reward, end)) in outcomes.into_iter().enumerate() {
                let moment = trainer.rollout.moments[copy];
                assert_eq!((moment.end, moment.value), (end, values[copy]));
                let expected = f64::from(reward) / earnings.deviation(0);
                assert!(close(moment.reward, expected, ROUNDING));
                match end {
                    Some(End::TimeUp) => {
                        ends.0 += 1;
                        assert_eq!(moment.final_value, final_values[copy]);
                    }
                    Some(End::Failed) => ends.1 += 1,
                    None => {}
                }
                if end.is_some() {
                    earned[copy] = 0.0;
                }
                let (mean, action) = (
                    &means[copy * 2..][..2],
                    &trainer.rollout.actions[copy * 2..][..2],
                );
                let chance = log_chance(mean, &trainer.policy.log_widths, action);
                assert_eq!(trainer.rollout.log_chances[copy], chance);
                draws.extend((0..2).map(|i| f64::from(action[i] - mean[i]) / 0.5));
            }
        }
        assert!(ends.0 > 200 && ends.1 > 100, "{ends:?}");
        // 5600 tiradas: la media se aparta 1/√5600 = 0.013 y la varianza √(2/5600) = 0.019. Se dejan cinco veces.
        let mean = draws.iter().sum::<f64>() / 5600.0;
        let variance = draws.iter().map(|z| z * z).sum::<f64>() / 5600.0;
        assert_eq!(draws.len(), 5600);
        assert!(
            mean.abs() < 0.067 && (variance - 1.0).abs() < 0.095,
            "{mean} {variance}"
        );
    }

    #[test]
    fn judging_goes_copy_by_copy() {
        let mut trainer = trainer(5, Config::default());
        // La segunda vuelta no puede arrastrar nada de la primera.
        for _ in 0..2 {
            trainer.explore().unwrap();
            trainer.judge();
        }
        assert_eq!(trainer.rollout.moments.len(), 5 * 32);
        let mut sights = Vec::new();
        trainer
            .policy
            .sight
            .apply(trainer.fleet.observations(), &mut sights);
        let next = forward(&trainer.critic, &sights);
        let rule = Advantages {
            discount: 0.99,
            smoothing: 0.95,
        };
        let rollout = &trainer.rollout;
        let mut raw = vec![0.0; 5 * 32];
        for copy in 0..5 {
            let moments: Vec<Moment> = (0..32).map(|t| rollout.moments[t * 5 + copy]).collect();
            for (t, advantage) in rule.of(&moments, next[copy]).into_iter().enumerate() {
                raw[t * 5 + copy] = advantage;
                let expected = f64::from(moments[t].value + advantage);
                assert!(close(rollout.returns[t * 5 + copy], expected, ROUNDING));
            }
        }
        standardize(&mut raw);
        assert_eq!(rollout.advantages, raw);
    }

    #[test]
    fn standardized_numbers_have_mean_zero_and_deviation_one() {
        // Media 5 y desviación 2.
        let mut numbers = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        standardize(&mut numbers);
        assert_eq!(numbers, [-1.5, -0.5, -0.5, -0.5, 0.0, 0.0, 1.0, 2.0]);
        let mut same = [3.0; 4];
        standardize(&mut same);
        assert_eq!(same, [0.0; 4]);
    }

    #[test]
    fn a_batch_is_the_average_of_its_samples() {
        let config = Config {
            curiosity: 0.01,
            ..Config::default()
        };
        let mut trainer = trainer(20, config);
        trainer.explore().unwrap();
        trainer.judge();
        // Se mueve la política para que las probabilidades de antes y de ahora no sean las mismas.
        let old_widths = trainer.policy.log_widths.clone();
        trainer.policy.log_widths = vec![-0.1, 0.05];
        for x in trainer.policy.network.parameters_mut() {
            *x *= 1.1;
        }
        let trial = Trial {
            clip: 0.2,
            curiosity: 0.01,
        };
        let lesson = |batch| Lesson {
            policy: &trainer.policy,
            critic: &trainer.critic,
            rollout: &trainer.rollout,
            old_widths: &old_widths,
            trial,
            batch,
        };
        // Son tres piezas, y desordenadas.
        let batch: Vec<usize> = (0..600).map(|i| i * 7 % 640).collect();
        let whole = lesson(600).whole(&batch);

        let mut tape = Tape::default();
        let rollout = &trainer.rollout;
        let mut policy = vec![0.0; whole.policy.len()];
        let (mut widths, mut critic) = (vec![0.0; 2], vec![0.0; whole.critic.len()]);
        let (mut apart, mut error) = (0.0, 0.0);
        for &index in &batch {
            let sight = &rollout.sights[index * 3..][..3];
            let network = &trainer.policy.network;
            let means = network.forward(sight, &mut tape).to_vec();
            let sample = Sample {
                action: &rollout.actions[index * 2..][..2],
                log_chance: rollout.log_chances[index],
                advantage: rollout.advantages[index],
            };
            let mut slopes = vec![0.0; 2];
            trial.loss(
                &means,
                &trainer.policy.log_widths,
                sample,
                &mut slopes,
                &mut widths,
            );
            network.backward(&mut tape, &slopes, &mut policy);
            let old = (&rollout.means[index * 2..][..2], old_widths.as_slice());
            apart += divergence(&means, &trainer.policy.log_widths, old) / 600.0;
            let miss = trainer.critic.forward(sight, &mut tape)[0] - rollout.returns[index];
            error += f64::from(miss).powi(2) / 600.0;
            trainer.critic.backward(&mut tape, &[miss], &mut critic);
        }
        assert!(apart > 0.001 && error > 0.01);
        assert!((whole.divergence - apart).abs() < ROUNDING * apart);
        assert!((whole.value_error - error).abs() < ROUNDING * error);
        for (found, summed) in [
            (&whole.policy, &policy),
            (&whole.widths, &widths),
            (&whole.critic, &critic),
        ] {
            // Seiscientas sumas en f32, que se compensan entre ellas.
            let largest = summed
                .iter()
                .fold(0.0f64, |a, &b| a.max(f64::from(b).abs()))
                / 600.0;
            assert!(largest > 1e-4);
            for (found, summed) in found.iter().zip(summed) {
                let expected = f64::from(*summed) / 600.0;
                assert!((f64::from(*found) - expected).abs() < 1e-4 * largest);
            }
        }
    }

    #[test]
    fn learning_reports_the_average_of_its_batches() {
        // Tan despacio que las redes no se mueven, y con repartos que no miden lo mismo: 54, 54 y 52.
        let config = Config {
            rate: 1e-12,
            minibatches: 3,
            ..Config::default()
        };
        let mut trainer = trainer(5, config);
        trainer.explore().unwrap();
        trainer.judge();
        // Los sesgos de la última capa son los últimos parámetros: se mueven los dos centros 0.3.
        let parameters = trainer.policy.network.parameters_mut();
        let last = parameters.len() - 2;
        for bias in &mut parameters[last..] {
            *bias += 0.3;
        }
        let (apart, error) = trainer.learn().unwrap();
        // Dos campanas de ancho uno apartadas 0.3: 0.3²/2 cada una.
        assert!((apart - 0.09).abs() < ROUNDING, "{apart}");
        let rollout = &trainer.rollout;
        let pairs = rollout.moments.iter().zip(&rollout.returns);
        let squares = pairs.map(|(moment, back)| f64::from(moment.value - back).powi(2));
        let expected = squares.sum::<f64>() / 160.0;
        assert!(
            (error - expected).abs() < ROUNDING * expected,
            "{error} {expected}"
        );
    }

    #[test]
    fn the_rate_follows_the_divergence() {
        let mut trainer = trainer(1, Config::default());
        let mut after = |rate: f64, divergence: f64| {
            trainer.rate = rate;
            trainer.follow(divergence);
            trainer.rate
        };
        // Se busca 0.01: por debajo de la mitad acelera, por encima del doble frena.
        let rate = 1e-3;
        for (divergence, expected) in [
            (0.0, 1.5e-3),
            (0.0049, 1.5e-3),
            (0.005, rate),
            (0.01, rate),
            (0.02, rate),
            (0.0201, rate / 1.5),
            (1.0, rate / 1.5),
        ] {
            assert_eq!(after(rate, divergence), expected, "{divergence}");
        }
        assert_eq!(after(FASTEST, 0.0), FASTEST);
        assert_eq!(after(SLOWEST, 1.0), SLOWEST);
        assert_eq!(after(1e-12, 1.0), 1e-12);
        assert_eq!(after(0.5, 0.0), 0.5);
    }

    #[test]
    fn many_samples_go_through_the_network_like_one() {
        let trainer = trainer(1, Config::default());
        let mut random = Random::new(1, 0);
        let inputs: Vec<f32> = (0..3 * 600).map(|_| random.normal() as f32).collect();
        let network = &trainer.policy.network;
        assert_eq!(
            forward(network, &inputs),
            network.forward(&inputs, &mut Tape::default())
        );
    }

    #[test]
    fn the_report_gives_the_average_width() {
        let mut trainer = trainer(
            4,
            Config {
                rate: 1e-12,
                ..Config::default()
            },
        );
        trainer.policy.log_widths = vec![0.5f32.ln(), 0.25f32.ln()];
        assert!((trainer.iterate().unwrap().width - 0.375).abs() < 1e-6);
    }
}
