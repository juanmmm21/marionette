use std::f64::consts::PI;

use mn_physics::WorldError;
use serde::{Deserialize, Serialize};

use crate::network::Real;
use crate::{Environment, Episode, Network, Normalizer, Random, Tape};

/// Lo que hace el robot según lo que ve: una campana de Gauss alrededor de lo que da la red.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Policy {
    pub network: Network<f32>,
    /// Logaritmo de la desviación de cada acción.
    pub log_widths: Vec<f32>,
    pub sight: Normalizer,
}

impl Policy {
    /// Si las tres partes son de un robot que ve y hace estas cantidades de cosas.
    #[must_use]
    pub fn fits(&self, observation_size: usize, action_size: usize) -> bool {
        let sizes = self.network.sizes();
        sizes[0] == observation_size
            && sizes[sizes.len() - 1] == action_size
            && self.log_widths.len() == action_size
            && self.log_widths.iter().all(|width| width.is_finite())
            && self.sight.size() == observation_size
    }

    /// Lo que hace cuando no está probando: el centro de la campana. `observation` va sin normalizar.
    pub fn act(&self, observation: &[f32], tape: &mut Tape<f32>, action: &mut [f32]) {
        let mut seen = Vec::with_capacity(observation.len());
        self.sight.apply(observation, &mut seen);
        action.copy_from_slice(self.network.forward(&seen, tape));
    }
}

/// Una acción que se probó, y lo que salió de ella.
#[derive(Debug, Clone, Copy)]
pub struct Sample<'a, T> {
    pub action: &'a [T],
    /// El logaritmo de lo probable que era cuando se eligió.
    pub log_chance: T,
    pub advantage: T,
}

/// Cuánto se deja alejar una acción de lo probable que era, y cuánto se premia seguir probando.
#[derive(Debug, Clone, Copy)]
pub struct Trial<T> {
    pub clip: T,
    pub curiosity: T,
}

/// El logaritmo de la densidad de `action` en la campana.
pub(crate) fn log_chance<T: Real>(means: &[T], log_widths: &[T], action: &[T]) -> T {
    let half = T::from_f64(0.5);
    let constant = T::from_f64(0.5 * (2.0 * PI).ln());
    means
        .iter()
        .zip(log_widths)
        .zip(action)
        .map(|((&mean, &log_width), &action)| {
            let z = (action - mean) / log_width.exp();
            -half * z * z - log_width - constant
        })
        .sum()
}

impl<T: Real> Trial<T> {
    /// Lo que hay que hacer pequeño para mejorar: el objetivo recortado de PPO, cambiado de signo, menos el
    /// premio por probar. Suma sus derivadas respecto al centro y al logaritmo del ancho.
    pub fn loss(
        &self,
        means: &[T],
        log_widths: &[T],
        sample: Sample<'_, T>,
        mean_slopes: &mut [T],
        width_slopes: &mut [T],
    ) -> T {
        let ratio = (log_chance(means, log_widths, sample.action) - sample.log_chance).exp();
        let (low, high) = (T::ONE - self.clip, T::ONE + self.clip);
        let clipped = if ratio < low {
            low
        } else if ratio > high {
            high
        } else {
            ratio
        };
        let (free, held) = (ratio * sample.advantage, clipped * sample.advantage);
        // Se cuenta la peor. Si es la recortada, moverse más no cambia nada.
        let (gain, pull) = if free <= held {
            (free, free)
        } else {
            (held, T::ZERO)
        };
        let mut loss = -gain;
        for index in 0..means.len() {
            let width = log_widths[index].exp();
            let z = (sample.action[index] - means[index]) / width;
            mean_slopes[index] += -pull * z / width;
            width_slopes[index] += -pull * (z * z - T::ONE) - self.curiosity;
            loss += -self.curiosity * log_widths[index];
        }
        loss
    }
}

/// Lo que se aparta la campana de ahora de la de antes (divergencia KL).
pub(crate) fn divergence(means: &[f32], log_widths: &[f32], old: (&[f32], &[f32])) -> f64 {
    let (old_means, old_log_widths) = old;
    (0..means.len())
        .map(|i| {
            let (log_width, old_log_width) =
                (f64::from(log_widths[i]), f64::from(old_log_widths[i]));
            let apart = f64::from(means[i]) - f64::from(old_means[i]);
            let squares = (2.0 * old_log_width).exp() + apart * apart;
            log_width - old_log_width + 0.5 * squares / (2.0 * log_width).exp() - 0.5
        })
        .sum()
}

/// Juega episodios enteros sin probar nada nuevo, y cuenta cómo le fue en cada uno. `look` ve la tarea
/// después de cada paso.
///
/// # Errors
///
/// Si falla la física.
pub fn evaluate<E: Environment>(
    policy: &Policy,
    task: &mut E,
    episodes: usize,
    seed: u64,
    mut look: impl FnMut(&E),
) -> Result<Vec<Episode>, WorldError> {
    let mut random = Random::new(seed, u64::MAX);
    let mut observation = vec![0.0; task.observation_size()];
    let mut action = vec![0.0; task.action_size()];
    let mut tape = Tape::default();
    let mut played = Vec::with_capacity(episodes);
    for _ in 0..episodes {
        task.reset(&mut random, &mut observation)?;
        let mut episode = Episode {
            reward: 0.0,
            steps: 0,
            solved: false,
        };
        loop {
            policy.act(&observation, &mut tape, &mut action);
            let outcome = task.step(&action, &mut random, &mut observation)?;
            look(task);
            episode.reward += f64::from(outcome.reward);
            episode.steps += 1;
            if outcome.end.is_some() {
                break;
            }
        }
        episode.solved = task.solved();
        played.push(episode);
    }
    Ok(played)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// La integral de p·ln(p/q) hecha a trocitos.
    fn integral(mean: f32, log_width: f32, old_mean: f32, old_log_width: f32) -> f64 {
        let step = 1e-3;
        (-20_000..20_000)
            .map(|i| {
                let x = [f64::from(i) * step];
                let old = log_chance(&[f64::from(old_mean)], &[f64::from(old_log_width)], &x);
                let new = log_chance(&[f64::from(mean)], &[f64::from(log_width)], &x);
                old.exp() * (old - new) * step
            })
            .sum()
    }

    #[test]
    fn the_divergence_is_its_integral() {
        assert_eq!(divergence(&[0.3], &[0.2], (&[0.3], &[0.2])), 0.0);
        for (mean, width, old_mean, old_width) in [
            (0.5, 0.0, 0.0, 0.0),
            (0.0, 0.5, 0.0, -0.3),
            (-1.0, -0.4, 0.7, 0.3),
        ] {
            let expected = integral(mean, width, old_mean, old_width);
            let found = divergence(&[mean], &[width], (&[old_mean], &[old_width]));
            // La suma de una campana a trocitos es exacta salvo redondeo si el trozo es mucho menor que ella.
            assert!((found - expected).abs() < 1e-9, "{found} {expected}");
            // Con dos acciones independientes se suman.
            let twice = divergence(&[mean; 2], &[width; 2], (&[old_mean; 2], &[old_width; 2]));
            assert!((twice - 2.0 * found).abs() < 1e-12);
        }
    }
}
