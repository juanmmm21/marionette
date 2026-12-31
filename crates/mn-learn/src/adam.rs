use serde::{Deserialize, Serialize};

use crate::network::Real;

const FIRST: f64 = 0.9;
const SECOND: f64 = 0.999;

/// El optimizador Adam: cada parámetro avanza según la media de sus derivadas partida por lo que suelen
/// medir.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Adam<T> {
    means: Vec<T>,
    squares: Vec<T>,
    steps: u64,
}

impl<T: Real> Adam<T> {
    /// Para esta cantidad de parámetros.
    #[must_use]
    pub fn new(parameters: usize) -> Self {
        Self {
            means: vec![T::ZERO; parameters],
            squares: vec![T::ZERO; parameters],
            steps: 0,
        }
    }

    /// Cuántos parámetros mueve, si sus cuentas son posibles.
    pub(crate) fn size(&self) -> Option<usize> {
        let possible = self.means.len() == self.squares.len()
            && self.means.iter().all(|x| x.to_f64().is_finite())
            && self
                .squares
                .iter()
                .all(|x| x.to_f64().is_finite() && *x >= T::ZERO);
        possible.then_some(self.means.len())
    }

    /// Mueve `parameters` cuesta abajo. `rate` es lo que se mueve, más o menos, cada uno.
    ///
    /// # Panics
    ///
    /// Si no son tantos como se dijo al crearlo.
    pub fn step(&mut self, parameters: &mut [T], gradient: &[T], rate: f64) {
        assert_eq!(parameters.len(), self.means.len());
        assert_eq!(gradient.len(), self.means.len());
        self.steps += 1;
        // Las medias empiezan en cero, y al principio se quedan cortas.
        let warm = |keep: f64| 1.0 - keep.powf(self.steps as f64);
        let rate = T::from_f64(rate * warm(SECOND).sqrt() / warm(FIRST));
        // La pizca que evita dividir por cero, corregida como el resto.
        let tiny = T::from_f64(1e-5 * warm(SECOND).sqrt());
        let (first, second) = (T::from_f64(FIRST), T::from_f64(SECOND));
        let numbers = parameters
            .iter_mut()
            .zip(gradient)
            .zip(self.means.iter_mut().zip(&mut self.squares));
        for ((parameter, &slope), (mean, square)) in numbers {
            *mean = first * *mean + (T::ONE - first) * slope;
            *square = second * *square + (T::ONE - second) * slope * slope;
            *parameter += -rate * *mean / (square.sqrt() + tiny);
        }
    }
}

/// Encoge `gradient` si mide más que `limit`. Devuelve lo que medía.
pub fn clip_norm<T: Real>(gradient: &mut [T], limit: f64) -> f64 {
    let norm = gradient
        .iter()
        .map(|x| x.to_f64() * x.to_f64())
        .sum::<f64>()
        .sqrt();
    if norm > limit {
        let scale = T::from_f64(limit / norm);
        gradient.iter_mut().for_each(|x| *x = *x * scale);
    }
    norm
}
