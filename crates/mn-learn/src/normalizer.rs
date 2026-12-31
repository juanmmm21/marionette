use serde::{Deserialize, Serialize};

/// A cuántas desviaciones se corta lo que se ve.
const FURTHEST: f64 = 10.0;

/// La media y la desviación de cada número que se ha visto, para dejarlos todos alrededor de cero.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "Parts")]
pub struct Normalizer {
    count: f64,
    means: Vec<f64>,
    /// Sumas de los cuadrados de lo que se aparta cada uno de su media.
    spreads: Vec<f64>,
}

/// Lo mismo, tal como viene de un fichero.
#[derive(Deserialize)]
struct Parts {
    count: f64,
    means: Vec<f64>,
    spreads: Vec<f64>,
}

impl TryFrom<Parts> for Normalizer {
    type Error = &'static str;

    fn try_from(parts: Parts) -> Result<Self, Self::Error> {
        Self::from_parts(parts.count, parts.means, parts.spreads)
            .ok_or("these cannot be the mean and the spread of anything")
    }
}

impl Normalizer {
    /// Hasta que no vea nada, deja los números como están.
    #[must_use]
    pub fn new(size: usize) -> Self {
        Self {
            count: 0.0,
            means: vec![0.0; size],
            spreads: vec![0.0; size],
        }
    }

    /// Uno que ya había visto cosas. No vale si las listas no miden lo mismo o hay algún número imposible.
    #[must_use]
    pub fn from_parts(count: f64, means: Vec<f64>, spreads: Vec<f64>) -> Option<Self> {
        let possible = count.is_finite()
            && count >= 0.0
            && means.len() == spreads.len()
            && means.iter().all(|mean| mean.is_finite())
            && spreads.iter().all(|s| s.is_finite() && *s >= 0.0);
        possible.then_some(Self {
            count,
            means,
            spreads,
        })
    }

    #[must_use]
    pub fn size(&self) -> usize {
        self.means.len()
    }

    /// Cuántas muestras ha visto.
    #[must_use]
    pub const fn count(&self) -> f64 {
        self.count
    }

    #[must_use]
    pub fn means(&self) -> &[f64] {
        &self.means
    }

    #[must_use]
    pub fn spreads(&self) -> &[f64] {
        &self.spreads
    }

    /// Aprende de unas cuantas muestras, una detrás de otra.
    pub fn learn(&mut self, samples: &[f32]) {
        for sample in samples.chunks_exact(self.means.len()) {
            self.count += 1.0;
            for ((mean, spread), &x) in self.means.iter_mut().zip(&mut self.spreads).zip(sample) {
                // Welford: no resta números grandes parecidos.
                let before = f64::from(x) - *mean;
                *mean += before / self.count;
                *spread += before * (f64::from(x) - *mean);
            }
        }
    }

    /// La desviación de uno de los números. Uno, si no ha cambiado nunca.
    #[must_use]
    pub fn deviation(&self, index: usize) -> f64 {
        let variance = self.spreads[index] / self.count.max(1.0);
        // Lo que no cambia no dice nada, y dividir por casi cero lo convertiría en ruido.
        if variance > 1e-12 {
            variance.sqrt()
        } else {
            1.0
        }
    }

    /// Deja en `out` las muestras normalizadas.
    pub fn apply(&self, samples: &[f32], out: &mut Vec<f32>) {
        out.clear();
        let deviations: Vec<f64> = (0..self.size()).map(|i| self.deviation(i)).collect();
        for sample in samples.chunks_exact(self.means.len()) {
            out.extend(sample.iter().zip(&self.means).zip(&deviations).map(
                |((&x, mean), deviation)| {
                    ((f64::from(x) - mean) / deviation).clamp(-FURTHEST, FURTHEST) as f32
                },
            ));
        }
    }
}
