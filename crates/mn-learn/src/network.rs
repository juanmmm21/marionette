use std::fmt::Debug;
use std::iter::Sum;
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::Random;

/// Con lo que calcula una red: `f32` para entrenar y `f64` para comprobar las derivadas.
pub trait Real:
    Copy
    + Debug
    + PartialOrd
    + Send
    + Sync
    + Add<Output = Self>
    + AddAssign
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + Sum
    + 'static
{
    const ZERO: Self;
    const ONE: Self;
    #[must_use]
    fn tanh(self) -> Self;
    #[must_use]
    fn sqrt(self) -> Self;
    #[must_use]
    fn exp(self) -> Self;
    /// Redondea si hace falta.
    #[must_use]
    fn from_f64(value: f64) -> Self;
    #[must_use]
    fn to_f64(self) -> f64;
}

macro_rules! real {
    ($kind:ty) => {
        impl Real for $kind {
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;

            fn tanh(self) -> Self {
                self.tanh()
            }

            fn sqrt(self) -> Self {
                self.sqrt()
            }

            fn exp(self) -> Self {
                self.exp()
            }

            fn from_f64(value: f64) -> Self {
                value as Self
            }

            fn to_f64(self) -> f64 {
                self.into()
            }
        }
    };
}

real!(f32);
real!(f64);

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum NetworkError {
    #[error("a network needs at least an input and an output, and no empty layer: got {0:?}")]
    InvalidSizes(Vec<usize>),
    #[error("a network of sizes {sizes:?} has {expected} parameters, not {actual}")]
    WrongParameters {
        sizes: Vec<usize>,
        expected: usize,
        actual: usize,
    },
    #[error("the parameters of a network have to be finite")]
    NotFinite,
}

/// Capas en las que todo se conecta con todo, con `tanh` entre una y otra.
///
/// Los parámetros van seguidos, capa a capa: primero los pesos, con los de cada entrada juntos, y luego los
/// sesgos.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(
    try_from = "Parts<T>",
    bound(deserialize = "T: Real + Deserialize<'de>")
)]
pub struct Network<T> {
    sizes: Vec<usize>,
    parameters: Vec<T>,
}

/// Lo mismo, tal como viene de un fichero.
#[derive(Deserialize)]
struct Parts<T> {
    sizes: Vec<usize>,
    parameters: Vec<T>,
}

impl<T: Real> TryFrom<Parts<T>> for Network<T> {
    type Error = NetworkError;

    fn try_from(parts: Parts<T>) -> Result<Self, NetworkError> {
        Self::from_parameters(&parts.sizes, parts.parameters)
    }
}

/// Lo que hay que recordar de una pasada para poder volver. Se aprovecha de una vez para otra.
#[derive(Debug, Clone, Default)]
pub struct Tape<T> {
    /// Lo que sale de cada capa, con la entrada la primera. Dentro, una muestra tras otra.
    layers: Vec<Vec<T>>,
    /// La derivada respecto a lo que entra y a lo que sale de la capa por la que se va.
    slopes: [Vec<T>; 2],
}

impl<T: Real> Network<T> {
    /// Una red nueva. `sizes` va de lo que ve a lo que da, y `last_gain` dice lo grandes que empiezan los
    /// pesos de la última capa.
    ///
    /// # Errors
    ///
    /// Si falta la entrada o la salida, o si hay alguna capa vacía.
    pub fn new(sizes: &[usize], last_gain: f64, random: &mut Random) -> Result<Self, NetworkError> {
        check(sizes)?;
        let mut parameters = Vec::with_capacity(count(sizes));
        for (layer, pair) in sizes.windows(2).enumerate() {
            let (inputs, outputs) = (pair[0], pair[1]);
            let last = layer + 2 == sizes.len();
            let gain = if last { last_gain } else { HIDDEN_GAIN };
            let weights = orthogonal(inputs, outputs, random);
            parameters.extend(weights.into_iter().map(|w| T::from_f64(gain * w)));
            parameters.extend(std::iter::repeat_n(T::ZERO, outputs));
        }
        Ok(Self {
            sizes: sizes.to_vec(),
            parameters,
        })
    }

    /// Una red con parámetros que ya se tenían.
    ///
    /// # Errors
    ///
    /// Si los tamaños no valen, no tocan esos parámetros o alguno no es finito.
    pub fn from_parameters(sizes: &[usize], parameters: Vec<T>) -> Result<Self, NetworkError> {
        check(sizes)?;
        let expected = count(sizes);
        if parameters.len() != expected {
            return Err(NetworkError::WrongParameters {
                sizes: sizes.to_vec(),
                expected,
                actual: parameters.len(),
            });
        }
        if !parameters.iter().all(|x| x.to_f64().is_finite()) {
            return Err(NetworkError::NotFinite);
        }
        Ok(Self {
            sizes: sizes.to_vec(),
            parameters,
        })
    }

    #[must_use]
    pub fn sizes(&self) -> &[usize] {
        &self.sizes
    }

    #[must_use]
    pub fn parameters(&self) -> &[T] {
        &self.parameters
    }

    pub fn parameters_mut(&mut self) -> &mut [T] {
        &mut self.parameters
    }

    /// Lo que da la red para cada muestra de `inputs`, que van una detrás de otra.
    ///
    /// # Panics
    ///
    /// Si `inputs` no son muestras enteras.
    pub fn forward<'tape>(&self, inputs: &[T], tape: &'tape mut Tape<T>) -> &'tape [T] {
        let samples = inputs.len() / self.sizes[0];
        assert_eq!(inputs.len(), samples * self.sizes[0], "a sample is cut");
        tape.layers.resize_with(self.sizes.len(), Vec::new);
        tape.layers[0].clear();
        tape.layers[0].extend_from_slice(inputs);
        let mut start = 0;
        for (layer, pair) in self.sizes.windows(2).enumerate() {
            let (width, height) = (pair[0], pair[1]);
            let (weights, biases) = self.layer(start, width, height);
            start += (width + 1) * height;
            let (before, after) = tape.layers.split_at_mut(layer + 1);
            let (from, to) = (&before[layer], &mut after[0]);
            to.clear();
            to.resize(samples * height, T::ZERO);
            for (from, to) in from.chunks_exact(width).zip(to.chunks_exact_mut(height)) {
                to.copy_from_slice(biases);
                for (&x, row) in from.iter().zip(weights.chunks_exact(height)) {
                    add_scaled(to, row, x);
                }
                if layer + 2 < self.sizes.len() {
                    to.iter_mut().for_each(|y| *y = y.tanh());
                }
            }
        }
        &tape.layers[self.sizes.len() - 1]
    }

    /// Vuelve por donde fue la última [`forward`](Self::forward) de `tape` y suma a `gradient` la derivada
    /// respecto a cada parámetro. `slopes` es la derivada respecto a lo que dio la red.
    ///
    /// # Panics
    ///
    /// Si `slopes` o `gradient` no tienen el tamaño que toca.
    pub fn backward(&self, tape: &mut Tape<T>, slopes: &[T], gradient: &mut [T]) {
        let Tape {
            layers,
            slopes: [outer, inner],
        } = tape;
        assert_eq!(
            layers.len(),
            self.sizes.len(),
            "there is nothing to go back over"
        );
        assert_eq!(layers[self.sizes.len() - 1].len(), slopes.len());
        assert_eq!(gradient.len(), self.parameters.len());
        outer.clear();
        outer.extend_from_slice(slopes);
        let mut end = self.parameters.len();
        for (layer, pair) in self.sizes.windows(2).enumerate().rev() {
            let (width, height) = (pair[0], pair[1]);
            let start = end - (width + 1) * height;
            let (weights, _) = self.layer(start, width, height);
            let (weight_slopes, bias_slopes) = gradient[start..end].split_at_mut(width * height);
            end = start;
            inner.clear();
            inner.resize(layers[layer].len(), T::ZERO);
            let samples = layers[layer]
                .chunks_exact(width)
                .zip(inner.chunks_exact_mut(width))
                .zip(outer.chunks_exact(height));
            for ((from, inner), outer) in samples {
                add_scaled(bias_slopes, outer, T::ONE);
                for (&x, row) in from.iter().zip(weight_slopes.chunks_exact_mut(height)) {
                    add_scaled(row, outer, x);
                }
                // Antes de la primera capa no hay nada que ajustar.
                if layer == 0 {
                    continue;
                }
                for ((slope, &x), row) in
                    inner.iter_mut().zip(from).zip(weights.chunks_exact(height))
                {
                    let sum: T = row.iter().zip(outer).map(|(&w, &s)| w * s).sum();
                    // `x` ya es el `tanh`, y su derivada es `1 − x²`.
                    *slope = sum * (T::ONE - x * x);
                }
            }
            std::mem::swap(outer, inner);
        }
    }

    fn layer(&self, start: usize, width: usize, height: usize) -> (&[T], &[T]) {
        self.parameters[start..start + (width + 1) * height].split_at(width * height)
    }
}

/// La que mantiene el tamaño de lo que pasa por un `tanh`.
const HIDDEN_GAIN: f64 = std::f64::consts::SQRT_2;

fn check(sizes: &[usize]) -> Result<(), NetworkError> {
    if sizes.len() < 2 || sizes.contains(&0) {
        return Err(NetworkError::InvalidSizes(sizes.to_vec()));
    }
    Ok(())
}

fn count(sizes: &[usize]) -> usize {
    sizes.windows(2).map(|pair| (pair[0] + 1) * pair[1]).sum()
}

fn add_scaled<T: Real>(sum: &mut [T], other: &[T], factor: T) {
    for (sum, &other) in sum.iter_mut().zip(other) {
        *sum += other * factor;
    }
}

/// Una matriz de `rows` por `columns` al azar en la que las filas, o las columnas si son menos, miden uno y
/// son perpendiculares entre sí.
fn orthogonal(rows: usize, columns: usize, random: &mut Random) -> Vec<f64> {
    let (few, long) = (rows.min(columns), rows.max(columns));
    let mut vectors: Vec<Vec<f64>> = Vec::with_capacity(few);
    while vectors.len() < few {
        let mut vector: Vec<f64> = (0..long).map(|_| random.normal()).collect();
        // Dos veces, porque la primera deja un resto de redondeo.
        for _ in 0..2 {
            for other in &vectors {
                let along: f64 = vector.iter().zip(other).map(|(a, b)| a * b).sum();
                add_scaled(&mut vector, other, -along);
            }
        }
        let length = vector.iter().map(|x| x * x).sum::<f64>().sqrt();
        // Casi en el plano de las otras: se prueba con una nueva.
        if length > 1e-6 {
            vectors.push(vector.into_iter().map(|x| x / length).collect());
        }
    }
    (0..rows * columns)
        .map(|index| {
            let (row, column) = (index / columns, index % columns);
            if rows <= columns {
                vectors[row][column]
            } else {
                vectors[column][row]
            }
        })
        .collect()
}
