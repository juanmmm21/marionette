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
    /// Cambia cada número por su tangente hiperbólica, o por algo que no se distingue de ella al redondear.
    fn squash(numbers: &mut [Self]);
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
    ($kind:ty, $squash:expr) => {
        impl Real for $kind {
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;

            fn squash(numbers: &mut [Self]) {
                numbers.iter_mut().for_each(|x| *x = $squash(*x));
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

real!(f32, quick_tanh);
real!(f64, f64::tanh);

/// Un cociente de polinomios que se aparta de la tangente hiperbólica menos de `5e-7`. Sin saltos ni llamadas, el
/// compilador lo hace de ocho en ocho; la de la biblioteca va de una en una y era lo que más tardaba de la red.
fn quick_tanh(x: f32) -> f32 {
    /// A partir de aquí, en `f32` ya es uno.
    const FURTHEST: f32 = 7.905_31;
    const TOP: [f32; 7] = [
        -2.760_768_5e-16,
        2.000_188e-13,
        -8.604_672e-11,
        5.122_297e-8,
        1.485_722_4e-5,
        6.372_619e-4,
        4.893_524_6e-3,
    ];
    const BOTTOM: [f32; 4] = [1.198_258_4e-6, 1.185_347_1e-4, 2.268_434_6e-3, 4.893_525e-3];
    let x = x.clamp(-FURTHEST, FURTHEST);
    let square = x * x;
    let along = |factors: &[f32]| {
        factors
            .iter()
            .fold(0.0, |sum, factor| sum * square + factor)
    };
    x * along(&TOP) / along(&BOTTOM)
}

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
            }
            if layer + 2 < self.sizes.len() {
                T::squash(to);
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
                    // `x` ya es el `tanh`, y su derivada es `1 − x²`.
                    *slope = dot(row, outer) * (T::ONE - x * x);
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

/// Suma en ocho montones a la vez: en uno solo, cada suma tendría que esperar a la anterior.
fn dot<T: Real>(left: &[T], right: &[T]) -> T {
    let (left, left_rest) = left.as_chunks::<8>();
    let (right, right_rest) = right.as_chunks::<8>();
    let mut sums = [T::ZERO; 8];
    for (left, right) in left.iter().zip(right) {
        for ((sum, &l), &r) in sums.iter_mut().zip(left).zip(right) {
            *sum += l * r;
        }
    }
    let rest = left_rest.iter().zip(right_rest).map(|(&l, &r)| l * r);
    sums.into_iter().chain(rest).sum()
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_quick_tanh_is_the_tanh() {
        let worst = (-120_000..=120_000)
            .map(|i| i as f32 * 1e-4)
            .map(|x| (f64::from(quick_tanh(x)) - f64::from(x).tanh()).abs())
            .fold(0.0, f64::max);
        // Cuatro veces lo que hay entre dos `f32` seguidos cerca del uno, que es lo que suman sus redondeos.
        assert!(worst < 5e-7, "{worst:e}");
        assert_eq!(quick_tanh(0.0), 0.0);
        assert_eq!(quick_tanh(f32::INFINITY), quick_tanh(20.0));
        // Un número que no lo es tiene que verse, no taparse.
        assert!(quick_tanh(f32::NAN).is_nan());
    }

    #[test]
    fn a_dot_product_counts_every_number() {
        for length in [0, 1, 7, 8, 9, 27] {
            let numbers: Vec<f64> = (1..=length).map(f64::from).collect();
            let expected = f64::from(length * (length + 1) * (2 * length + 1) / 6);
            assert_eq!(dot(&numbers, &numbers), expected);
        }
    }
}
