use std::f64::consts::TAU;

use serde::{Deserialize, Serialize};

/// Generador xoshiro256++. Está aquí para que cambiar de versión de una dependencia no cambie los
/// entrenamientos viejos. No sirve para nada secreto.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Random {
    state: [u64; 4],
}

impl Random {
    /// Cada pareja de `seed` y `stream` da una serie que no tiene que ver con las demás.
    #[must_use]
    pub fn new(seed: u64, stream: u64) -> Self {
        // `SplitMix64`, como piden los autores de xoshiro. La serie entra ya revuelta, para que las parejas
        // (1, 2) y (2, 1) no se parezcan.
        let mut mixer = seed ^ mix(stream.wrapping_add(GOLDEN));
        let state = std::array::from_fn(|_| {
            mixer = mixer.wrapping_add(GOLDEN);
            mix(mixer)
        });
        Self { state }
    }

    /// Sesenta y cuatro bits al azar.
    pub fn bits(&mut self) -> u64 {
        let s = &mut self.state;
        let result = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let shifted = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= shifted;
        s[3] = s[3].rotate_left(45);
        result
    }

    /// Entre cero, que puede salir, y uno, que no.
    pub fn unit(&mut self) -> f64 {
        // Los 53 bits que caben en un `f64`.
        (self.bits() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Entre `low` y `high`.
    pub fn between(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.unit()
    }

    /// Un entero menor que `count`.
    ///
    /// # Panics
    ///
    /// Si `count` es cero: no hay ninguno.
    pub fn below(&mut self, count: usize) -> usize {
        assert!(count > 0, "there is nothing below zero");
        // La parte alta de un producto de 128 bits. El sesgo es menor que `count / 2⁶⁴`.
        ((u128::from(self.bits()) * count as u128) >> 64) as usize
    }

    /// De una campana de Gauss con media cero y desviación uno.
    pub fn normal(&mut self) -> f64 {
        // Box-Muller, y se tira la segunda: guardarla haría depender la serie de cuántas se han pedido.
        let radius = (-2.0 * (1.0 - self.unit()).ln()).sqrt();
        radius * (TAU * self.unit()).cos()
    }

    /// Desordena `items`.
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for last in (1..items.len()).rev() {
            items.swap(last, self.below(last + 1));
        }
    }
}

const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::{GOLDEN, Random, mix};

    /// Los primeros de la versión de referencia en C con el estado 1, 2, 3, 4.
    #[test]
    fn it_is_the_generator_it_says() {
        let mut random = Random {
            state: [1, 2, 3, 4],
        };
        let expected = [
            41_943_041,
            58_720_359,
            3_588_806_011_781_223,
            3_591_011_842_654_386,
            9_228_616_714_210_784_205,
            9_973_669_472_204_895_162,
            14_011_001_112_246_962_877,
            12_406_186_145_184_390_807,
            15_849_039_046_786_891_736,
            10_450_023_813_501_588_000,
        ];
        assert_eq!(expected.map(|_| random.bits()), expected);
    }

    /// Los de `SplitMix64` con la semilla 1234567.
    #[test]
    fn it_is_the_mixer_it_says() {
        let expected = [
            6_457_827_717_110_365_317,
            3_203_168_211_198_807_973,
            9_817_491_932_198_370_423,
        ];
        let mut state = 1_234_567u64;
        for value in expected {
            state = state.wrapping_add(GOLDEN);
            assert_eq!(mix(state), value);
        }
    }
}
