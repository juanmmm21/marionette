use thiserror::Error;

use crate::{Network, NetworkError, Normalizer, Policy};

/// Por dónde empieza un fichero de niveles.
const MARK: &[u8; 4] = b"MNL1";
/// Más capas que estas no las tiene ninguna red de aquí, y un fichero roto podría pedir cualquier cosa.
const MOST_LAYERS: usize = 16;

/// Lo que sabía un robot en un momento del entrenamiento, y la nota que sacó.
#[derive(Debug, Clone, PartialEq)]
pub struct Level {
    pub policy: Policy,
    /// Exámenes que aprobó, y cuántos hizo.
    pub solved: u32,
    pub exams: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum LevelError {
    #[error("this is not a file of levels")]
    WrongMark,
    #[error("the file ends too soon")]
    TooShort,
    #[error("the file goes on after its last level")]
    TooLong,
    #[error("a level has impossible numbers")]
    Impossible,
    #[error(transparent)]
    Network(#[from] NetworkError),
}

/// Junta unos cuantos niveles en un fichero que se lee sin interpretar texto, para el navegador (ADR 0023).
/// Los números van seguidos y con el byte menor primero.
#[must_use]
pub fn pack(levels: &[Level]) -> Vec<u8> {
    let mut bytes = MARK.to_vec();
    bytes.extend((levels.len() as u32).to_le_bytes());
    for Level {
        policy,
        solved,
        exams,
    } in levels
    {
        let sizes = policy.network.sizes();
        for number in [*solved, *exams, sizes.len() as u32] {
            bytes.extend(number.to_le_bytes());
        }
        bytes.extend(sizes.iter().flat_map(|&size| (size as u32).to_le_bytes()));
        let numbers = policy.network.parameters().iter().chain(&policy.log_widths);
        bytes.extend(numbers.flat_map(|x| x.to_le_bytes()));
        let sight = &policy.sight;
        bytes.extend(sight.count().to_le_bytes());
        let numbers = sight.means().iter().chain(sight.spreads());
        bytes.extend(numbers.flat_map(|x| x.to_le_bytes()));
    }
    bytes
}

/// Lo contrario de [`pack`].
///
/// # Errors
///
/// Si no es un fichero de esos, está cortado o trae algo que no puede ser.
pub fn unpack(bytes: &[u8]) -> Result<Vec<Level>, LevelError> {
    let mut rest = Rest(bytes);
    if rest.take::<4>()? != *MARK {
        return Err(LevelError::WrongMark);
    }
    let count = rest.integer()?;
    let mut levels = Vec::new();
    for _ in 0..count {
        let (solved, exams, layers) = (rest.integer()?, rest.integer()?, rest.integer()? as usize);
        if !(2..=MOST_LAYERS).contains(&layers) || solved > exams {
            return Err(LevelError::Impossible);
        }
        let mut sizes = Vec::with_capacity(layers);
        for _ in 0..layers {
            sizes.push(rest.integer()? as usize);
        }
        let mut parameters = 0usize;
        for pair in sizes.windows(2) {
            let layer = pair[0].checked_add(1).and_then(|n| n.checked_mul(pair[1]));
            parameters = layer
                .and_then(|layer| parameters.checked_add(layer))
                .ok_or(LevelError::Impossible)?;
        }
        let network = Network::from_parameters(&sizes, rest.singles(parameters)?)?;
        let (inputs, outputs) = (sizes[0], sizes[layers - 1]);
        let log_widths = rest.singles(outputs)?;
        let count = f64::from_le_bytes(rest.take()?);
        let (means, spreads) = (rest.doubles(inputs)?, rest.doubles(inputs)?);
        let sight = Normalizer::from_parts(count, means, spreads).ok_or(LevelError::Impossible)?;
        let policy = Policy {
            network,
            log_widths,
            sight,
        };
        if !policy.fits(inputs, outputs) {
            return Err(LevelError::Impossible);
        }
        levels.push(Level {
            policy,
            solved,
            exams,
        });
    }
    if rest.0.is_empty() {
        Ok(levels)
    } else {
        Err(LevelError::TooLong)
    }
}

/// Lo que queda por leer.
struct Rest<'a>(&'a [u8]);

impl Rest<'_> {
    fn take<const N: usize>(&mut self) -> Result<[u8; N], LevelError> {
        let (taken, rest) = self.0.split_first_chunk().ok_or(LevelError::TooShort)?;
        self.0 = rest;
        Ok(*taken)
    }

    fn integer(&mut self) -> Result<u32, LevelError> {
        self.take().map(u32::from_le_bytes)
    }

    /// Lo comprueba antes de reservar sitio: la cuenta viene del fichero.
    fn room(&self, count: usize, size: usize) -> Result<(), LevelError> {
        let enough = count.checked_mul(size).is_some_and(|n| n <= self.0.len());
        enough.then_some(()).ok_or(LevelError::TooShort)
    }

    fn singles(&mut self, count: usize) -> Result<Vec<f32>, LevelError> {
        self.room(count, 4)?;
        (0..count)
            .map(|_| self.take().map(f32::from_le_bytes))
            .collect()
    }

    fn doubles(&mut self, count: usize) -> Result<Vec<f64>, LevelError> {
        self.room(count, 8)?;
        (0..count)
            .map(|_| self.take().map(f64::from_le_bytes))
            .collect()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::Random;

    fn level(solved: u32) -> Level {
        let mut random = Random::new(u64::from(solved), 0);
        let mut sight = Normalizer::new(3);
        sight.learn(&[1.0, 2.0, 3.5, 0.5, 2.5, -1.0]);
        Level {
            policy: Policy {
                network: Network::new(&[3, 5, 2], 0.5, &mut random).unwrap(),
                log_widths: vec![-0.5, 0.25],
                sight,
            },
            solved,
            exams: 100,
        }
    }

    #[test]
    fn what_is_packed_comes_out_the_same() {
        // Aprobarlos todos también se puede.
        let levels = [level(3), level(100)];
        assert_eq!(unpack(&pack(&levels)).unwrap(), levels);
        assert_eq!(unpack(&pack(&[])).unwrap(), []);
    }

    #[test]
    fn a_file_cut_anywhere_is_an_error() {
        let bytes = pack(&[level(3), level(99)]);
        for end in 0..bytes.len() {
            assert_eq!(unpack(&bytes[..end]).unwrap_err(), LevelError::TooShort);
        }
        let longer = [&bytes[..], &[0]].concat();
        assert_eq!(unpack(&longer).unwrap_err(), LevelError::TooLong);
    }

    #[test]
    fn what_cannot_be_is_an_error() {
        let bytes = pack(&[level(3)]);
        let changed = |at: usize, new: &[u8]| {
            let mut bytes = bytes.clone();
            bytes[at..at + new.len()].copy_from_slice(new);
            unpack(&bytes).unwrap_err()
        };
        assert_eq!(changed(0, b"PK"), LevelError::WrongMark);
        // Aprobar más exámenes de los que hizo.
        assert_eq!(changed(8, &[101]), LevelError::Impossible);
        // Una capa, y muchísimas.
        assert_eq!(changed(16, &[1]), LevelError::Impossible);
        assert_eq!(changed(16, &[17]), LevelError::Impossible);
        // Una red más grande que el fichero, y una que no se puede ni contar.
        assert_eq!(changed(20, &[255; 3]), LevelError::TooShort);
        let huge = changed(20, &[255; 8]);
        assert!(matches!(
            huge,
            LevelError::TooShort | LevelError::Impossible
        ));
        // Una capa vacía.
        assert!(matches!(changed(24, &[0]), LevelError::Network(_)));
        // Tres tamaños detrás de la cabecera; luego, los pesos, los anchos y lo que ha visto.
        let weights = 20 + 3 * 4;
        let widths = weights + 4 * (4 * 5 + 6 * 2);
        let sight = widths + 4 * 2;
        let nan = f32::NAN.to_le_bytes();
        assert!(matches!(changed(weights, &nan), LevelError::Network(_)));
        assert_eq!(changed(widths, &nan), LevelError::Impossible);
        let negative = (-1.0f64).to_le_bytes();
        assert_eq!(changed(sight, &negative), LevelError::Impossible);
    }
}
