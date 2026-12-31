use mn_physics::WorldError;
use rayon::prelude::*;
use thiserror::Error;

use crate::{End, Environment, Random};

#[derive(Debug, Clone, PartialEq, Error)]
pub enum FleetError {
    #[error("a fleet needs at least one environment")]
    Empty,
    #[error("an environment has to see something and decide something")]
    Idle,
    #[error(
        "environment {index} sees {observation} numbers and decides {action}, unlike the first"
    )]
    Uneven {
        index: usize,
        observation: usize,
        action: usize,
    },
    #[error("expected {expected} numbers of action, got {actual}")]
    WrongActions { expected: usize, actual: usize },
    #[error("environment {index} failed: {source}")]
    Environment { index: usize, source: WorldError },
}

/// Un episodio acabado.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Episode {
    /// Lo que sumó, sin descontar nada.
    pub reward: f64,
    /// Lo que duró, en pasos de control.
    pub steps: u32,
}

/// Muchas copias de una tarea que avanzan a la vez.
#[derive(Debug)]
pub struct Fleet<E> {
    slots: Vec<Slot<E>>,
    observation_size: usize,
    action_size: usize,
    observations: Vec<f32>,
    finals: Vec<f32>,
}

/// Una copia y todo lo que es solo suyo.
#[derive(Debug)]
struct Slot<E> {
    environment: E,
    random: Random,
    running: Episode,
    reward: f32,
    end: Option<End>,
    finished: Option<Episode>,
}

const NEW: Episode = Episode {
    reward: 0.0,
    steps: 0,
};

impl<E: Environment> Fleet<E> {
    /// Pone en marcha todas las copias. Con la misma semilla y las mismas acciones sale siempre lo mismo,
    /// haya los hilos que haya.
    ///
    /// # Errors
    ///
    /// Si no hay ninguna copia, si no ven o no deciden nada, si no son todas de la misma tarea o si alguna no puede empezar.
    pub fn new(environments: Vec<E>, seed: u64) -> Result<Self, FleetError> {
        let first = environments.first().ok_or(FleetError::Empty)?;
        let (observation_size, action_size) = (first.observation_size(), first.action_size());
        if observation_size == 0 || action_size == 0 {
            return Err(FleetError::Idle);
        }
        for (index, environment) in environments.iter().enumerate() {
            let (observation, action) = (environment.observation_size(), environment.action_size());
            if (observation, action) != (observation_size, action_size) {
                return Err(FleetError::Uneven {
                    index,
                    observation,
                    action,
                });
            }
        }
        let slots: Vec<_> = environments
            .into_iter()
            .zip(0..)
            .map(|(environment, stream)| Slot {
                environment,
                random: Random::new(seed, stream),
                running: NEW,
                reward: 0.0,
                end: None,
                finished: None,
            })
            .collect();
        let numbers = slots.len() * observation_size;
        let mut fleet = Self {
            slots,
            observation_size,
            action_size,
            observations: vec![0.0; numbers],
            finals: vec![0.0; numbers],
        };
        let sights = fleet.observations.par_chunks_exact_mut(observation_size);
        let outcomes = fleet
            .slots
            .par_iter_mut()
            .zip(sights)
            .map(|(slot, sight)| slot.environment.reset(&mut slot.random, sight))
            .collect();
        first_error(outcomes)?;
        Ok(fleet)
    }

    /// Cuántas copias hay.
    #[must_use]
    pub fn size(&self) -> usize {
        self.slots.len()
    }

    #[must_use]
    pub const fn observation_size(&self) -> usize {
        self.observation_size
    }

    #[must_use]
    pub const fn action_size(&self) -> usize {
        self.action_size
    }

    /// Lo que ve ahora cada copia, una detrás de otra.
    #[must_use]
    pub fn observations(&self) -> &[f32] {
        &self.observations
    }

    /// Lo último que vio cada copia antes de volver a empezar. Solo vale para las que acaban de terminar.
    #[must_use]
    pub fn finals(&self) -> &[f32] {
        &self.finals
    }

    /// Lo que ganó cada copia en el último paso, y si con él acabó su episodio.
    pub fn outcomes(&self) -> impl Iterator<Item = (f32, Option<End>)> + '_ {
        self.slots.iter().map(|slot| (slot.reward, slot.end))
    }

    /// Los episodios que acabaron en el último paso.
    pub fn finished(&self) -> impl Iterator<Item = Episode> + '_ {
        self.slots.iter().filter_map(|slot| slot.finished)
    }

    /// Las copias, por orden.
    pub fn environments(&self) -> impl Iterator<Item = &E> {
        self.slots.iter().map(|slot| &slot.environment)
    }

    /// Avanza todas las copias un paso de control. Las que acaban, empiezan otro episodio.
    ///
    /// # Errors
    ///
    /// Si no hay una acción para cada copia, o si alguna falla: se da la primera. Después de un fallo de una
    /// copia, unas han avanzado y otras no, y no se debe seguir.
    pub fn step(&mut self, actions: &[f32]) -> Result<(), FleetError> {
        let expected = self.slots.len() * self.action_size;
        if actions.len() != expected {
            return Err(FleetError::WrongActions {
                expected,
                actual: actions.len(),
            });
        }
        let outcomes = self
            .slots
            .par_iter_mut()
            .zip(actions.par_chunks_exact(self.action_size))
            .zip(
                self.observations
                    .par_chunks_exact_mut(self.observation_size),
            )
            .zip(self.finals.par_chunks_exact_mut(self.observation_size))
            .map(|(((slot, action), sight), last)| slot.step(action, sight, last))
            .collect();
        first_error(outcomes)
    }
}

impl<E: Environment> Slot<E> {
    fn step(
        &mut self,
        action: &[f32],
        sight: &mut [f32],
        last: &mut [f32],
    ) -> Result<(), WorldError> {
        let outcome = self.environment.step(action, &mut self.random, sight)?;
        self.reward = outcome.reward;
        self.end = outcome.end;
        self.finished = None;
        self.running.reward += f64::from(outcome.reward);
        self.running.steps += 1;
        if outcome.end.is_some() {
            self.finished = Some(std::mem::replace(&mut self.running, NEW));
            last.copy_from_slice(sight);
            self.environment.reset(&mut self.random, sight)?;
        }
        Ok(())
    }
}

/// El de la copia con el número más bajo, para que el mensaje tampoco dependa de los hilos.
fn first_error(outcomes: Vec<Result<(), WorldError>>) -> Result<(), FleetError> {
    for (index, outcome) in outcomes.into_iter().enumerate() {
        outcome.map_err(|source| FleetError::Environment { index, source })?;
    }
    Ok(())
}
