use mn_math::Vec3;
use mn_physics::WorldError;

use super::actor::Actor;
use crate::{Environment, Outcome, Random};

/// Segundos que dura un paso de física en las tareas de los robots.
pub const TIMESTEP: f64 = 0.002;
/// Los que pasan entre una acción y la siguiente.
pub const STEPS_PER_ACTION: u32 = 10;
/// Cincuenta acciones por segundo.
pub const SECONDS_PER_ACTION: f64 = TIMESTEP * STEPS_PER_ACTION as f64;

/// Una tarea que se puede enseñar: se para entre dos pasos de física, no se acaba nunca y hace caso a quien
/// mira (ADR 0023).
pub trait Exhibit: Environment {
    fn actor(&self) -> &Actor;

    fn actor_mut(&mut self) -> &mut Actor;

    /// La primera parte de un paso de control: lo que pide la red. Después vienen los pasos de física.
    fn begin(&mut self, action: &[f32]);

    /// La última: qué se ha ganado y qué se ve ahora.
    fn finish(&mut self, random: &mut Random, observation: &mut [f32]) -> Outcome;

    /// Lo que ve ahora la red. Hace falta si algo ha cambiado desde fuera.
    fn see(&self, observation: &mut [f32]);

    /// Olvida el tiempo que lleva, y con él los sobresaltos del entrenamiento: así el episodio no se acaba.
    fn linger(&mut self);

    /// Otra cosa que hacer, sin tocar al robot. No todas las tareas la tienen.
    ///
    /// # Errors
    ///
    /// Si la física no acepta lo nuevo.
    fn another(&mut self, _random: &mut Random) -> Result<(), WorldError> {
        Ok(())
    }

    /// Le pide que avance, en metros por segundo, y que gire hacia su izquierda, en radianes por segundo. Se
    /// queda en lo más parecido que haya aprendido.
    fn steer(&mut self, _ahead: f64, _turn: f64) {}

    /// Dónde está lo que busca, si es un punto.
    fn target(&self) -> Option<Vec3> {
        None
    }

    /// Le pone en otro sitio lo que busca. Solo cuenta si [`Self::target`] da alguno.
    fn set_target(&mut self, _target: Vec3) {}
}

/// Un paso de control entero.
pub(super) fn play<E: Exhibit>(
    task: &mut E,
    action: &[f32],
    random: &mut Random,
    observation: &mut [f32],
) -> Result<Outcome, WorldError> {
    task.begin(action);
    task.actor_mut().advance(STEPS_PER_ACTION)?;
    Ok(task.finish(random, observation))
}
