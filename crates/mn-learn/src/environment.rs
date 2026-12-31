use mn_physics::WorldError;

use crate::Random;

/// Por qué se acaba un episodio.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum End {
    /// Después de esto ya no viene nada bueno.
    Failed,
    /// Se ha cortado, pero el robot podría haber seguido.
    TimeUp,
}

/// Lo que sale de una acción.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Outcome {
    pub reward: f32,
    pub end: Option<End>,
}

/// Una copia de una tarea.
pub trait Environment: Send {
    /// Cuántos números ve la red.
    fn observation_size(&self) -> usize;

    /// Cuántos números decide la red. Van de −1 a 1; lo que se pase, se recorta.
    fn action_size(&self) -> usize;

    /// Pasos de control que dura como mucho un episodio.
    fn longest_episode(&self) -> u32;

    /// Si el episodio va como se quería. Se mira cuando acaba.
    fn solved(&self) -> bool;

    /// Empieza un episodio y escribe lo primero que se ve. No puede quedar nada de los anteriores: al reanudar un
    /// entrenamiento, las copias son nuevas (ADR 0018).
    ///
    /// # Errors
    ///
    /// Si la física no acepta la postura de partida.
    fn reset(&mut self, random: &mut Random, observation: &mut [f32]) -> Result<(), WorldError>;

    /// Hace `action` durante un paso de control y escribe lo que se ve después.
    ///
    /// # Errors
    ///
    /// Si la física falla.
    fn step(
        &mut self,
        action: &[f32],
        random: &mut Random,
        observation: &mut [f32],
    ) -> Result<Outcome, WorldError>;
}
