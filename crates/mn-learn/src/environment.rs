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

/// Lo peor que ha visto en un episodio quien vigila que el robot no haga trampas (ADR 0020).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Audit {
    /// Julios que han aparecido sin que los pusiera ningún motor.
    pub created_energy: f64,
    /// Julios que han puesto los motores.
    pub work: f64,
    /// Metros que se ha metido una forma en otra.
    pub overlap: f64,
    /// Lo que un motor se ha pasado de lo que puede dar a la velocidad que lleva.
    pub excess_effort: f64,
}

impl Audit {
    /// Lo peor de las dos, número a número. El trabajo se suma.
    #[must_use]
    pub fn worst(self, other: Self) -> Self {
        Self {
            created_energy: self.created_energy.max(other.created_energy),
            work: self.work + other.work,
            overlap: self.overlap.max(other.overlap),
            excess_effort: self.excess_effort.max(other.excess_effort),
        }
    }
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

    /// Pone o quita a quien vigila las trampas, para los próximos episodios. Hay tareas que no tienen.
    fn watch(&mut self, _on: bool) {}

    /// Lo que ha visto el vigilante en este episodio, si hay alguno.
    fn audit(&self) -> Option<Audit> {
        None
    }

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
