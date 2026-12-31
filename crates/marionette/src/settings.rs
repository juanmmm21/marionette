use mn_learn::Config;
use mn_learn::tasks::{CartPole, Hop, Pendulum, Reach, TaskError, Variety, Walk};
use serde::{Deserialize, Serialize};

/// Lo que se le enseña al robot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TaskName {
    Pendulum,
    CartPole,
    Reach,
    Hop,
    Walk,
}

/// Cualquiera de las tareas, ya hecha.
pub enum Task {
    Pendulum(Pendulum),
    CartPole(CartPole),
    Reach(Box<Reach>),
    Hop(Box<Hop>),
    Walk(Box<Walk>),
}

impl TaskName {
    /// La tarea, con robots `variety` veces más distintos entre sí que al entrenar.
    pub fn build(self, variety: f64) -> Result<Task, TaskError> {
        Ok(match self {
            Self::Pendulum => Task::Pendulum(Pendulum::new()?),
            Self::CartPole => Task::CartPole(CartPole::new()?),
            Self::Hop => Task::Hop(Box::new(Hop::new(Variety::USUAL.times(variety)?)?)),
            Self::Walk => Task::Walk(Box::new(Walk::new(Variety::USUAL.times(variety)?)?)),
            Self::Reach => Task::Reach(Box::new(Reach::new(Variety::USUAL.times(variety)?)?)),
        })
    }
}

/// Todo lo que decide cómo sale un entrenamiento.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub task: TaskName,
    /// Copias de la tarea que se prueban a la vez.
    pub copies: usize,
    pub iterations: u64,
    /// Cada cuántas vueltas se guarda. Cambia el resultado: al guardar, las copias vuelven a empezar.
    #[serde(default = "every_so_often")]
    pub save_every: u64,
    #[serde(default)]
    pub seed: u64,
    #[serde(default)]
    pub trainer: Config,
}

const fn every_so_often() -> u64 {
    20
}
