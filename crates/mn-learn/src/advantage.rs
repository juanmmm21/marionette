use crate::End;

/// Lo que pasó en un paso de una copia, y lo que se creía que valía.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Moment {
    pub reward: f32,
    /// Lo que se esperaba ganar desde donde se estaba.
    pub value: f32,
    pub end: Option<End>,
    /// Lo que se esperaba ganar desde el final. Solo cuenta si se acabó el tiempo.
    pub final_value: f32,
}

/// Cuánto mejor de lo esperado salió cada paso (GAE).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Advantages {
    /// Lo que vale algo dentro de un paso respecto a ahora.
    pub discount: f64,
    /// Cuánto se mira hacia delante antes de fiarse de lo que se esperaba.
    pub smoothing: f64,
}

impl Advantages {
    /// Las de los pasos seguidos de una copia. `next_value` es lo que se espera ganar después del último.
    #[must_use]
    pub fn of(&self, moments: &[Moment], next_value: f32) -> Vec<f32> {
        let mut advantages = vec![0.0; moments.len()];
        let mut next = f64::from(next_value);
        let mut later = 0.0;
        for (moment, advantage) in moments.iter().zip(&mut advantages).rev() {
            // Lo de después de un final es de otro episodio.
            let (ahead, carried) = match moment.end {
                None => (next, later),
                Some(End::TimeUp) => (f64::from(moment.final_value), 0.0),
                Some(End::Failed) => (0.0, 0.0),
            };
            let value = f64::from(moment.value);
            let surprise = f64::from(moment.reward) + self.discount * ahead - value;
            later = surprise + self.discount * self.smoothing * carried;
            *advantage = later as f32;
            next = value;
        }
        advantages
    }
}
