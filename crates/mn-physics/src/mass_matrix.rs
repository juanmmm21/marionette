use mn_model::{Base, Model};

/// Matriz de masas. Si la base es libre, sus seis coordenadas van primero (giro y luego avance);
/// después, las articulaciones.
#[derive(Debug, Clone, PartialEq)]
pub struct MassMatrix {
    size: usize,
    base_size: usize,
    entries: Vec<f64>,
}

impl MassMatrix {
    #[must_use]
    pub fn new(model: &Model) -> Self {
        let base_size = match model.base() {
            Base::Fixed(_) => 0,
            Base::Floating => 6,
        };
        let size = base_size + model.coordinate_count();
        Self {
            size,
            base_size,
            entries: vec![0.0; size * size],
        }
    }

    #[must_use]
    pub const fn size(&self) -> usize {
        self.size
    }

    /// Cuántas coordenadas pone la base: seis o ninguna.
    #[must_use]
    pub const fn base_size(&self) -> usize {
        self.base_size
    }

    #[must_use]
    pub fn row(&self, row: usize) -> &[f64] {
        &self.entries[row * self.size..(row + 1) * self.size]
    }

    pub(crate) fn clear(&mut self) {
        self.entries.fill(0.0);
    }

    pub(crate) fn set(&mut self, row: usize, column: usize, value: f64) {
        self.entries[row * self.size + column] = value;
        self.entries[column * self.size + row] = value;
    }
}
