use mn_model::Model;

use crate::{DynamicsError, MassMatrix};

/// La matriz de masas de un paso como `Lᵀ L`, con `L` triangular inferior.
///
/// Al revés que en Cholesky, los ceros de la matriz siguen siéndolo: dos ramas que no se notan entre sí
/// no se tocan. Sus coordenadas son las de [`MassMatrix`].
#[derive(Debug, Clone)]
pub(crate) struct Factor {
    size: usize,
    /// La coordenada que hay antes de cada una yendo hacia la base.
    previous: Vec<Option<usize>>,
    /// El eslabón que mueve cada una, para los errores.
    links: Vec<usize>,
    entries: Vec<f64>,
}

impl Factor {
    pub(crate) fn new(model: &Model, base_size: usize) -> Self {
        let mut previous: Vec<Option<usize>> = (0..base_size).map(|c| c.checked_sub(1)).collect();
        let mut links = vec![0; base_size];
        // La última coordenada que mueve a cada eslabón.
        let mut last = Vec::with_capacity(model.links().len());
        for (index, link) in model.links().iter().enumerate() {
            let Some(joint) = &link.joint else {
                last.push(base_size.checked_sub(1));
                continue;
            };
            let before = last[joint.parent.index()];
            if joint.coordinate.is_some() {
                // Las coordenadas van en el orden de los eslabones.
                last.push(Some(previous.len()));
                previous.push(before);
                links.push(index);
            } else {
                last.push(before);
            }
        }
        let size = previous.len();
        Self {
            size,
            previous,
            links,
            entries: vec![0.0; size * size],
        }
    }

    /// Descompone `matrix` con `extra` sumado a su diagonal.
    pub(crate) fn set(
        &mut self,
        matrix: &MassMatrix,
        extra: impl Fn(usize) -> f64,
        model: &Model,
    ) -> Result<(), DynamicsError> {
        for row in 0..self.size {
            self.row_mut(row).copy_from_slice(matrix.row(row));
            self.entries[row * self.size + row] += extra(row);
        }
        for k in (0..self.size).rev() {
            let pivot = self.at(k, k);
            if !pivot.is_finite() || pivot <= 0.0 {
                return Err(DynamicsError::Singular {
                    link: model.links()[self.links[k]].name.clone(),
                });
            }
            let root = pivot.sqrt();
            self.entries[k * self.size + k] = root;
            let mut ancestor = self.previous[k];
            while let Some(i) = ancestor {
                self.entries[k * self.size + i] /= root;
                ancestor = self.previous[i];
            }
            let mut ancestor = self.previous[k];
            while let Some(i) = ancestor {
                let scale = self.at(k, i);
                let mut column = Some(i);
                while let Some(j) = column {
                    self.entries[i * self.size + j] -= scale * self.at(k, j);
                    column = self.previous[j];
                }
                ancestor = self.previous[i];
            }
        }
        Ok(())
    }

    /// Cambia `x` por `L⁻ᵀ x`.
    pub(crate) fn solve_transposed(&self, x: &mut [f64]) {
        for i in (0..self.size).rev() {
            x[i] /= self.at(i, i);
            let value = x[i];
            let mut ancestor = self.previous[i];
            while let Some(j) = ancestor {
                x[j] -= self.at(i, j) * value;
                ancestor = self.previous[j];
            }
        }
    }

    /// Cambia `x` por `L⁻¹ x`.
    pub(crate) fn solve(&self, x: &mut [f64]) {
        for i in 0..self.size {
            let mut value = x[i];
            let mut ancestor = self.previous[i];
            while let Some(j) = ancestor {
                value -= self.at(i, j) * x[j];
                ancestor = self.previous[j];
            }
            x[i] = value / self.at(i, i);
        }
    }

    fn at(&self, row: usize, column: usize) -> f64 {
        self.entries[row * self.size + column]
    }

    fn row_mut(&mut self, row: usize) -> &mut [f64] {
        &mut self.entries[row * self.size..(row + 1) * self.size]
    }
}
