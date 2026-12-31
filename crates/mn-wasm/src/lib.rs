//! La puerta del navegador. Todo lo que hace está en [`Stage`], que se prueba sin él; aquí solo se
//! traduce (ADR 0013).

mod stage;

pub use stage::{ROBOTS, Stage, StageError, TIMESTEP};

use wasm_bindgen::prelude::{JsError, wasm_bindgen};

/// Los robots que se pueden sacar.
#[wasm_bindgen(js_name = robotNames)]
#[must_use]
pub fn robot_names() -> Vec<String> {
    ROBOTS.iter().map(|robot| robot.name.to_owned()).collect()
}

/// Un robot en un suelo.
#[wasm_bindgen]
pub struct Simulation(Stage);

#[wasm_bindgen]
impl Simulation {
    /// # Errors
    ///
    /// Si no hay ningún robot que se llame así.
    #[wasm_bindgen(constructor)]
    pub fn new(robot: &str) -> Result<Self, JsError> {
        Ok(Self(Stage::new(robot)?))
    }

    /// Cuatro números por forma: el tipo (0 esfera, 1 cápsula, 2 caja, 3 articulación) y sus medidas.
    #[must_use]
    pub fn shapes(&self) -> Vec<f32> {
        self.0.shapes()
    }

    /// Doce números por forma, en el mismo orden: las tres columnas de su giro y su posición.
    #[must_use]
    pub fn poses(&self) -> Vec<f32> {
        self.0.poses()
    }

    /// # Errors
    ///
    /// Si el robot deja de tener sentido. Se queda como estaba antes del paso que falla.
    pub fn step(&mut self, count: u32) -> Result<(), JsError> {
        Ok(self.0.step(count)?)
    }

    /// # Errors
    ///
    /// No debería: el robot ya aceptó las mismas órdenes al crearlo.
    pub fn reset(&mut self) -> Result<(), JsError> {
        Ok(self.0.reset()?)
    }

    /// # Errors
    ///
    /// No debería: el robot ya aceptó las mismas órdenes al crearlo.
    #[wasm_bindgen(js_name = setPowered)]
    pub fn set_powered(&mut self, powered: bool) -> Result<(), JsError> {
        Ok(self.0.set_powered(powered)?)
    }

    /// Segundos desde el principio.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn time(&self) -> f64 {
        self.0.time()
    }

    /// Segundos que dura un paso.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn timestep(&self) -> f64 {
        TIMESTEP
    }
}
