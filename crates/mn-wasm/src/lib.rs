//! La puerta del navegador. Todo lo que hace está en [`Stage`], que se prueba sin él; aquí solo se
//! traduce (ADR 0013).

mod stage;

pub use stage::{FRICTION, GRAVITY, Mind, ORDER, Stage, StageError, TASKS};

use mn_learn::tasks::{SECONDS_PER_ACTION, TIMESTEP};

use mn_math::Vec3;
use wasm_bindgen::prelude::{JsError, wasm_bindgen};

/// Lo que saben hacer los robots.
#[wasm_bindgen(js_name = taskNames)]
#[must_use]
pub fn task_names() -> Vec<String> {
    TASKS.map(str::to_owned).to_vec()
}

/// La gravedad con la que empieza todo, en metros por segundo al cuadrado.
#[wasm_bindgen(js_name = defaultGravity)]
#[must_use]
pub fn default_gravity() -> f64 {
    GRAVITY
}

/// El rozamiento del suelo con el que empieza todo.
#[wasm_bindgen(js_name = defaultFriction)]
#[must_use]
pub fn default_friction() -> f64 {
    FRICTION
}

/// Un robot haciendo lo suyo.
#[wasm_bindgen]
pub struct Simulation(Stage);

#[wasm_bindgen]
impl Simulation {
    /// # Errors
    ///
    /// Si no hay ninguna tarea que se llame así.
    #[wasm_bindgen(constructor)]
    pub fn new(task: &str) -> Result<Self, JsError> {
        Ok(Self(Stage::new(task)?))
    }

    /// Le da lo que ha aprendido, de menos a más.
    ///
    /// # Errors
    ///
    /// Si el fichero está mal o es de otra tarea.
    pub fn teach(&mut self, levels: &[u8]) -> Result<(), JsError> {
        Ok(self.0.teach(levels)?)
    }

    /// Tres números por nivel aprendido: los segundos que había practicado, los exámenes que aprobó y los
    /// que hizo.
    #[must_use]
    pub fn levels(&self) -> Vec<f64> {
        let numbers = |level: &mn_learn::Level| {
            // La red ve una vez cada acción, y todo lo que ha visto está contado.
            let practice = level.policy.sight.count() * SECONDS_PER_ACTION;
            [practice, level.solved.into(), level.exams.into()]
        };
        self.0.levels().iter().flat_map(numbers).collect()
    }

    /// Con lo que sabe: 0 es nada, que es moverse al azar, y luego cada nivel aprendido.
    ///
    /// # Errors
    ///
    /// Si no se le ha enseñado ese nivel.
    #[wasm_bindgen(js_name = setLevel)]
    pub fn set_level(&mut self, level: usize) -> Result<(), JsError> {
        let mind = level.checked_sub(1).map_or(Mind::Chance, Mind::Learned);
        Ok(self.0.set_mind(mind)?)
    }

    /// Le pide que avance, en metros por segundo, y que gire hacia su izquierda, en radianes por segundo.
    pub fn steer(&mut self, ahead: f64, turn: f64) {
        self.0.steer(ahead, turn);
    }

    /// Cinco números por forma: el tipo (0 esfera, 1 cápsula, 2 caja, 3 articulación), sus medidas y de qué
    /// hace (0 cuerpo, 1 articulación, 2 cosa suelta, 3 decorado, 4 lo que busca).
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

    /// Agarra una forma por un punto del mundo. Devuelve `false` si no la hay.
    ///
    /// # Errors
    ///
    /// Si el punto no es finito.
    pub fn grab(&mut self, piece: usize, x: f64, y: f64, z: f64) -> Result<bool, JsError> {
        Ok(self.0.grab(piece, Vec3::new(x, y, z))?)
    }

    /// Lleva la mano a otro punto del mundo.
    ///
    /// # Errors
    ///
    /// Si el punto no es finito.
    pub fn drag(&mut self, x: f64, y: f64, z: f64) -> Result<(), JsError> {
        Ok(self.0.drag(Vec3::new(x, y, z))?)
    }

    /// Suelta lo que haya agarrado.
    ///
    /// # Errors
    ///
    /// No debería: soltar siempre se puede.
    pub fn release(&mut self) -> Result<(), JsError> {
        Ok(self.0.release()?)
    }

    /// Dónde está ahora el punto agarrado: tres números, o ninguno.
    #[must_use]
    pub fn grabbed(&self) -> Vec<f32> {
        let point = self.0.grabbed();
        point.map_or_else(Vec::new, |p| vec![p.x as f32, p.y as f32, p.z as f32])
    }

    /// Da un empujón a una forma, en un punto y hacia una dirección. Devuelve `false` si no puede ser.
    pub fn shove(&mut self, piece: usize, point: &[f64], direction: &[f64]) -> bool {
        let (&[x, y, z], &[dx, dy, dz]) = (point, direction) else {
            return false;
        };
        self.0
            .shove(piece, Vec3::new(x, y, z), Vec3::new(dx, dy, dz))
    }

    /// Seis números por contacto que empuja: el punto y la fuerza, en pesos del robot en la Tierra.
    #[must_use]
    pub fn contacts(&self) -> Vec<f32> {
        self.0.contacts()
    }

    /// Metros por segundo al cuadrado, hacia abajo.
    ///
    /// # Errors
    ///
    /// Si no es un número finito.
    #[wasm_bindgen(js_name = setGravity)]
    pub fn set_gravity(&mut self, gravity: f64) -> Result<(), JsError> {
        Ok(self.0.set_gravity(gravity)?)
    }

    /// El rozamiento del suelo.
    ///
    /// # Errors
    ///
    /// Si es negativo o no es finito.
    #[wasm_bindgen(js_name = setFriction)]
    pub fn set_friction(&mut self, friction: f64) -> Result<(), JsError> {
        Ok(self.0.set_friction(friction)?)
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
