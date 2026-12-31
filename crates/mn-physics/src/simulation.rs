use mn_math::{MotionVec, UnitQuat};
use mn_model::Model;

use crate::{Acceleration, Dynamics, FloatingBase, Loads, SimulationError, State};

/// Un robot que avanza en el tiempo a pasos iguales, con Euler semiimplícito (ADR 0007).
#[derive(Debug, Clone)]
pub struct Simulation {
    dynamics: Dynamics,
    timestep: f64,
    steps: u64,
    state: State,
    /// Aquí se prepara cada paso, para que uno que falla no deje el estado a medias.
    next: State,
    acceleration: Acceleration,
}

impl Simulation {
    /// Empieza quieto y con todo a cero.
    ///
    /// # Errors
    ///
    /// Si `timestep`, en segundos, no es positivo y finito.
    pub fn new(model: Model, timestep: f64) -> Result<Self, SimulationError> {
        if !timestep.is_finite() || timestep <= 0.0 {
            return Err(SimulationError::InvalidTimestep(timestep));
        }
        Ok(Self {
            timestep,
            steps: 0,
            state: State::new(&model),
            next: State::new(&model),
            acceleration: Acceleration::new(&model),
            dynamics: Dynamics::new(model),
        })
    }

    #[must_use]
    pub const fn model(&self) -> &Model {
        self.dynamics.model()
    }

    #[must_use]
    pub const fn timestep(&self) -> f64 {
        self.timestep
    }

    /// Cuántos pasos se han dado.
    #[must_use]
    pub const fn steps(&self) -> u64 {
        self.steps
    }

    #[must_use]
    pub const fn state(&self) -> &State {
        &self.state
    }

    /// Para colocar el robot a mano. Lo que no valga sale como error en el paso siguiente.
    pub const fn state_mut(&mut self) -> &mut State {
        &mut self.state
    }

    /// Avanza un paso con las fuerzas y los esfuerzos constantes.
    ///
    /// # Errors
    ///
    /// Los de [`Dynamics::forward`], o si el robot acaba en un estado que no es finito. El robot se
    /// queda como estaba antes del paso.
    pub fn step(&mut self, loads: &Loads, efforts: &[f64]) -> Result<(), SimulationError> {
        let step = self.steps;
        let failed = |source| SimulationError::Step { step, source };
        self.dynamics
            .forward(&self.state, loads, efforts, &mut self.acceleration)
            .map_err(failed)?;

        let dt = self.timestep;
        self.next.base = self
            .state
            .base
            .map(|base| advance_base(base, self.acceleration.base, dt));
        for (c, &acceleration) in self.acceleration.joints.iter().enumerate() {
            let velocity = self.state.velocities[c] + acceleration * dt;
            self.next.velocities[c] = velocity;
            self.next.positions[c] = self.state.positions[c] + velocity * dt;
        }
        self.dynamics.check_state(&self.next).map_err(failed)?;

        std::mem::swap(&mut self.state, &mut self.next);
        self.steps += 1;
        Ok(())
    }
}

fn advance_base(base: FloatingBase, acceleration: MotionVec, dt: f64) -> FloatingBase {
    let MotionVec { angular, linear } = base.velocity;
    // La velocidad lineal se suma en ejes que no giran. Sumar la aceleración espacial en los de la base
    // haría que un cuerpo que gira ganase velocidad en cada paso sin que nadie lo empuje.
    let straight = acceleration.linear + angular.cross(linear);
    let angular = angular + acceleration.angular * dt;
    let linear = linear + straight * dt;
    let turn = UnitQuat::from_rotation_vector(angular * dt);
    FloatingBase {
        orientation: base.orientation * turn,
        position: base.position + base.orientation.to_rotation() * linear * dt,
        // En los ejes nuevos. La angular es el eje de este giro, así que no cambia.
        velocity: MotionVec::new(angular, turn.to_rotation().inverse_mul(linear)),
    }
}
