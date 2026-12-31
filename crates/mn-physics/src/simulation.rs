use mn_math::{ForceVec, MotionVec, UnitQuat, Vec3};
use mn_model::{LinkId, Model};

use crate::factor::Factor;
use crate::joint::JointLaw;
use crate::{
    Acceleration, Command, Dynamics, DynamicsError, Efforts, Energy, FloatingBase, JointPhysics,
    Loads, MassMatrix, SimulationError, State,
};

/// Cómo se resuelve cada paso.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Segundos.
    pub timestep: f64,
    /// Lo más que se repasan las articulaciones hasta que todas cumplen su ley a la vez.
    pub sweeps: usize,
    /// Se deja de repasar cuando ninguna velocidad cambia más que esto, en radianes o metros por
    /// segundo.
    pub tolerance: f64,
}

impl Settings {
    /// Lo de costumbre, con este paso.
    #[must_use]
    pub const fn new(timestep: f64) -> Self {
        Self {
            timestep,
            sweeps: 100,
            tolerance: 1e-10,
        }
    }
}

/// Un robot que avanza en el tiempo a pasos iguales, con Euler semiimplícito (ADR 0007).
#[derive(Debug, Clone)]
pub struct Simulation {
    dynamics: Dynamics,
    settings: Settings,
    steps: u64,
    state: State,
    /// Aquí se prepara cada paso, para que uno que falla no deje el estado a medias.
    next: State,
    joints: Vec<JointState>,
    solver: Solver,
}

/// Una articulación que se mueve.
#[derive(Debug, Clone)]
struct JointState {
    name: String,
    range: (f64, f64),
    physics: JointPhysics,
    command: Command,
    /// Las órdenes que van de camino. La que toca ahora está en `steps % len`.
    on_the_way: Vec<Command>,
    /// La del paso anterior, que se parece mucho a la de este.
    impulse: f64,
    motor_effort: f64,
}

/// Memoria para resolver un paso. Las coordenadas son las de [`MassMatrix`].
#[derive(Debug, Clone)]
struct Solver {
    still: Acceleration,
    bias: Efforts,
    matrix: MassMatrix,
    factor: Factor,
    /// Lo que cambia la velocidad en el paso.
    change: Vec<f64>,
    rows: Vec<Row>,
    /// `Σ impulso · effect` de todas las filas.
    pushed: Vec<f64>,
    residual: f64,
}

/// Una articulación con algo que resolver.
#[derive(Debug, Clone)]
struct Row {
    law: Option<JointLaw>,
    /// `L⁻ᵀ` por la fila de la articulación: el producto de dos de estas es lo que una nota a la otra.
    effect: Vec<f64>,
    /// Lo que le suma a su velocidad un impulso de uno.
    response: f64,
    /// Su velocidad al final del paso si nadie hiciera nada.
    free: f64,
    impulse: f64,
    motor_effort: f64,
}

impl Simulation {
    /// Empieza quieto y con todo a cero, sin motores ni rozamiento.
    ///
    /// # Errors
    ///
    /// Si el paso no es positivo y finito.
    pub fn new(model: Model, settings: Settings) -> Result<Self, SimulationError> {
        let timestep = settings.timestep;
        if !timestep.is_finite() || timestep <= 0.0 {
            return Err(SimulationError::InvalidTimestep(timestep));
        }
        let joints: Vec<JointState> = model
            .links()
            .iter()
            .filter_map(|link| link.joint.as_ref())
            .filter_map(|joint| {
                let limits = joint.kind.limits()?;
                Some(JointState {
                    name: joint.name.clone(),
                    range: (limits.lower, limits.upper),
                    physics: JointPhysics::default(),
                    command: Command::Off,
                    on_the_way: Vec::new(),
                    impulse: 0.0,
                    motor_effort: 0.0,
                })
            })
            .collect();
        Ok(Self {
            settings,
            steps: 0,
            state: State::new(&model),
            next: State::new(&model),
            solver: Solver::new(&model),
            joints,
            dynamics: Dynamics::new(model),
        })
    }

    #[must_use]
    pub const fn model(&self) -> &Model {
        self.dynamics.model()
    }

    #[must_use]
    pub const fn settings(&self) -> Settings {
        self.settings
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

    /// Pone lo que frena y mueve a la articulación de `link`. Sus órdenes pendientes se pierden.
    ///
    /// # Errors
    ///
    /// Si esa articulación no se mueve o algún número no puede ser.
    pub fn set_joint(
        &mut self,
        link: LinkId,
        physics: JointPhysics,
    ) -> Result<(), SimulationError> {
        let coordinate = self.coordinate(link)?;
        let joint = &mut self.joints[coordinate];
        physics.check(&joint.name)?;
        let delay = physics.motor.map_or(0.0, |motor| motor.delay);
        joint.physics = physics;
        joint.command = Command::Off;
        joint.on_the_way.clear();
        joint.on_the_way.resize(
            (delay / self.settings.timestep).round() as usize,
            Command::Off,
        );
        Ok(())
    }

    /// Le pide algo al motor de `link`. Le llega con el retraso del motor y vale hasta la orden siguiente.
    ///
    /// # Errors
    ///
    /// Si esa articulación no se mueve o no tiene motor, o si la orden no es finita.
    pub fn command(&mut self, link: LinkId, command: Command) -> Result<(), SimulationError> {
        let coordinate = self.coordinate(link)?;
        let joint = &mut self.joints[coordinate];
        if joint.physics.motor.is_none() {
            return Err(SimulationError::NoMotor(joint.name.clone()));
        }
        if !command.is_finite() {
            return Err(SimulationError::Step {
                step: self.steps,
                source: DynamicsError::NonFinite {
                    what: "command",
                    link: self.model().links()[link.index()].name.clone(),
                },
            });
        }
        joint.command = command;
        Ok(())
    }

    /// Lo que hizo en el último paso el motor de la articulación `coordinate`.
    ///
    /// # Panics
    ///
    /// Si no hay tantas.
    #[must_use]
    pub fn motor_effort(&self, coordinate: usize) -> f64 {
        self.joints[coordinate].motor_effort
    }

    /// Lo más que cambió una velocidad en el último repaso del último paso: si pasa de la tolerancia, no
    /// dio tiempo a que todas las articulaciones cumplieran su ley.
    #[must_use]
    pub const fn residual(&self) -> f64 {
        self.solver.residual
    }

    /// Energía del robot, con la de los rotores.
    ///
    /// # Errors
    ///
    /// Los de [`Dynamics::energy`].
    pub fn energy(&mut self, gravity: Vec3) -> Result<Energy, DynamicsError> {
        let mut energy = self.dynamics.energy(&self.state, gravity)?;
        for (joint, velocity) in self.joints.iter().zip(&self.state.velocities) {
            energy.kinetic += 0.5 * joint.physics.reflected_inertia * velocity * velocity;
        }
        Ok(energy)
    }

    /// Vuelve al principio: quieto, con todo a cero y sin órdenes. Los motores y el rozamiento siguen.
    pub fn reset(&mut self) {
        self.steps = 0;
        self.state.positions.fill(0.0);
        self.state.velocities.fill(0.0);
        if let Some(base) = &mut self.state.base {
            *base = FloatingBase::AT_REST;
        }
        self.solver.residual = 0.0;
        for joint in &mut self.joints {
            joint.command = Command::Off;
            joint.on_the_way.fill(Command::Off);
            joint.impulse = 0.0;
            joint.motor_effort = 0.0;
        }
    }

    /// Avanza un paso. `efforts` es lo que algo ajeno al robot hace en cada articulación; lo de sus
    /// motores se pide con [`command`](Self::command).
    ///
    /// # Errors
    ///
    /// Si algún dato es de otro robot o no es finito, si las masas son tan dispares que el redondeo se
    /// come la inercia, o si el robot acaba en un estado que no es finito. El robot se queda como estaba
    /// antes del paso.
    pub fn step(&mut self, loads: &Loads, efforts: &[f64]) -> Result<(), SimulationError> {
        self.prepare(loads, efforts)
            .map_err(|source| SimulationError::Step {
                step: self.steps,
                source,
            })?;

        std::mem::swap(&mut self.state, &mut self.next);
        for (joint, row) in self.joints.iter_mut().zip(&self.solver.rows) {
            joint.impulse = row.impulse;
            joint.motor_effort = row.motor_effort;
            if !joint.on_the_way.is_empty() {
                let slot = slot(self.steps, &joint.on_the_way);
                joint.on_the_way[slot] = joint.command;
            }
        }
        self.steps += 1;
        Ok(())
    }

    /// Deja el paso listo en `next` y en el solver, sin tocar nada más.
    fn prepare(&mut self, loads: &Loads, efforts: &[f64]) -> Result<(), DynamicsError> {
        let dt = self.settings.timestep;
        self.dynamics.check_joints(efforts, "efforts", "effort")?;
        for (c, (joint, row)) in self.joints.iter().zip(&mut self.solver.rows).enumerate() {
            let command = if joint.on_the_way.is_empty() {
                joint.command
            } else {
                joint.on_the_way[slot(self.steps, &joint.on_the_way)]
            };
            // De otro robot, `solve` lo rechaza después.
            let position = self.state.positions.get(c).copied().unwrap_or(0.0);
            let law = JointLaw::new(&joint.physics, command, joint.range, position, dt);
            row.law = (!law.is_idle()).then_some(law);
            row.impulse = joint.impulse;
        }
        self.solver.solve(
            &mut self.dynamics,
            &self.state,
            loads,
            efforts,
            &self.joints,
            self.settings,
        )?;

        let change = &self.solver.change;
        let base_size = change.len() - self.joints.len();
        self.next.base = self.state.base.map(|base| {
            let part =
                |first: usize| Vec3::new(change[first], change[first + 1], change[first + 2]);
            advance_base(base, MotionVec::new(part(0), part(3)), dt)
        });
        for (c, joint) in self.joints.iter().enumerate() {
            let velocity = self.state.velocities[c] + change[base_size + c];
            let (lower, upper) = joint.range;
            self.next.velocities[c] = velocity;
            // Un NaN pasa de largo, y lo caza la comprobación de abajo.
            let position = self.state.positions[c] + velocity * dt;
            self.next.positions[c] = if position < lower {
                lower
            } else if position > upper {
                upper
            } else {
                position
            };
        }
        self.dynamics.check_state(&self.next)
    }

    fn coordinate(&self, link: LinkId) -> Result<usize, SimulationError> {
        let link = &self.model().links()[link.index()];
        let joint = link.joint.as_ref();
        joint.and_then(|joint| joint.coordinate).ok_or_else(|| {
            let name = joint.map_or(&link.name, |joint| &joint.name);
            SimulationError::NotAMovingJoint(name.clone())
        })
    }
}

fn slot(steps: u64, on_the_way: &[Command]) -> usize {
    // Cabe siempre: el resto es menor que una longitud.
    (steps % on_the_way.len() as u64) as usize
}

impl Solver {
    fn new(model: &Model) -> Self {
        let matrix = MassMatrix::new(model);
        let size = matrix.size();
        let row = Row {
            law: None,
            effect: vec![0.0; size],
            response: 0.0,
            free: 0.0,
            impulse: 0.0,
            motor_effort: 0.0,
        };
        Self {
            still: Acceleration::new(model),
            bias: Efforts::new(model),
            factor: Factor::new(model, matrix.base_size()),
            matrix,
            change: vec![0.0; size],
            rows: vec![row; model.coordinate_count()],
            pushed: vec![0.0; size],
            residual: 0.0,
        }
    }

    /// Deja en `change` lo que cambia la velocidad. La de una base suelta es espacial, como en
    /// [`Acceleration`].
    fn solve(
        &mut self,
        dynamics: &mut Dynamics,
        state: &State,
        loads: &Loads,
        efforts: &[f64],
        joints: &[JointState],
        settings: Settings,
    ) -> Result<(), DynamicsError> {
        let dt = settings.timestep;
        // Lo que haría falta para no acelerar es justo lo que falta para no hacerlo.
        dynamics.inverse(state, loads, &self.still, &mut self.bias)?;
        dynamics.mass_matrix(state, &mut self.matrix)?;
        let base_size = self.matrix.base_size();
        let extra = |c: usize| {
            c.checked_sub(base_size).map_or(0.0, |c| {
                let JointPhysics {
                    reflected_inertia,
                    damping,
                    ..
                } = joints[c].physics;
                reflected_inertia + dt * damping
            })
        };
        self.factor.set(&self.matrix, extra, dynamics.model())?;

        if state.base.is_some() {
            let ForceVec { angular, linear } = self.bias.base;
            let base = [
                angular.x, angular.y, angular.z, linear.x, linear.y, linear.z,
            ];
            for (change, bias) in self.change.iter_mut().zip(base) {
                *change = -bias * dt;
            }
        }
        for (c, joint) in joints.iter().enumerate() {
            let slowed = joint.physics.damping * state.velocities[c];
            self.change[base_size + c] = (efforts[c] - self.bias.joints[c] - slowed) * dt;
        }
        self.factor.solve_transposed(&mut self.change);
        self.factor.solve(&mut self.change);

        self.pushed.fill(0.0);
        for (c, row) in self.rows.iter_mut().enumerate() {
            row.motor_effort = 0.0;
            if row.law.is_none() {
                row.impulse = 0.0;
                continue;
            }
            row.effect.fill(0.0);
            row.effect[base_size + c] = 1.0;
            self.factor.solve_transposed(&mut row.effect);
            row.response = dot(&row.effect, &row.effect);
            row.free = state.velocities[c] + self.change[base_size + c];
            add_scaled(&mut self.pushed, &row.effect, row.impulse);
        }
        self.settle(settings);

        self.factor.solve(&mut self.pushed);
        for (change, pushed) in self.change.iter_mut().zip(&self.pushed) {
            *change += pushed;
        }
        Ok(())
    }

    /// Repasa las leyes una a una, cada una con lo que hacen las demás, hasta que dejan de moverse.
    fn settle(&mut self, settings: Settings) {
        self.residual = 0.0;
        for _ in 0..settings.sweeps {
            self.residual = 0.0;
            for row in &mut self.rows {
                let Some(law) = &row.law else { continue };
                let now = row.free + dot(&row.effect, &self.pushed);
                let without = now - row.response * row.impulse;
                let outcome = law.solve(without, row.response * settings.timestep);
                let step = (outcome.velocity - now) / row.response;
                row.impulse += step;
                row.motor_effort = outcome.motor_effort;
                add_scaled(&mut self.pushed, &row.effect, step);
                self.residual = self.residual.max((outcome.velocity - now).abs());
            }
            if self.residual <= settings.tolerance {
                break;
            }
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn add_scaled(sum: &mut [f64], other: &[f64], factor: f64) {
    for (sum, other) in sum.iter_mut().zip(other) {
        *sum += other * factor;
    }
}

/// `change` es lo que cambia la velocidad espacial, en los ejes del principio del paso.
fn advance_base(base: FloatingBase, change: MotionVec, dt: f64) -> FloatingBase {
    let MotionVec { angular, linear } = base.velocity;
    // La velocidad lineal se suma en ejes que no giran. Sumar la espacial en los de la base haría que un
    // cuerpo que gira ganase velocidad en cada paso sin que nadie lo empuje.
    let linear = linear + change.linear + angular.cross(linear) * dt;
    let angular = angular + change.angular;
    let turn = UnitQuat::from_rotation_vector(angular * dt);
    FloatingBase {
        orientation: base.orientation * turn,
        position: base.position + base.orientation.to_rotation() * linear * dt,
        // En los ejes nuevos. La angular es el eje de este giro, así que no cambia.
        velocity: MotionVec::new(angular, turn.to_rotation().inverse_mul(linear)),
    }
}
