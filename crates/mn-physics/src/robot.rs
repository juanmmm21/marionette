use mn_math::{ForceVec, MotionVec, RigidInertia, Transform, UnitQuat, Vec3};
use mn_model::{Base, Drive, LinkId, Model};

use crate::factor::Factor;
use crate::joint::JointLaw;
use crate::{
    Acceleration, Command, Dynamics, DynamicsError, Efforts, Energy, FloatingBase, JointPhysics,
    Loads, MassMatrix, State, WorldError,
};

/// Un robot, o un objeto suelto, dentro de un [`World`](crate::World).
#[derive(Debug, Clone)]
pub struct Robot {
    pub(crate) dynamics: Dynamics,
    timestep: f64,
    /// Los que ha dado este robot desde que está o desde [`reset`](Self::reset).
    steps: u64,
    state: State,
    /// Aquí se prepara cada paso, para que uno que falla no deje el estado a medias.
    next: State,
    loads: Loads,
    efforts: Vec<f64>,
    pull: Option<Pull>,
    joints: Vec<JointState>,
    pub(crate) motion: Motion,
}

/// Un muelle con amortiguador que tira de un punto del robot, como una mano que lo agarra.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pull {
    pub link: LinkId,
    /// De dónde se agarra, en el marco del eslabón.
    pub point: Vec3,
    /// Adónde se lleva, en el mundo.
    pub target: Vec3,
    /// Newtons por metro.
    pub stiffness: f64,
    /// Newtons por metro y segundo.
    pub damping: f64,
    /// Lo más que tira el muelle, en newtons, por lejos que esté.
    pub limit: f64,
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

/// Lo que se va sabiendo del movimiento en un paso. Las coordenadas son las de [`MassMatrix`].
#[derive(Debug, Clone)]
pub(crate) struct Motion {
    still: Acceleration,
    bias: Efforts,
    matrix: MassMatrix,
    factor: Factor,
    /// La velocidad al final del paso si no hubiera leyes ni contactos. La lineal de una base suelta, en
    /// los ejes que tenía al principio.
    pub free: Vec<f64>,
    rows: Vec<JointRow>,
    pull: PullRows,
    /// `Σ impulso · effect` de todo lo que toca al robot: `L` por lo que le cambian la velocidad.
    pub pushed: Vec<f64>,
    /// Lo mismo con lo que solo mueve la posición.
    pub shifted: Vec<f64>,
}

/// Una articulación con algo que resolver.
#[derive(Debug, Clone)]
struct JointRow {
    law: Option<JointLaw>,
    /// `L⁻ᵀ` por la fila de la articulación: el producto de dos de estas es lo que una nota a la otra.
    effect: Vec<f64>,
    /// Lo que le suma a su velocidad un impulso de uno.
    response: f64,
    free: f64,
    impulse: f64,
    /// El que solo mueve la posición.
    shift: f64,
    motor_effort: f64,
}

/// El agarre, una fila por eje del mundo.
#[derive(Debug, Clone)]
struct PullRows {
    active: bool,
    effects: [Vec<f64>; 3],
    responses: [f64; 3],
    free: [f64; 3],
    impulse: [f64; 3],
    /// El impulso del muelle si el punto acabase el paso quieto.
    spring: [f64; 3],
    /// Lo que le quita cada metro por segundo que lleve al acabar.
    yielding: f64,
}

impl Robot {
    pub(crate) fn new(model: Model, timestep: f64) -> Self {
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
        Self {
            timestep,
            steps: 0,
            state: State::new(&model),
            next: State::new(&model),
            loads: Loads::new(&model, Vec3::ZERO),
            efforts: vec![0.0; joints.len()],
            pull: None,
            motion: Motion::new(&model),
            joints,
            dynamics: Dynamics::new(model),
        }
    }

    #[must_use]
    pub const fn model(&self) -> &Model {
        self.dynamics.model()
    }

    #[must_use]
    pub const fn state(&self) -> &State {
        &self.state
    }

    /// Dónde está un eslabón en el mundo, en la postura de ahora.
    ///
    /// # Panics
    ///
    /// Si `link` es de un robot con más eslabones que este.
    #[must_use]
    pub fn link_pose(&self, link: LinkId) -> Transform {
        let links = self.model().links();
        let mut pose = Transform::IDENTITY;
        let mut current = link.index();
        while let Some(joint) = &links[current].joint {
            pose = joint.pose(joint.coordinate.map_or(0.0, |c| self.state.positions[c])) * pose;
            current = joint.parent.index();
        }
        self.dynamics.base_pose(&self.state) * pose
    }

    /// Para colocar el robot a mano. Lo que no valga sale como error en el paso siguiente.
    pub const fn state_mut(&mut self) -> &mut State {
        &mut self.state
    }

    /// Fuerzas de fuera, una por eslabón, como en [`Loads::external`]. Siguen ahí hasta que se cambien.
    pub fn external_mut(&mut self) -> &mut [ForceVec] {
        &mut self.loads.external
    }

    /// Lo que algo ajeno al robot hace en cada articulación. Sigue ahí hasta que se cambie. Lo de sus
    /// motores se pide con [`command`](Self::command).
    pub fn efforts_mut(&mut self) -> &mut [f64] {
        &mut self.efforts
    }

    /// Cambia lo que pesa un eslabón, también con el robot en marcha.
    ///
    /// # Errors
    ///
    /// Si algo que se mueve se quedaría sin inercia. En ese caso no cambia nada.
    ///
    /// # Panics
    ///
    /// Si `link` es de un robot con más eslabones que este.
    pub fn set_inertia(&mut self, link: LinkId, inertia: RigidInertia) -> Result<(), WorldError> {
        self.dynamics.model_mut().set_inertia(link, inertia)?;
        Ok(())
    }

    /// Lo que frena y mueve a una articulación. Nada, si es fija.
    ///
    /// # Panics
    ///
    /// Si `link` es de un robot con más eslabones que este.
    #[must_use]
    pub fn joint(&self, link: LinkId) -> Option<JointPhysics> {
        let coordinate = self.model().links()[link.index()]
            .joint
            .as_ref()?
            .coordinate?;
        Some(self.joints[coordinate].physics)
    }

    /// Pone lo que frena y mueve a la articulación de `link`. Sus órdenes pendientes se pierden.
    ///
    /// # Errors
    ///
    /// Si esa articulación no se mueve o algún número no puede ser.
    pub fn set_joint(&mut self, link: LinkId, physics: JointPhysics) -> Result<(), WorldError> {
        let coordinate = self.coordinate(link)?;
        let joint = &mut self.joints[coordinate];
        physics.check(&joint.name)?;
        let delay = physics.motor.map_or(0.0, |motor| motor.delay);
        joint.physics = physics;
        joint.command = Command::Off;
        joint.on_the_way.clear();
        joint
            .on_the_way
            .resize((delay / self.timestep).round() as usize, Command::Off);
        Ok(())
    }

    /// Pone en cada articulación lo que dice un URDF.
    ///
    /// # Errors
    ///
    /// Si es de otro robot o algún número no puede ser.
    pub fn fit(&mut self, drives: &[Drive]) -> Result<(), WorldError> {
        for drive in drives {
            let link = self.model().find_joint(&drive.joint);
            let link = link.ok_or_else(|| WorldError::NotAMovingJoint(drive.joint.clone()))?;
            self.set_joint(link, drive.into())?;
        }
        Ok(())
    }

    /// Le pide algo al motor de `link`. Le llega con el retraso del motor y vale hasta la orden siguiente.
    ///
    /// # Errors
    ///
    /// Si esa articulación no se mueve o no tiene motor, o si la orden no es finita.
    pub fn command(&mut self, link: LinkId, command: Command) -> Result<(), WorldError> {
        let coordinate = self.coordinate(link)?;
        let joint = &mut self.joints[coordinate];
        if joint.physics.motor.is_none() {
            return Err(WorldError::NoMotor(joint.name.clone()));
        }
        if !command.is_finite() {
            return Err(WorldError::InvalidCommand(joint.name.clone()));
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

    /// Cantidad de movimiento, como en [`Dynamics::momentum`].
    ///
    /// # Errors
    ///
    /// Los de [`Dynamics::momentum`].
    pub fn momentum(&mut self) -> Result<ForceVec, DynamicsError> {
        self.dynamics.momentum(&self.state)
    }

    /// Agarra el robot, o lo suelta. Sigue agarrado hasta que se cambie.
    ///
    /// # Errors
    ///
    /// Si algún número no es finito, o es negativo donde no puede.
    pub fn set_pull(&mut self, pull: Option<Pull>) -> Result<(), WorldError> {
        if let Some(pull) = &pull {
            let sizes = [pull.stiffness, pull.damping, pull.limit];
            let possible = sizes.iter().all(|x| x.is_finite() && *x >= 0.0);
            if !possible || !pull.point.is_finite() || !pull.target.is_finite() {
                return Err(WorldError::InvalidPull);
            }
        }
        self.pull = pull;
        Ok(())
    }

    /// Vuelve al principio: quieto, con todo a cero, sin órdenes y sin fuerzas ni nadie que lo agarre. Los motores y el rozamiento
    /// siguen.
    pub fn reset(&mut self) {
        self.steps = 0;
        self.state.positions.fill(0.0);
        self.state.velocities.fill(0.0);
        if let Some(base) = &mut self.state.base {
            *base = FloatingBase::AT_REST;
        }
        self.loads.external.fill(ForceVec::ZERO);
        self.efforts.fill(0.0);
        self.pull = None;
        for joint in &mut self.joints {
            joint.command = Command::Off;
            joint.on_the_way.fill(Command::Off);
            joint.impulse = 0.0;
            joint.motor_effort = 0.0;
        }
    }

    /// Calcula cómo acabaría el paso sin leyes ni contactos, y prepara las leyes.
    pub(crate) fn prepare(&mut self, gravity: Vec3) -> Result<(), DynamicsError> {
        let dt = self.timestep;
        self.loads.gravity = gravity;
        self.dynamics
            .check_joints(&self.efforts, "efforts", "effort")?;
        // Lo que haría falta para no acelerar es justo lo que falta para no hacerlo.
        let motion = &mut self.motion;
        self.dynamics
            .inverse(&self.state, &self.loads, &motion.still, &mut motion.bias)?;
        self.dynamics.mass_matrix(&self.state, &mut motion.matrix)?;
        self.dynamics.place_in_world(&self.state);

        let base_size = motion.matrix.base_size();
        let joints = &self.joints;
        let extra = |c: usize| {
            c.checked_sub(base_size).map_or(0.0, |c| {
                let physics = &joints[c].physics;
                physics.reflected_inertia + dt * physics.damping
            })
        };
        motion
            .factor
            .set(&motion.matrix, extra, self.dynamics.model())?;

        for (free, bias) in motion.free.iter_mut().zip(entries(motion.bias.base)) {
            *free = -bias * dt;
        }
        for (c, joint) in joints.iter().enumerate() {
            let slowed = joint.physics.damping * self.state.velocities[c];
            motion.free[base_size + c] = (self.efforts[c] - motion.bias.joints[c] - slowed) * dt;
        }
        motion.factor.solve_transposed(&mut motion.free);
        motion.factor.solve(&mut motion.free);
        if let Some(base) = self.state.base {
            let MotionVec { angular, linear } = base.velocity;
            // En ejes que no giran. Sumar la aceleración espacial en los de la base haría que un cuerpo que
            // gira ganase velocidad en cada paso sin que nadie lo empuje.
            let start = ForceVec::new(angular, linear + angular.cross(linear) * dt);
            for (free, start) in motion.free.iter_mut().zip(entries(start)) {
                *free += start;
            }
        }
        for (c, velocity) in self.state.velocities.iter().enumerate() {
            motion.free[base_size + c] += velocity;
        }

        motion.pushed.fill(0.0);
        for (c, (joint, row)) in joints.iter().zip(&mut motion.rows).enumerate() {
            let command = if joint.on_the_way.is_empty() {
                joint.command
            } else {
                joint.on_the_way[slot(self.steps, &joint.on_the_way)]
            };
            let position = self.state.positions[c];
            let law = JointLaw::new(&joint.physics, command, joint.range, position, dt);
            row.motor_effort = 0.0;
            row.impulse = 0.0;
            row.law = (!law.is_idle()).then_some(law);
            if row.law.is_none() {
                continue;
            }
            row.effect.fill(0.0);
            row.effect[base_size + c] = 1.0;
            motion.factor.solve_transposed(&mut row.effect);
            row.response = dot(&row.effect, &row.effect);
            row.free = motion.free[base_size + c];
            row.impulse = joint.impulse;
            add_scaled(&mut motion.pushed, &row.effect, row.impulse);
        }
        self.prepare_pull();
        Ok(())
    }

    fn prepare_pull(&mut self) {
        let dt = self.timestep;
        let Motion {
            factor, free, pull, ..
        } = &mut self.motion;
        pull.active = false;
        let Some(asked) = self.pull else { return };
        let point = self
            .dynamics
            .placed(asked.link.index())
            .point_to_parent(asked.point);
        let distance = (asked.target - point).norm();
        // Pasado el límite, la fuerza ya no crece con la distancia: es la de un muelle más flojo.
        let stiffness = if asked.stiffness * distance > asked.limit {
            asked.limit / distance
        } else {
            asked.stiffness
        };
        let spring = (asked.target - point) * stiffness;
        pull.active = true;
        pull.yielding = dt * (asked.damping + dt * stiffness);
        pull.spring = [spring.x * dt, spring.y * dt, spring.z * dt];
        for (axis, direction) in [Vec3::X, Vec3::Y, Vec3::Z].into_iter().enumerate() {
            let effect = &mut pull.effects[axis];
            effect.fill(0.0);
            self.dynamics.add_push(
                asked.link.index(),
                ForceVec::at_point(direction, point),
                effect,
            );
            pull.free[axis] = dot(effect, free);
            factor.solve_transposed(effect);
            pull.responses[axis] = dot(effect, effect);
            pull.impulse[axis] = 0.0;
        }
    }

    /// Repasa las leyes una a una, cada una con lo que hacen las demás. Devuelve lo más que ha cambiado una
    /// velocidad.
    pub(crate) fn sweep(&mut self) -> f64 {
        let mut largest = 0.0f64;
        let Motion {
            rows, pull, pushed, ..
        } = &mut self.motion;
        if pull.active {
            largest = pull.sweep(pushed);
        }
        for row in rows {
            let Some(law) = &row.law else { continue };
            let now = row.free + dot(&row.effect, pushed);
            let without = now - row.response * row.impulse;
            let outcome = law.solve(without, row.response * self.timestep);
            let step = (outcome.velocity - now) / row.response;
            row.impulse += step;
            row.motor_effort = outcome.motor_effort;
            add_scaled(pushed, &row.effect, step);
            largest = largest.max((outcome.velocity - now).abs());
        }
        largest
    }

    /// Empieza a mirar las posiciones: por ahora, donde llevan las velocidades.
    pub(crate) fn start_shift(&mut self) {
        let Motion {
            rows,
            pushed,
            shifted,
            ..
        } = &mut self.motion;
        shifted.copy_from_slice(pushed);
        for row in rows {
            row.shift = 0.0;
        }
    }

    /// Como [`sweep`](Self::sweep), para que ninguna articulación se quede más allá de su tope.
    pub(crate) fn sweep_shift(&mut self) -> f64 {
        let mut largest = 0.0f64;
        let Motion { rows, shifted, .. } = &mut self.motion;
        for row in rows {
            let Some(law) = &row.law else { continue };
            let now = row.free + dot(&row.effect, shifted);
            let without = now - row.response * row.shift;
            let step = (law.within(without) - now) / row.response;
            row.shift += step;
            add_scaled(shifted, &row.effect, step);
            largest = largest.max((step * row.response).abs());
        }
        largest
    }

    /// Deja en `next` el estado al final del paso.
    pub(crate) fn finish(&mut self) -> Result<(), DynamicsError> {
        let dt = self.timestep;
        let motion = &mut self.motion;
        for change in [&mut motion.pushed, &mut motion.shifted] {
            motion.factor.solve(change);
            for (velocity, free) in change.iter_mut().zip(&motion.free) {
                *velocity += free;
            }
        }
        let (velocity, moving) = (&motion.pushed, &motion.shifted);
        let base_size = motion.matrix.base_size();
        self.next.base = self
            .state
            .base
            .map(|base| advance_base(base, motion_at(velocity), motion_at(moving), dt));
        for (c, joint) in self.joints.iter().enumerate() {
            self.next.velocities[c] = velocity[base_size + c];
            let position = self.state.positions[c] + moving[base_size + c] * dt;
            let (lower, upper) = joint.range;
            // Sin `clamp`, que se tragaría un NaN: lo caza la comprobación de abajo.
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

    /// Da por bueno lo que dejó [`finish`](Self::finish).
    pub(crate) fn commit(&mut self) {
        std::mem::swap(&mut self.state, &mut self.next);
        for (joint, row) in self.joints.iter_mut().zip(&self.motion.rows) {
            joint.impulse = row.impulse;
            joint.motor_effort = row.motor_effort;
            if !joint.on_the_way.is_empty() {
                let slot = slot(self.steps, &joint.on_the_way);
                joint.on_the_way[slot] = joint.command;
            }
        }
        self.steps += 1;
    }

    /// Si `link` no se puede mover haga lo que haga el robot.
    pub(crate) fn is_bolted(&self, link: usize) -> bool {
        matches!(self.model().base(), Base::Fixed(_)) && self.body_of(link) == 0
    }

    /// El primer eslabón, yendo hacia la base, de los que van fijos con `link`.
    pub(crate) fn body_of(&self, link: usize) -> usize {
        let links = self.model().links();
        let mut current = link;
        while let Some(joint) = &links[current].joint
            && joint.coordinate.is_none()
        {
            current = joint.parent.index();
        }
        current
    }

    /// Si `first` y `second` van fijos o los une una articulación.
    pub(crate) fn are_joined(&self, first: usize, second: usize) -> bool {
        let (first, second) = (self.body_of(first), self.body_of(second));
        let hangs_from = |body: usize| {
            let joint = self.model().links()[body].joint.as_ref();
            joint.map(|joint| self.body_of(joint.parent.index()))
        };
        first == second || hangs_from(first) == Some(second) || hangs_from(second) == Some(first)
    }

    pub(crate) fn placed(&self, link: usize) -> Transform {
        self.dynamics.placed(link)
    }

    fn coordinate(&self, link: LinkId) -> Result<usize, WorldError> {
        let link = &self.model().links()[link.index()];
        let joint = link.joint.as_ref();
        joint.and_then(|joint| joint.coordinate).ok_or_else(|| {
            let name = joint.map_or(&link.name, |joint| &joint.name);
            WorldError::NotAMovingJoint(name.clone())
        })
    }
}

impl PullRows {
    fn sweep(&mut self, pushed: &mut [f64]) -> f64 {
        let mut largest = 0.0f64;
        for axis in 0..3 {
            let (effect, response) = (&self.effects[axis], self.responses[axis]);
            let velocity = self.free[axis] + dot(effect, pushed);
            // El impulso tiene que ser el del muelle con la velocidad que él mismo deja.
            let missing = self.spring[axis] - self.yielding * velocity - self.impulse[axis];
            let step = missing / (1.0 + self.yielding * response);
            self.impulse[axis] += step;
            add_scaled(pushed, effect, step);
            largest = largest.max((step * response).abs());
        }
        largest
    }
}

impl Motion {
    fn new(model: &Model) -> Self {
        let matrix = MassMatrix::new(model);
        let size = matrix.size();
        let row = JointRow {
            law: None,
            effect: vec![0.0; size],
            response: 0.0,
            free: 0.0,
            impulse: 0.0,
            shift: 0.0,
            motor_effort: 0.0,
        };
        Self {
            still: Acceleration::new(model),
            bias: Efforts::new(model),
            factor: Factor::new(model, matrix.base_size()),
            matrix,
            free: vec![0.0; size],
            pull: PullRows {
                active: false,
                effects: [vec![0.0; size], vec![0.0; size], vec![0.0; size]],
                responses: [0.0; 3],
                free: [0.0; 3],
                impulse: [0.0; 3],
                spring: [0.0; 3],
                yielding: 0.0,
            },
            rows: vec![row; model.coordinate_count()],
            pushed: vec![0.0; size],
            shifted: vec![0.0; size],
        }
    }

    /// Cuántas coordenadas tiene el robot, con las de la base.
    pub(crate) fn size(&self) -> usize {
        self.free.len()
    }

    /// Cambia una fila por su efecto.
    pub(crate) fn weigh(&self, row: &mut [f64]) {
        self.factor.solve_transposed(row);
    }
}

fn slot(steps: u64, on_the_way: &[Command]) -> usize {
    // Cabe siempre: el resto es menor que una longitud.
    (steps % on_the_way.len() as u64) as usize
}

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

pub(crate) fn add_scaled(sum: &mut [f64], other: &[f64], factor: f64) {
    for (sum, other) in sum.iter_mut().zip(other) {
        *sum += other * factor;
    }
}

fn entries(v: ForceVec) -> [f64; 6] {
    let (a, l) = (v.angular, v.linear);
    [a.x, a.y, a.z, l.x, l.y, l.z]
}

/// Las seis primeras coordenadas, que son las de una base suelta.
fn motion_at(v: &[f64]) -> MotionVec {
    MotionVec::new(Vec3::new(v[0], v[1], v[2]), Vec3::new(v[3], v[4], v[5]))
}

/// Se queda con `velocity` y se mueve con `moving`. Las dos, en los ejes del principio del paso.
fn advance_base(
    base: FloatingBase,
    velocity: MotionVec,
    moving: MotionVec,
    dt: f64,
) -> FloatingBase {
    let turn = UnitQuat::from_rotation_vector(moving.angular * dt);
    let to_new_axes = turn.to_rotation();
    FloatingBase {
        orientation: base.orientation * turn,
        position: base.position + base.orientation.to_rotation() * moving.linear * dt,
        velocity: MotionVec::new(
            to_new_axes.inverse_mul(velocity.angular),
            to_new_axes.inverse_mul(velocity.linear),
        ),
    }
}
