use mn_math::{ArticulatedInertia, ForceVec, MotionVec, RigidInertia, Transform, Vec3};
use mn_model::{Base, Link, Model};

use crate::{Acceleration, DynamicsError, Efforts, Energy, Loads, MassMatrix, State};

/// Un robot con la memoria que necesitan sus cuentas, reservada una sola vez.
#[derive(Debug, Clone)]
pub struct Dynamics {
    model: Model,
    bodies: Vec<Body>,
}

/// Lo que se va sabiendo de un eslabón, en su marco. Cada algoritmo usa solo una parte.
#[derive(Debug, Clone, Copy)]
struct Body {
    /// En su padre. En la base no se usa.
    pose: Transform,
    /// Su pose en el mundo.
    placed: Transform,
    velocity: MotionVec,
    /// Lo que se acelera por ir montado en un padre que gira, aunque su articulación vaya constante.
    drift: MotionVec,
    acceleration: MotionVec,
    /// La que hace falta para moverlo a él y a lo que lleva detrás. En `forward`, sin contar lo que
    /// aún no se sabe de su aceleración.
    force: ForceVec,
    articulated: ArticulatedInertia,
    composite: RigidInertia,
    release: Release,
}

/// Cómo cede una articulación, según `forward`.
#[derive(Debug, Clone, Copy)]
struct Release {
    /// Fuerza que acelera el eje a uno por segundo al cuadrado.
    force: ForceVec,
    /// Lo que esa fuerza empuja en el eje.
    pivot: f64,
    /// Lo que queda del esfuerzo tras vencer lo que ya empuja.
    effort: f64,
}

impl Dynamics {
    #[must_use]
    pub fn new(model: Model) -> Self {
        let body = Body {
            pose: Transform::IDENTITY,
            placed: Transform::IDENTITY,
            velocity: MotionVec::ZERO,
            drift: MotionVec::ZERO,
            acceleration: MotionVec::ZERO,
            force: ForceVec::ZERO,
            articulated: RigidInertia::ZERO.into(),
            composite: RigidInertia::ZERO,
            release: Release {
                force: ForceVec::ZERO,
                pivot: 1.0,
                effort: 0.0,
            },
        };
        Self {
            bodies: vec![body; model.links().len()],
            model,
        }
    }

    #[must_use]
    pub const fn model(&self) -> &Model {
        &self.model
    }

    pub(crate) const fn model_mut(&mut self) -> &mut Model {
        &mut self.model
    }

    /// Cómo acelera el robot si sus articulaciones hacen `efforts`, un número por coordenada.
    ///
    /// # Errors
    ///
    /// Si algún dato es de otro robot, no es finito o lleva a un resultado que no lo es, o si las masas
    /// son tan dispares que el redondeo se come la inercia. Tras un error, `result` no vale.
    pub fn forward(
        &mut self,
        state: &State,
        loads: &Loads,
        efforts: &[f64],
        result: &mut Acceleration,
    ) -> Result<(), DynamicsError> {
        self.check_state(state)?;
        self.check_loads(loads)?;
        self.check_joints(efforts, "efforts", "effort")?;
        self.check_size(result.joints.len(), "accelerations")?;
        self.place(state);
        self.spread_velocities(state);

        let links = self.model.links();
        for ((body, link), &external) in self.bodies.iter_mut().zip(links).zip(&loads.external) {
            body.articulated = link.inertia.into();
            body.force = body.velocity.cross_force(link.inertia * body.velocity) - external;
            check(body.force.is_finite(), "force", link)?;
        }

        for (index, link) in links.iter().enumerate().rev() {
            let Some(joint) = &link.joint else { continue };
            let body = &mut self.bodies[index];
            let (mut inertia, mut force) = (body.articulated, body.force);
            if let Some(coordinate) = joint.coordinate {
                let axis = joint.kind.motion();
                let release_force = inertia * axis;
                let pivot = axis.dot(release_force);
                check(pivot.is_finite(), "inertia", link)?;
                if pivot <= 0.0 {
                    return Err(singular(link));
                }
                let effort = efforts[coordinate] - axis.dot(force);
                body.release = Release {
                    force: release_force,
                    pivot,
                    effort,
                };
                inertia = inertia.released(release_force, pivot);
                force += inertia * body.drift + release_force * (effort / pivot);
            }
            let pose = body.pose;
            let parent = &mut self.bodies[joint.parent.index()];
            parent.articulated += inertia.to_parent(pose);
            parent.force += pose.force_to_parent(force);
        }

        let gravity = MotionVec::new(Vec3::ZERO, self.gravity_in_base(state, loads));
        for (index, link) in links.iter().enumerate() {
            let body = self.bodies[index];
            let acceleration = if let Some(joint) = &link.joint {
                let carried = body
                    .pose
                    .motion_to_child(self.bodies[joint.parent.index()].acceleration)
                    + body.drift;
                match joint.coordinate {
                    None => carried,
                    Some(coordinate) => {
                        let Release {
                            force,
                            pivot,
                            effort,
                        } = body.release;
                        let own = (effort - carried.dot(force)) / pivot;
                        check(own.is_finite(), "acceleration", link)?;
                        result.joints[coordinate] = own;
                        carried + joint.kind.motion() * own
                    }
                }
            } else if state.base.is_some() {
                let pushed = body
                    .articulated
                    .solve(-body.force)
                    .ok_or_else(|| singular(link))?;
                result.base = pushed + gravity;
                pushed
            } else {
                result.base = MotionVec::ZERO;
                -gravity
            };
            check(acceleration.is_finite(), "acceleration", link)?;
            self.bodies[index].acceleration = acceleration;
        }
        Ok(())
    }

    /// Qué hay que hacer para que el robot acelere así. En una base fija, `acceleration.base` es la de
    /// aquello a lo que está atornillada: cero, si es el suelo.
    ///
    /// # Errors
    ///
    /// Si algún dato es de otro robot, no es finito o lleva a un resultado que no lo es. Tras un error,
    /// `result` no vale.
    pub fn inverse(
        &mut self,
        state: &State,
        loads: &Loads,
        acceleration: &Acceleration,
        result: &mut Efforts,
    ) -> Result<(), DynamicsError> {
        self.check_state(state)?;
        self.check_loads(loads)?;
        self.check_joints(&acceleration.joints, "accelerations", "acceleration")?;
        let links = self.model.links();
        check(acceleration.base.is_finite(), "acceleration", &links[0])?;
        self.check_size(result.joints.len(), "efforts")?;
        self.place(state);
        self.spread_velocities(state);

        let gravity = MotionVec::new(Vec3::ZERO, self.gravity_in_base(state, loads));
        let links = self.model.links();
        for (index, link) in links.iter().enumerate() {
            let body = self.bodies[index];
            let total = match &link.joint {
                None => acceleration.base - gravity,
                Some(joint) => {
                    let own = joint.coordinate.map_or(0.0, |c| acceleration.joints[c]);
                    body.pose
                        .motion_to_child(self.bodies[joint.parent.index()].acceleration)
                        + body.drift
                        + joint.kind.motion() * own
                }
            };
            let body = &mut self.bodies[index];
            body.acceleration = total;
            body.force = link.inertia * total
                + body.velocity.cross_force(link.inertia * body.velocity)
                - loads.external[index];
        }

        for (index, link) in links.iter().enumerate().rev() {
            let Body { pose, force, .. } = self.bodies[index];
            check(force.is_finite(), "force", link)?;
            let Some(joint) = &link.joint else {
                result.base = force;
                continue;
            };
            if let Some(coordinate) = joint.coordinate {
                result.joints[coordinate] = joint.kind.motion().dot(force);
            }
            self.bodies[joint.parent.index()].force += pose.force_to_parent(force);
        }
        Ok(())
    }

    /// La matriz que da la energía cinética, `½ vᵀ H v`, en la postura de `state`.
    ///
    /// # Errors
    ///
    /// Si algún dato es de otro robot, no es finito o lleva a un resultado que no lo es. Tras un error,
    /// `result` no vale.
    pub fn mass_matrix(
        &mut self,
        state: &State,
        result: &mut MassMatrix,
    ) -> Result<(), DynamicsError> {
        self.check_state(state)?;
        let base_size = if state.base.is_some() { 6 } else { 0 };
        if (result.base_size(), result.size())
            != (base_size, base_size + self.model.coordinate_count())
        {
            return Err(DynamicsError::Mismatch {
                what: "sizes of the mass matrix",
            });
        }
        self.place(state);
        // Dos articulaciones en ramas distintas no se notan: su casilla es cero y nadie la escribe.
        result.clear();

        let links = self.model.links();
        for (body, link) in self.bodies.iter_mut().zip(links) {
            body.composite = link.inertia;
        }
        for (index, link) in links.iter().enumerate().rev() {
            let Body {
                pose, composite, ..
            } = self.bodies[index];
            let Some(joint) = &link.joint else {
                if base_size > 0 {
                    let rows = ArticulatedInertia::from(composite).to_rows();
                    for (row, entries) in rows.iter().enumerate() {
                        check(entries.iter().all(|x| x.is_finite()), "inertia", link)?;
                        for (column, &entry) in entries.iter().enumerate().take(row + 1) {
                            result.set(row, column, entry);
                        }
                    }
                }
                continue;
            };
            self.bodies[joint.parent.index()].composite += pose.inertia_to_parent(composite);

            let Some(coordinate) = joint.coordinate else {
                continue;
            };
            let column = base_size + coordinate;
            // La fuerza que mueve solo esta articulación, vista desde cada antepasado.
            let mut force = composite * joint.kind.motion();
            result.set(column, column, joint.kind.motion().dot(force));
            let mut current = index;
            while let Some(joint) = &links[current].joint {
                force = self.bodies[current].pose.force_to_parent(force);
                current = joint.parent.index();
                if let Some(ancestor) = &links[current].joint
                    && let Some(coordinate) = ancestor.coordinate
                {
                    let entry = ancestor.kind.motion().dot(force);
                    result.set(base_size + coordinate, column, entry);
                }
            }
            // Un número que se desborda por el camino llega hasta aquí.
            check(force.is_finite(), "inertia", link)?;
            if base_size > 0 {
                let ForceVec { angular, linear } = force;
                let entries = [
                    angular.x, angular.y, angular.z, linear.x, linear.y, linear.z,
                ];
                for (row, entry) in entries.into_iter().enumerate() {
                    result.set(row, column, entry);
                }
            }
        }
        Ok(())
    }

    /// Energía del robot. La potencial es cero con las masas a la altura del origen del mundo.
    ///
    /// # Errors
    ///
    /// Si algún dato es de otro robot, no es finito o lleva a un resultado que no lo es.
    pub fn energy(&mut self, state: &State, gravity: Vec3) -> Result<Energy, DynamicsError> {
        self.check_state(state)?;
        check(gravity.is_finite(), "gravity", &self.model.links()[0])?;
        self.place(state);
        self.place_in_world(state);
        self.spread_velocities(state);
        let mut total = Energy {
            kinetic: 0.0,
            potential: 0.0,
        };
        for (body, link) in self.bodies.iter().zip(self.model.links()) {
            let Transform {
                rotation,
                translation,
            } = body.placed;
            let first_moment =
                rotation * link.inertia.first_moment() + translation * link.inertia.mass();
            total.kinetic += link.inertia.kinetic_energy(body.velocity);
            total.potential -= gravity.dot(first_moment);
            check(total.total().is_finite(), "energy", link)?;
        }
        Ok(total)
    }

    /// Cantidad de movimiento de todo el robot, en los ejes del mundo y con el momento angular respecto
    /// a su origen.
    ///
    /// # Errors
    ///
    /// Si algún dato es de otro robot, no es finito o lleva a un resultado que no lo es.
    pub fn momentum(&mut self, state: &State) -> Result<ForceVec, DynamicsError> {
        self.check_state(state)?;
        self.place(state);
        self.place_in_world(state);
        self.spread_velocities(state);
        let mut total = ForceVec::ZERO;
        for (body, link) in self.bodies.iter().zip(self.model.links()) {
            total += body.placed.force_to_parent(link.inertia * body.velocity);
            check(total.is_finite(), "momentum", link)?;
        }
        Ok(total)
    }

    /// Suma a `row` lo que hace en cada coordenada una fuerza sobre un eslabón, escrita en los ejes del
    /// mundo y con el momento respecto a su origen. Las poses en el mundo ya tienen que estar puestas.
    pub(crate) fn add_push(&self, link: usize, force: ForceVec, row: &mut [f64]) {
        let links = self.model.links();
        let base_size = row.len() - self.model.coordinate_count();
        let mut force = self.bodies[link].placed.force_to_child(force);
        let mut current = link;
        while let Some(joint) = &links[current].joint {
            if let Some(coordinate) = joint.coordinate {
                row[base_size + coordinate] += joint.kind.motion().dot(force);
            }
            force = self.bodies[current].pose.force_to_parent(force);
            current = joint.parent.index();
        }
        let ForceVec { angular, linear } = force;
        let entries = [
            angular.x, angular.y, angular.z, linear.x, linear.y, linear.z,
        ];
        // Una base fija no tiene coordenadas.
        for (entry, value) in row[..base_size].iter_mut().zip(entries) {
            *entry += value;
        }
    }

    /// Pose de un eslabón en el mundo, la última que se calculó.
    pub(crate) fn placed(&self, link: usize) -> Transform {
        self.bodies[link].placed
    }

    /// Velocidad de un eslabón en su marco, la última que se calculó.
    pub(crate) fn velocity(&self, link: usize) -> MotionVec {
        self.bodies[link].velocity
    }

    fn place(&mut self, state: &State) {
        for (body, link) in self.bodies.iter_mut().zip(self.model.links()) {
            if let Some(joint) = &link.joint {
                body.pose = joint.pose(joint.coordinate.map_or(0.0, |c| state.positions[c]));
            }
        }
    }

    /// Las poses en el padre ya tienen que estar puestas.
    pub(crate) fn place_in_world(&mut self, state: &State) {
        for (index, link) in self.model.links().iter().enumerate() {
            self.bodies[index].placed = match &link.joint {
                Some(joint) => self.bodies[joint.parent.index()].placed * self.bodies[index].pose,
                None => self.base_pose(state),
            };
        }
    }

    /// Las poses ya tienen que estar puestas.
    fn spread_velocities(&mut self, state: &State) {
        for (index, link) in self.model.links().iter().enumerate() {
            let (velocity, drift) = match &link.joint {
                None => (
                    state.base.map_or(MotionVec::ZERO, |base| base.velocity),
                    MotionVec::ZERO,
                ),
                Some(joint) => {
                    let speed = joint.coordinate.map_or(0.0, |c| state.velocities[c]);
                    let own = joint.kind.motion() * speed;
                    let carried = self.bodies[index]
                        .pose
                        .motion_to_child(self.bodies[joint.parent.index()].velocity);
                    (carried + own, carried.cross_motion(own))
                }
            };
            self.bodies[index].velocity = velocity;
            self.bodies[index].drift = drift;
        }
    }

    fn gravity_in_base(&self, state: &State, loads: &Loads) -> Vec3 {
        self.base_pose(state).rotation.inverse_mul(loads.gravity)
    }

    pub(crate) fn base_pose(&self, state: &State) -> Transform {
        match (state.base, self.model.base()) {
            (Some(base), _) => base.pose(),
            (None, Base::Fixed(pose)) => pose,
            // `check_state` no deja llegar aquí.
            (None, Base::Floating) => Transform::IDENTITY,
        }
    }

    pub(crate) fn check_state(&self, state: &State) -> Result<(), DynamicsError> {
        if state.base.is_some() != (self.model.base() == Base::Floating) {
            return Err(DynamicsError::Mismatch {
                what: "coordinates of the base",
            });
        }
        if let Some(base) = state.base {
            let link = &self.model.links()[0];
            check(base.pose().is_finite(), "position", link)?;
            check(base.velocity.is_finite(), "velocity", link)?;
        }
        self.check_joints(&state.positions, "positions", "position")?;
        self.check_joints(&state.velocities, "velocities", "velocity")
    }

    fn check_loads(&self, loads: &Loads) -> Result<(), DynamicsError> {
        let links = self.model.links();
        if loads.external.len() != links.len() {
            return Err(DynamicsError::Mismatch {
                what: "external forces",
            });
        }
        check(loads.gravity.is_finite(), "gravity", &links[0])?;
        for (link, force) in links.iter().zip(&loads.external) {
            check(force.is_finite(), "external force", link)?;
        }
        Ok(())
    }

    pub(crate) fn check_joints(
        &self,
        values: &[f64],
        plural: &'static str,
        singular: &'static str,
    ) -> Result<(), DynamicsError> {
        self.check_size(values.len(), plural)?;
        for link in self.model.links() {
            if let Some(coordinate) = link.joint.as_ref().and_then(|joint| joint.coordinate) {
                check(values[coordinate].is_finite(), singular, link)?;
            }
        }
        Ok(())
    }

    fn check_size(&self, size: usize, what: &'static str) -> Result<(), DynamicsError> {
        if size == self.model.coordinate_count() {
            Ok(())
        } else {
            Err(DynamicsError::Mismatch { what })
        }
    }
}

fn check(finite: bool, what: &'static str, link: &Link) -> Result<(), DynamicsError> {
    if finite {
        Ok(())
    } else {
        Err(DynamicsError::NonFinite {
            what,
            link: link.name.clone(),
        })
    }
}

fn singular(link: &Link) -> DynamicsError {
    DynamicsError::Singular {
        link: link.name.clone(),
    }
}
