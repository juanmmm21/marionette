use mn_math::{RigidInertia, Vec3};
use mn_model::{Base, LinkId, Model, Plane, UrdfOptions, read_urdf};
use mn_physics::{Command, JointPhysics, Motor, Robot, RobotId, Settings, World, WorldError};

use super::{GRAVITY, TaskError};
use crate::Random;

/// El del suelo y el de los eslabones que no digan otra cosa.
const FRICTION: f64 = 0.8;

/// Un robot de `robots/` en su mundo, con sus motores y lo que pone su fichero.
#[derive(Debug, Clone)]
pub(super) struct Actor {
    pub world: World,
    robot: RobotId,
    pub motors: Vec<Muscle>,
    /// Las masas del fichero, por eslabón.
    inertias: Vec<(LinkId, RigidInertia)>,
}

/// Un motor y lo que se le está pidiendo.
#[derive(Debug, Clone)]
pub(super) struct Muscle {
    pub link: LinkId,
    pub coordinate: usize,
    pub range: (f64, f64),
    pub target: f64,
    /// Como viene en el fichero.
    physics: JointPhysics,
    motor: Motor,
}

/// Cuánto puede apartarse un robot de su fichero, en partes de uno.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Variety {
    pub mass: f64,
    /// La fuerza de los motores.
    pub strength: f64,
    /// La rigidez de sus lazos, y con ella su freno.
    pub stiffness: f64,
    /// El rozamiento seco.
    pub friction: f64,
    /// Kilos de más, como mucho, en lo que lleve el robot.
    pub load: f64,
}

impl Variety {
    /// Lo mismo, tantas veces más variado.
    ///
    /// # Errors
    ///
    /// Si algún robot pudiera quedarse sin masa, sin fuerza o sin algo que no puede faltarle.
    pub fn times(self, factor: f64) -> Result<Self, TaskError> {
        let varied = Self {
            mass: self.mass * factor,
            strength: self.strength * factor,
            stiffness: self.stiffness * factor,
            friction: self.friction * factor,
            load: self.load * factor,
        };
        let parts = [
            varied.mass,
            varied.strength,
            varied.stiffness,
            varied.friction,
        ];
        let possible = parts.iter().all(|part| (0.0..1.0).contains(part));
        if possible && varied.load.is_finite() && varied.load >= 0.0 {
            Ok(varied)
        } else {
            Err(TaskError::TooVaried(factor))
        }
    }

    /// Con la que se entrena.
    pub const USUAL: Self = Self {
        mass: 0.2,
        strength: 0.2,
        stiffness: 0.15,
        friction: 0.5,
        load: 0.15,
    };
    /// Todos iguales a su fichero.
    pub const NONE: Self = Self {
        mass: 0.0,
        strength: 0.0,
        stiffness: 0.0,
        friction: 0.0,
        load: 0.0,
    };
}

impl Actor {
    /// Monta un robot sobre un suelo.
    pub fn new(urdf: &str, base: Base, timestep: f64) -> Result<Self, TaskError> {
        let urdf = read_urdf(
            urdf,
            UrdfOptions {
                base,
                friction: FRICTION,
            },
        )?;
        let mut world = World::new(Settings::new(timestep))?;
        world.set_gravity(Vec3::Z * -GRAVITY)?;
        world.add_plane(Plane::GROUND, FRICTION)?;
        let id = world.add_robot(Model::new(&urdf.spec)?);
        world.robot_mut(id).fit(&urdf.drives)?;
        let robot = world.robot(id);
        let links = || robot.model().link_ids().zip(robot.model().links());
        let motors = links().filter_map(|(link, spec)| {
            let joint = spec.joint.as_ref()?;
            let limits = joint.kind.limits()?;
            let physics = robot.joint(link)?;
            Some(Muscle {
                link,
                coordinate: joint.coordinate?,
                range: (limits.lower, limits.upper),
                target: 0.0,
                physics,
                motor: physics.motor?,
            })
        });
        let motors = motors.collect();
        let inertias = links().map(|(link, spec)| (link, spec.inertia)).collect();
        Ok(Self {
            robot: id,
            motors,
            inertias,
            world,
        })
    }

    pub fn robot(&self) -> &Robot {
        self.world.robot(self.robot)
    }

    pub fn robot_mut(&mut self) -> &mut Robot {
        self.world.robot_mut(self.robot)
    }

    pub fn link(&self, name: &str) -> Result<LinkId, TaskError> {
        let found = self.robot().model().find_link(name);
        found.ok_or_else(|| TaskError::NoSuchLink(name.to_owned()))
    }

    /// Lo deja quieto y con todo a cero, y lo convierte en otro robot parecido. `load` va pegado a un
    /// eslabón y su peso, hasta el máximo, sale al azar.
    pub fn restart(
        &mut self,
        variety: Variety,
        load: Option<(LinkId, RigidInertia)>,
        random: &mut Random,
    ) -> Result<(), WorldError> {
        self.world.reset();
        let robot = self.world.robot_mut(self.robot);
        let mut around = |spread: f64| random.between(1.0 - spread, 1.0 + spread);
        for &(link, inertia) in &self.inertias {
            if inertia.mass() > 0.0 {
                let inertia = inertia.scaled(around(variety.mass))?;
                robot.set_inertia(link, inertia)?;
            }
        }
        for muscle in &mut self.motors {
            let stiffness = around(variety.stiffness);
            let motor = Motor {
                stall_effort: muscle.motor.stall_effort * around(variety.strength),
                stiffness: muscle.motor.stiffness * stiffness,
                damping: muscle.motor.damping * stiffness,
                ..muscle.motor
            };
            let physics = JointPhysics {
                friction: muscle.physics.friction * around(variety.friction),
                motor: Some(motor),
                ..muscle.physics
            };
            robot.set_joint(muscle.link, physics)?;
        }
        if let Some((link, unit)) = load {
            let mass = random.between(0.0, variety.load);
            if mass > 0.0 {
                let inertia = robot.model().links()[link.index()].inertia + unit.scaled(mass)?;
                robot.set_inertia(link, inertia)?;
            }
        }
        Ok(())
    }

    /// Coloca una articulación y le pide a su motor que se quede ahí.
    pub fn place(&mut self, motor: usize, position: f64) {
        let muscle = &mut self.motors[motor];
        muscle.target = position;
        let coordinate = muscle.coordinate;
        self.robot_mut().state_mut().positions[coordinate] = position;
    }

    /// Mueve lo que se le pide a un motor, sin salirse de su recorrido.
    pub fn shift(&mut self, motor: usize, by: f64) {
        let muscle = &mut self.motors[motor];
        muscle.target = (muscle.target + by).clamp(muscle.range.0, muscle.range.1);
    }

    /// Da las órdenes y deja pasar unos cuantos pasos de física.
    pub fn advance(&mut self, steps: u32) -> Result<(), WorldError> {
        let robot = self.world.robot_mut(self.robot);
        for muscle in &self.motors {
            robot.command(muscle.link, Command::Position(muscle.target))?;
        }
        for _ in 0..steps {
            self.world.step()?;
        }
        Ok(())
    }

    /// Posición y velocidad de la articulación de un motor.
    pub fn joint(&self, motor: usize) -> (f64, f64) {
        let state = self.robot().state();
        let coordinate = self.motors[motor].coordinate;
        (state.positions[coordinate], state.velocities[coordinate])
    }

    /// Si el robot está tocando algo, o a sí mismo.
    pub fn touches(&self) -> bool {
        // Los que solo están cerca salen con fuerza cero.
        self.world.contacts().any(|c| c.force != Vec3::ZERO)
    }
}
