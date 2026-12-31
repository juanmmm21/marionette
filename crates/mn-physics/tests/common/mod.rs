//! Robots para las pruebas: cadenas hechas a mano y árboles al azar. Los del azar son de masas puntuales,
//! para poder calcular su física sin tensores de inercia.
#![allow(dead_code, clippy::unwrap_used)]

use mn_math::{
    ForceVec, MotionVec, RigidInertia, Rotation, SymMat3, Transform, UnitQuat, UnitVec3, Vec3,
};
use mn_model::{Base, JointKind, JointLimits, JointSpec, LinkId, LinkSpec, Model, ModelSpec};
use mn_physics::{
    Acceleration, Command, DynamicsError, Energy, FloatingBase, JointPhysics, Loads, RobotId,
    Settings, State, World, WorldError,
};
use proptest::prelude::*;

pub const HINGE: JointKind = JointKind::Revolute {
    axis: UnitVec3::Y,
    limits: JointLimits::UNLIMITED,
};
pub const SLIDER: JointKind = JointKind::Prismatic {
    axis: UnitVec3::Z,
    limits: JointLimits::UNLIMITED,
};

pub fn body(mass: f64, center: Vec3, moment: f64) -> RigidInertia {
    RigidInertia::new(mass, center, SymMat3::diagonal(moment, moment, moment)).unwrap()
}

/// Eslabones en fila, cada uno a `offset` del anterior. La base se llama `base`.
pub fn chain(
    base: Base,
    base_inertia: RigidInertia,
    links: &[(&str, JointKind, Vec3, RigidInertia)],
) -> Model {
    let mut spec = ModelSpec {
        name: "chain".to_owned(),
        base,
        links: vec![LinkSpec {
            name: "base".to_owned(),
            inertia: base_inertia,
            colliders: Vec::new(),
        }],
        joints: Vec::new(),
    };
    for &(name, kind, offset, inertia) in links {
        let parent = spec.links.last().unwrap().name.clone();
        spec.joints.push(JointSpec {
            name: format!("{name} joint"),
            parent,
            child: name.to_owned(),
            origin: Transform::new(Rotation::IDENTITY, offset),
            kind,
        });
        spec.links.push(LinkSpec {
            name: name.to_owned(),
            inertia,
            colliders: Vec::new(),
        });
    }
    Model::new(&spec).unwrap()
}

pub const BOLTED: Base = Base::Fixed(Transform::IDENTITY);

/// Un mundo con un solo robot, para no nombrarlo todo el rato.
#[derive(Debug, Clone)]
pub struct Solo {
    pub world: World,
    pub id: RobotId,
}

impl Solo {
    pub fn new(model: Model, settings: Settings) -> Result<Self, WorldError> {
        let mut world = World::new(settings)?;
        let id = world.add_robot(model);
        Ok(Self { world, id })
    }

    pub fn step(&mut self, loads: &Loads, efforts: &[f64]) -> Result<(), WorldError> {
        self.world.set_gravity(loads.gravity)?;
        let robot = self.world.robot_mut(self.id);
        robot.external_mut().copy_from_slice(&loads.external);
        robot.efforts_mut().copy_from_slice(efforts);
        self.world.step()
    }

    pub fn model(&self) -> &Model {
        self.world.robot(self.id).model()
    }

    pub fn state(&self) -> &State {
        self.world.robot(self.id).state()
    }

    pub fn state_mut(&mut self) -> &mut State {
        self.world.robot_mut(self.id).state_mut()
    }

    pub fn joint(&self, link: LinkId) -> Option<JointPhysics> {
        self.world.robot(self.id).joint(link)
    }

    pub fn set_joint(&mut self, link: LinkId, physics: JointPhysics) -> Result<(), WorldError> {
        self.world.robot_mut(self.id).set_joint(link, physics)
    }

    pub fn command(&mut self, link: LinkId, command: Command) -> Result<(), WorldError> {
        self.world.robot_mut(self.id).command(link, command)
    }

    pub fn motor_effort(&self, coordinate: usize) -> f64 {
        self.world.robot(self.id).motor_effort(coordinate)
    }

    pub fn energy(&mut self, gravity: Vec3) -> Result<Energy, DynamicsError> {
        self.world.robot_mut(self.id).energy(gravity)
    }

    pub fn reset(&mut self) {
        self.world.robot_mut(self.id).reset();
    }

    pub fn residual(&self) -> f64 {
        self.world.residual()
    }

    pub fn settings(&self) -> Settings {
        self.world.settings()
    }

    pub fn steps(&self) -> u64 {
        self.world.steps()
    }
}

pub fn vec3(limit: f64) -> impl Strategy<Value = Vec3> {
    let range = -limit..limit;
    (range.clone(), range.clone(), range).prop_map(|(x, y, z)| Vec3::new(x, y, z))
}

fn unit() -> impl Strategy<Value = UnitVec3> {
    vec3(1.0).prop_filter_map("a direction needs a length", |v| UnitVec3::new(v).ok())
}

fn quat() -> impl Strategy<Value = UnitQuat> {
    vec3(3.0).prop_map(UnitQuat::from_rotation_vector)
}

fn pose() -> impl Strategy<Value = Transform> {
    (quat(), vec3(0.5)).prop_map(|(q, translation)| Transform::new(q.to_rotation(), translation))
}

pub fn motion(limit: f64) -> impl Strategy<Value = MotionVec> {
    (vec3(limit), vec3(limit)).prop_map(|(angular, linear)| MotionVec::new(angular, linear))
}

fn force(limit: f64) -> impl Strategy<Value = ForceVec> {
    (vec3(limit), vec3(limit)).prop_map(|(angular, linear)| ForceVec::new(angular, linear))
}

fn kind() -> impl Strategy<Value = JointKind> {
    let limits = JointLimits::UNLIMITED;
    prop_oneof![
        1 => Just(JointKind::Fixed),
        3 => unit().prop_map(move |axis| JointKind::Revolute { axis, limits }),
        2 => unit().prop_map(move |axis| JointKind::Prismatic { axis, limits }),
    ]
}

/// Seis masas iguales en las puntas de una cruz: `(masa, posición)` en el marco del eslabón.
type Points = Vec<(f64, Vec3)>;

fn points() -> impl Strategy<Value = Points> {
    let arm = 0.03..0.2f64;
    (0.1..5.0f64, vec3(0.3), arm.clone(), arm.clone(), arm).prop_map(|(mass, center, a, b, c)| {
        [Vec3::X * a, Vec3::Y * b, Vec3::Z * c]
            .into_iter()
            .flat_map(|arm| [(mass / 6.0, center + arm), (mass / 6.0, center - arm)])
            .collect()
    })
}

fn inertia_of(points: &Points) -> RigidInertia {
    points.iter().fold(RigidInertia::ZERO, |sum, &(mass, at)| {
        sum + RigidInertia::new(mass, at, SymMat3::ZERO).unwrap()
    })
}

/// Un robot en un instante, con todo lo que le pasa.
#[derive(Debug, Clone)]
pub struct Scene {
    pub model: Model,
    /// Las masas de cada eslabón, en el orden del modelo.
    pub points: Vec<Points>,
    pub state: State,
    pub loads: Loads,
    pub efforts: Vec<f64>,
    pub acceleration: Acceleration,
}

pub fn scene(max_links: usize) -> impl Strategy<Value = Scene> {
    let numbers = (-1.5..1.5f64, -1.0..1.0f64, -10.0..10.0f64, -5.0..5.0f64);
    let node = (
        points(),
        any::<prop::sample::Index>(),
        pose(),
        kind(),
        force(10.0),
        numbers,
    );
    let floating = (quat(), vec3(2.0), motion(1.0));
    let base = (any::<bool>(), pose(), floating, motion(5.0));
    (base, vec3(10.0), prop::collection::vec(node, 1..=max_links)).prop_map(
        |((floats, fixed_pose, floating, base_acceleration), gravity, nodes)| {
            let mut links = Vec::new();
            let mut joints = Vec::new();
            for (index, (points, parent, origin, kind, ..)) in nodes.iter().enumerate() {
                links.push(LinkSpec {
                    name: index.to_string(),
                    inertia: inertia_of(points),
                    colliders: Vec::new(),
                });
                if index > 0 {
                    joints.push(JointSpec {
                        name: format!("joint {index}"),
                        parent: parent.index(index).to_string(),
                        child: index.to_string(),
                        origin: *origin,
                        kind: *kind,
                    });
                }
            }
            let base = if floats {
                Base::Floating
            } else {
                Base::Fixed(fixed_pose)
            };
            let model = Model::new(&ModelSpec {
                name: "random".to_owned(),
                base,
                links,
                joints,
            })
            .unwrap();

            let mut state = State::new(&model);
            let mut loads = Loads::new(&model, gravity);
            let mut acceleration = Acceleration::new(&model);
            let mut efforts = vec![0.0; model.coordinate_count()];
            if let Some(base) = &mut state.base {
                let (orientation, position, velocity) = floating;
                *base = FloatingBase {
                    orientation,
                    position,
                    velocity,
                };
                acceleration.base = base_acceleration;
            }
            let mut points = Vec::new();
            for (index, link) in model.links().iter().enumerate() {
                let node = &nodes[link.name.parse::<usize>().unwrap()];
                points.push(node.0.clone());
                loads.external[index] = node.4;
                if let Some(c) = link.joint.as_ref().and_then(|joint| joint.coordinate) {
                    let (position, velocity, effort, joint_acceleration) = node.5;
                    state.positions[c] = position;
                    state.velocities[c] = velocity;
                    efforts[c] = effort;
                    acceleration.joints[c] = joint_acceleration;
                }
            }
            Scene {
                model,
                points,
                state,
                loads,
                efforts,
                acceleration,
            }
        },
    )
}

/// Pose de cada eslabón en el mundo.
pub fn world_poses(model: &Model, state: &State) -> Vec<Transform> {
    let base = match (model.base(), state.base) {
        (Base::Fixed(pose), _) => pose,
        (Base::Floating, base) => {
            let base = base.unwrap();
            Transform::new(base.orientation.to_rotation(), base.position)
        }
    };
    let mut poses: Vec<Transform> = Vec::new();
    for link in model.links() {
        poses.push(link.joint.as_ref().map_or(base, |joint| {
            let position = joint.coordinate.map_or(0.0, |c| state.positions[c]);
            poses[joint.parent.index()] * joint.pose(position)
        }));
    }
    poses
}
