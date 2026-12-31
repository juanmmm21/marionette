//! Los robots de `robots/`: que se leen enteros y que se tienen en pie.
#![allow(clippy::unwrap_used)]

use mn_math::{Transform, Vec3};
use mn_model::{Base, Drive, Model, Plane, UrdfOptions, read_urdf};
use mn_physics::{Command, DynamicsError, JointPhysics, RobotId, Settings, World, WorldError};

const ARM: &str = include_str!("../../../robots/arm.urdf");
const HOPPER: &str = include_str!("../../../robots/hopper.urdf");
const QUADRUPED: &str = include_str!("../../../robots/quadruped.urdf");

/// El robot en un suelo, con sus motores puestos.
fn load(text: &str, base: Base) -> (World, RobotId) {
    let urdf = read_urdf(
        text,
        UrdfOptions {
            base,
            friction: 0.8,
        },
    )
    .unwrap();
    assert_eq!(urdf.notes, []);
    let mut world = World::new(Settings::new(1e-3)).unwrap();
    world.set_gravity(Vec3::Z * -9.81).unwrap();
    world.add_plane(Plane::GROUND, 0.8).unwrap();
    let id = world.add_robot(Model::new(&urdf.spec).unwrap());
    world.robot_mut(id).fit(&urdf.drives).unwrap();
    (world, id)
}

/// Lleva las articulaciones que terminan en `name` a `angle`, y se lo pide a sus motores.
fn pose(world: &mut World, id: RobotId, name: &str, angle: f64) {
    let robot = world.robot_mut(id);
    let found: Vec<_> = robot
        .model()
        .link_ids()
        .zip(robot.model().links())
        .filter_map(|(id, link)| {
            let joint = link.joint.as_ref()?;
            joint
                .name
                .ends_with(name)
                .then_some((id, joint.coordinate?))
        })
        .collect();
    assert!(!found.is_empty(), "no joint ends in {name}");
    for (link, coordinate) in found {
        robot.state_mut().positions[coordinate] = angle;
        robot.command(link, Command::Position(angle)).unwrap();
    }
}

fn run(world: &mut World, seconds: f64) {
    for _ in 0..(seconds / world.settings().timestep).round() as usize {
        world.step().unwrap();
        assert!(
            world.deepest_overlap() < 1e-4,
            "{}",
            world.deepest_overlap()
        );
    }
}

fn mass(world: &World, id: RobotId) -> f64 {
    let links = world.robot(id).model().links();
    links.iter().map(|link| link.inertia.mass()).sum()
}

#[test]
fn the_arm_holds_itself_up() {
    let (mut world, arm) = load(ARM, Base::Fixed(Transform::IDENTITY));
    assert!((mass(&world, arm) - 2.14).abs() < 1e-9);
    assert_eq!(world.robot(arm).model().coordinate_count(), 6);
    for (joint, angle) in [
        ("shoulder", 0.9),
        ("elbow", 1.0),
        ("wrist", 0.8),
        ("grip", 0.01),
    ] {
        pose(&mut world, arm, joint, angle);
    }
    let start = world.robot(arm).state().positions.clone();
    run(&mut world, 2.0);
    for (now, start) in world.robot(arm).state().positions.iter().zip(&start) {
        assert!((now - start).abs() < 0.03, "{now} is far from {start}");
    }
    // Aguanta sin acercarse a lo más que da.
    assert!(world.robot(arm).motor_effort(1).abs() < 1.5);
}

#[test]
fn the_quadruped_stands() {
    let (mut world, dog) = load(QUADRUPED, Base::Floating);
    assert!((mass(&world, dog) - 3.2).abs() < 1e-9);
    assert_eq!(world.robot(dog).model().coordinate_count(), 12);
    pose(&mut world, dog, "flexion", 0.7);
    pose(&mut world, dog, "knee", -1.4);
    let height = 0.24 * 0.7f64.cos() + 0.015;
    let state = world.robot_mut(dog).state_mut();
    state.base.as_mut().unwrap().position = Vec3::Z * (height + 0.02);
    run(&mut world, 3.0);
    let base = world.robot(dog).state().base.unwrap();
    assert!(
        (base.position.z - height).abs() < 0.02,
        "at {}",
        base.position.z
    );
    let up = base.orientation.to_rotation() * Vec3::Z;
    assert!(up.z > 0.999, "leaning towards {up:?}");
    assert!(base.velocity.linear.norm() < 1e-3);
    // Los cuatro pies, y nada más.
    let holding: f64 = world.contacts().map(|contact| contact.force.z).sum();
    assert_eq!(world.contacts().count(), 4);
    assert!((holding - 3.2 * 9.81).abs() < 0.05, "{holding} N");
}

#[test]
fn the_quadruped_collapses_without_its_motors() {
    let (mut world, dog) = load(QUADRUPED, Base::Floating);
    let state = world.robot_mut(dog).state_mut();
    state.base.as_mut().unwrap().position = Vec3::Z * 0.23;
    // Algo dobladas: rectas, el rozamiento de las rodillas basta para sostenerlo.
    for leg in state.positions.as_chunks_mut::<3>().0 {
        leg.copy_from_slice(&[0.0, 0.5, -1.0]);
    }
    run(&mut world, 3.0);
    let height = world.robot(dog).state().base.unwrap().position.z;
    assert!((0.0..0.1).contains(&height), "at {height}");
}

#[test]
fn the_hopper_lands_on_its_foot() {
    let (mut world, hopper) = load(HOPPER, Base::Fixed(Transform::IDENTITY));
    let model = world.robot(hopper).model();
    let coordinate = |name: &str| {
        let link = model.find_joint(name).unwrap();
        model.links()[link.index()]
            .joint
            .as_ref()
            .unwrap()
            .coordinate
            .unwrap()
    };
    let (forward, lift, pitch) = (
        coordinate("forward"),
        coordinate("lift"),
        coordinate("pitch"),
    );
    // La rodilla se dobla hacia atrás; el tobillo deja el pie llano.
    for (joint, angle) in [("hip", -0.4), ("knee", 0.8), ("ankle", -0.4)] {
        pose(&mut world, hopper, joint, angle);
    }
    let height = 0.32 * 0.4f64.cos() + 0.015;
    world.robot_mut(hopper).state_mut().positions[lift] = height + 0.05;
    run(&mut world, 0.4);
    let state = world.robot(hopper).state();
    assert!(
        (state.positions[lift] - height).abs() < 0.04,
        "at {}",
        state.positions[lift]
    );
    assert!(state.positions[forward].abs() < 0.05);
    assert!(
        state.positions[pitch].abs() < 0.3,
        "leaning {}",
        state.positions[pitch]
    );
    assert!(world.contacts().any(|contact| contact.force.z > 1.0));
}

#[test]
fn drives_have_to_be_of_the_robot() {
    let (mut world, arm) = load(ARM, Base::Fixed(Transform::IDENTITY));
    let drive = Drive {
        joint: "tail".to_owned(),
        damping: 0.0,
        friction: 0.0,
        effort: None,
        velocity: None,
        servo: None,
    };
    let robot = world.robot_mut(arm);
    let error = robot.fit(std::slice::from_ref(&drive)).unwrap_err();
    assert_eq!(error, WorldError::NotAMovingJoint("tail".to_owned()));
    // Sin lazo de posición no hay motor, aunque haya límites.
    let limited = Drive {
        effort: Some(1.0),
        velocity: Some(1.0),
        ..drive
    };
    assert_eq!(JointPhysics::from(&limited), JointPhysics::default());
}

/// Los datos del robot llegan enteros a la dinámica.
#[test]
fn the_examples_start_with_finite_energy() -> Result<(), DynamicsError> {
    for (text, base) in [
        (ARM, Base::Fixed(Transform::IDENTITY)),
        (HOPPER, Base::Fixed(Transform::IDENTITY)),
        (QUADRUPED, Base::Floating),
    ] {
        let (mut world, id) = load(text, base);
        let energy = world.robot_mut(id).energy(Vec3::Z * -9.81)?;
        assert_eq!(energy.kinetic, 0.0);
    }
    Ok(())
}
