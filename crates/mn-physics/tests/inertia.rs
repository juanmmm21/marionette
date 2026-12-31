//! Cambiar lo que pesa un eslabón es lo mismo que haber creado el robot así.
#![allow(clippy::unwrap_used)]

mod common;

use common::{BOLTED, HINGE, Solo, body, chain};
use mn_math::{RigidInertia, Transform, Vec3};
use mn_model::{Base, Collider, LinkId, LinkSpec, Model, ModelError, ModelSpec, Plane, Shape};
use mn_physics::{Settings, World, WorldError};

fn pendulum(mass: f64) -> (World, mn_physics::RobotId, LinkId) {
    let rod = body(mass, Vec3::new(0.0, 0.0, -0.4), 0.02 * mass);
    let model = chain(
        BOLTED,
        RigidInertia::ZERO,
        &[("rod", HINGE, Vec3::ZERO, rod)],
    );
    let link = model.link_ids().last().unwrap();
    let Solo { mut world, id } = Solo::new(model, Settings::new(1e-3)).unwrap();
    world.set_gravity(Vec3::Z * -9.81).unwrap();
    world.robot_mut(id).efforts_mut()[0] = 0.7;
    (world, id, link)
}

#[test]
fn a_changed_robot_moves_like_one_made_that_way() {
    let ((mut changed, id, link), (mut made, _, _)) = (pendulum(1.0), pendulum(3.0));
    let heavier = made.robot(id).model().links()[link.index()].inertia;
    changed.robot_mut(id).set_inertia(link, heavier).unwrap();
    for _ in 0..500 {
        changed.step().unwrap();
        made.step().unwrap();
    }
    assert_eq!(changed.robot(id).state(), made.robot(id).state());
    let (mut other, _, _) = pendulum(1.0);
    for _ in 0..500 {
        other.step().unwrap();
    }
    assert_ne!(other.robot(id).state(), made.robot(id).state());
}

#[test]
fn a_link_that_moves_cannot_lose_its_inertia() {
    let (mut world, id, link) = pendulum(1.0);
    let before = world.robot(id).model().clone();
    let error = world
        .robot_mut(id)
        .set_inertia(link, RigidInertia::ZERO)
        .unwrap_err();
    assert!(
        matches!(error, WorldError::Model(ModelError::NoInertia { .. })),
        "{error}"
    );
    assert_eq!(world.robot(id).model(), &before);

    let loose = chain(Base::Floating, body(1.0, Vec3::ZERO, 0.01), &[]);
    let mut loose = Solo::new(loose, Settings::new(1e-3)).unwrap();
    let robot = loose.world.robot_mut(loose.id);
    let error = robot
        .set_inertia(LinkId::BASE, RigidInertia::ZERO)
        .unwrap_err();
    assert!(
        matches!(error, WorldError::Model(ModelError::NoBaseInertia { .. })),
        "{error}"
    );
}

#[test]
fn a_world_that_starts_again_is_a_new_world() {
    let ball = Shape::Sphere { radius: 0.1 };
    let model = Model::new(&ModelSpec {
        name: "ball".to_owned(),
        base: Base::Floating,
        links: vec![LinkSpec {
            name: "ball".to_owned(),
            inertia: body(1.0, Vec3::ZERO, 0.004),
            colliders: vec![Collider {
                shape: ball,
                pose: Transform::IDENTITY,
                friction: 0.5,
            }],
        }],
        joints: vec![],
    })
    .unwrap();
    let mut world = World::new(Settings::new(1e-3)).unwrap();
    world.set_gravity(Vec3::Z * -9.81).unwrap();
    world.add_plane(Plane::GROUND, 0.5).unwrap();
    let id = world.add_robot(model);
    // Rueda y se apoya: lo que se toca se recuerda de un paso a otro.
    let play = |world: &mut World| {
        let base = world.robot_mut(id).state_mut().base.as_mut().unwrap();
        base.position = Vec3::Z * 0.0999;
        base.velocity.linear = Vec3::X;
        for _ in 0..50 {
            world.step().unwrap();
        }
        let contacts: Vec<_> = world.contacts().collect();
        assert!(!contacts.is_empty());
        (world.robot(id).state().clone(), contacts, world.steps())
    };
    let first = play(&mut world);
    world.reset();
    assert_eq!((world.contacts().count(), world.steps()), (0, 0));
    assert_eq!(world.deepest_overlap(), 0.0);
    assert_eq!(play(&mut world), first);
}
