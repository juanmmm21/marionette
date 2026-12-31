//! Dar un paso no reserva memoria. Va en un programa sin más hilos porque cuenta lo que reserva entero.
#![allow(clippy::unwrap_used)]

mod common;

use common::{HINGE, body};
use mn_math::{Rotation, Transform, Vec3};
use mn_model::{Base, Collider, JointSpec, LinkSpec, Model, ModelSpec, Plane, Shape};
use mn_physics::{Pull, Settings, World};

#[global_allocator]
static ALLOCATOR: dhat::Alloc = dhat::Alloc;

/// Una base suelta con un brazo que cae encima de otra igual y del suelo.
fn main() {
    let shape = Shape::Box {
        half_size: Vec3::new(0.2, 0.2, 0.1),
    };
    let mut spec = ModelSpec {
        name: "robot".to_owned(),
        base: Base::Floating,
        links: Vec::new(),
        joints: Vec::new(),
    };
    for name in ["body", "arm"] {
        spec.links.push(LinkSpec {
            name: name.to_owned(),
            inertia: body(1.0, Vec3::ZERO, 0.02),
            colliders: vec![Collider {
                shape,
                pose: Transform::IDENTITY,
                friction: 0.5,
            }],
        });
    }
    spec.joints.push(JointSpec {
        name: "shoulder".to_owned(),
        parent: "body".to_owned(),
        child: "arm".to_owned(),
        origin: Transform::new(Rotation::IDENTITY, Vec3::X * 0.5),
        kind: HINGE,
    });
    let model = Model::new(&spec).unwrap();
    let mut world = World::new(Settings::new(1e-3)).unwrap();
    world.set_gravity(Vec3::Z * -9.81).unwrap();
    world.add_plane(Plane::GROUND, 0.5).unwrap();
    for height in [0.15, 0.4] {
        let id = world.add_robot(model.clone());
        let base = world.robot_mut(id).state_mut().base.as_mut().unwrap();
        base.position = Vec3::Z * height;
        let link = model.link_ids().last().unwrap();
        let pull = Pull {
            link,
            point: Vec3::ZERO,
            target: Vec3::X,
            stiffness: 20.0,
            damping: 2.0,
            limit: 5.0,
        };
        world.robot_mut(id).set_pull(Some(pull)).unwrap();
    }

    let _profiler = dhat::Profiler::builder().testing().build();
    let before = dhat::HeapStats::get().total_blocks;
    let mut most = 0;
    for _ in 0..500 {
        world.step().unwrap();
        most = most.max(world.contacts().count());
    }
    assert_eq!(dhat::HeapStats::get().total_blocks, before);
    // Que ha habido contactos, y que el contador cuenta de verdad.
    assert!(most >= 8, "only {most} contacts");
    drop(std::hint::black_box(vec![0u8; 16]));
    assert_eq!(dhat::HeapStats::get().total_blocks, before + 1);
    println!("a step reserves no memory: ok");
}
