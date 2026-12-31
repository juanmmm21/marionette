//! Tirar de un robot con un muelle: contra el oscilador exacto, y que aguanta lo que un muelle normal no.
#![allow(clippy::unwrap_used)]

mod common;

use common::{BOLTED, HINGE, Solo, body, chain};
use mn_math::{Transform, Vec3};
use mn_model::{Base, Collider, LinkId, LinkSpec, Model, ModelSpec, Plane, Shape};
use mn_physics::{Pull, Settings, World, WorldError};

const G: Vec3 = Vec3::new(0.0, 0.0, -9.81);

fn loose(mass: f64, dt: f64) -> (Solo, LinkId) {
    let model = chain(Base::Floating, body(mass, Vec3::ZERO, 0.01 * mass), &[]);
    let link = model.link_ids().next().unwrap();
    (Solo::new(model, Settings::new(dt)).unwrap(), link)
}

fn pull(link: LinkId, target: Vec3, stiffness: f64, damping: f64) -> Pull {
    Pull {
        link,
        point: Vec3::ZERO,
        target,
        stiffness,
        damping,
        limit: 1e9,
    }
}

fn grab(solo: &mut Solo, pull: Pull) {
    solo.world.robot_mut(solo.id).set_pull(Some(pull)).unwrap();
}

fn run(solo: &mut Solo, seconds: f64) {
    for _ in 0..(seconds / solo.settings().timestep).round() as usize {
        solo.world.step().unwrap();
    }
}

fn place(solo: &Solo) -> Vec3 {
    solo.state().base.unwrap().position
}

#[test]
fn a_body_follows_the_exact_oscillator() {
    // Sin gravedad y con el amortiguamiento crítico: x = d (1 − (1 + ω t) e^{−ω t}).
    let (mass, omega, time) = (2.0, 10.0, 0.15f64);
    let target = Vec3::new(0.3, -0.2, 0.1);
    let exact = target * (1.0 - (1.0 + omega * time) * (-omega * time).exp());
    let error = |dt: f64| {
        let (mut solo, link) = loose(mass, dt);
        let spring = pull(link, target, mass * omega * omega, 2.0 * mass * omega);
        grab(&mut solo, spring);
        run(&mut solo, time);
        (place(&solo) - exact).norm()
    };
    let (coarse, fine) = (error(1e-3), error(5e-4));
    // De primer orden: a mitad de paso, mitad de error.
    assert!(coarse < 0.01 * exact.norm(), "{coarse}");
    assert!((fine / coarse - 0.5).abs() < 0.02, "{}", fine / coarse);
}

#[test]
fn a_hanging_body_stretches_the_spring() {
    let (mut solo, link) = loose(2.0, 1e-3);
    solo.world.set_gravity(G).unwrap();
    // Con un límite que solo se nota al principio: el peso son 20 N. Mientras tanto, los 10 que sobran lo
    // suben a 17 cm/s contra el amortiguador.
    let spring = Pull {
        limit: 30.0,
        ..pull(link, Vec3::Z, 400.0, 60.0)
    };
    grab(&mut solo, spring);
    run(&mut solo, 12.0);
    let expected = Vec3::Z * (1.0 - 2.0 * 9.81 / 400.0);
    assert!((place(&solo) - expected).norm() < 1e-9);
}

#[test]
fn a_spring_far_too_strong_for_the_step_stays_calm() {
    // Veinte gramos y un muelle que haría oscilar el paso explícito desde k = 4 m / dt² = 80 000 N/m.
    let (mut solo, link) = loose(0.02, 1e-3);
    grab(&mut solo, pull(link, Vec3::X, 1e7, 0.0));
    let mut furthest = 0.0f64;
    for _ in 0..500 {
        solo.world.step().unwrap();
        furthest = furthest.max(place(&solo).x);
    }
    // El paso implícito frena siempre: no puede pasarse más de lo que había que andar.
    assert!(furthest < 2.0, "{furthest}");
    assert!((place(&solo) - Vec3::X).norm() < 1e-6);
}

#[test]
fn the_spring_stops_growing_at_its_limit() {
    let (mut solo, link) = loose(2.0, 1e-3);
    let far = Pull {
        limit: 6.0,
        ..pull(link, Vec3::X * 1e6, 500.0, 0.0)
    };
    grab(&mut solo, far);
    run(&mut solo, 1.0);
    // Seis newtons a dos kilos: 3 m/s al cabo de un segundo. El muelle no cuenta más que las millonésimas
    // que se acerca.
    let speed = solo.state().base.unwrap().velocity.linear.x;
    assert!((speed - 3.0).abs() < 1e-4, "{speed}");
    solo.world.robot_mut(solo.id).set_pull(None).unwrap();
    run(&mut solo, 0.1);
    assert_eq!(solo.state().base.unwrap().velocity.linear.x, speed);
}

#[test]
fn the_tip_of_an_arm_goes_where_it_is_taken() {
    let rod = body(0.5, Vec3::Z * -0.25, 0.01);
    let model = chain(
        BOLTED,
        body(1.0, Vec3::ZERO, 0.1),
        &[
            ("upper", HINGE, Vec3::ZERO, rod),
            ("lower", HINGE, Vec3::Z * -0.5, rod),
        ],
    );
    let base = model.link_ids().next().unwrap();
    let tip = model.link_ids().last().unwrap();
    let mut solo = Solo::new(model, Settings::new(1e-3)).unwrap();
    let hand = Pull {
        point: Vec3::Z * -0.5,
        ..pull(tip, Vec3::new(0.4, 0.3, -0.5), 200.0, 20.0)
    };
    grab(&mut solo, hand);
    run(&mut solo, 8.0);
    let end = solo
        .world
        .robot(solo.id)
        .link_pose(tip)
        .point_to_parent(hand.point);
    // Lo que se tira hacia un lado no lo puede seguir: sus bisagras no van hacia allí.
    assert!(
        (end - Vec3::new(0.4, 0.0, -0.5)).norm() < 1e-6,
        "ends at {end:?}"
    );
    // De la base no se puede tirar, y no pasa nada.
    grab(&mut solo, pull(base, Vec3::X, 200.0, 20.0));
    run(&mut solo, 0.1);
}

#[test]
fn a_pull_against_the_floor_takes_its_weight_off() {
    let mut world = World::new(Settings::new(1e-3)).unwrap();
    world.set_gravity(G).unwrap();
    let floor = world.add_plane(Plane::GROUND, 1.0).unwrap();
    let cube = Collider {
        shape: Shape::Box {
            half_size: Vec3::new(0.1, 0.1, 0.1),
        },
        pose: Transform::IDENTITY,
        friction: 1.0,
    };
    let model = Model::new(&ModelSpec {
        name: "cube".to_owned(),
        base: Base::Floating,
        links: vec![LinkSpec {
            name: "cube".to_owned(),
            inertia: body(2.0, Vec3::ZERO, 2.0 / 150.0),
            colliders: vec![cube],
        }],
        joints: Vec::new(),
    })
    .unwrap();
    let link = model.link_ids().next().unwrap();
    let id = world.add_robot(model);
    world
        .robot_mut(id)
        .state_mut()
        .base
        .as_mut()
        .unwrap()
        .position = Vec3::Z * 0.1;
    // Tira con 5 N hacia arriba y 8 N de lado, menos de lo que aguanta el rozamiento.
    let lift = pull(link, Vec3::new(0.08, 0.0, 0.15), 100.0, 10.0);
    world.robot_mut(id).set_pull(Some(lift)).unwrap();
    for _ in 0..500 {
        world.step().unwrap();
    }
    let total = world
        .contacts()
        .fold(Vec3::ZERO, |sum, contact| sum + contact.force);
    let expected = Vec3::new(-8.0, 0.0, 2.0 * 9.81 - 5.0);
    assert!((total - expected).norm() < 1e-3, "{total:?}");
    // Sobre hielo, se va con la mano.
    world.set_plane_friction(floor, 0.0).unwrap();
    for _ in 0..3000 {
        world.step().unwrap();
    }
    let position = world.robot(id).state().base.unwrap().position;
    assert!((position.x - 0.08).abs() < 1e-4, "{}", position.x);
    for wrong in [-0.1, f64::NAN] {
        let error = world.set_plane_friction(floor, wrong).unwrap_err();
        assert_eq!(error, WorldError::InvalidObstacle);
    }
}

#[test]
fn a_pull_has_to_be_possible() {
    let (mut solo, link) = loose(1.0, 1e-3);
    let good = pull(link, Vec3::X, 10.0, 1.0);
    let robot = solo.world.robot_mut(solo.id);
    for bad in [
        Pull {
            stiffness: -1.0,
            ..good
        },
        Pull {
            damping: f64::NAN,
            ..good
        },
        Pull {
            limit: f64::INFINITY,
            ..good
        },
        Pull {
            point: Vec3::X * f64::NAN,
            ..good
        },
        Pull {
            target: Vec3::X * f64::INFINITY,
            ..good
        },
    ] {
        assert_eq!(robot.set_pull(Some(bad)), Err(WorldError::InvalidPull));
    }
    // Volver al principio suelta.
    robot.set_pull(Some(good)).unwrap();
    robot.reset();
    run(&mut solo, 0.1);
    assert_eq!(place(&solo), Vec3::ZERO);
}
