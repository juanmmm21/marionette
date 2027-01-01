//! Lo que hacen los contactos, contra lo que se sabe escribir a mano y contra lo que se conserva.
#![allow(clippy::unwrap_used)]

mod common;

use common::{BOLTED, HINGE, SLIDER, chain, vec3};
use mn_math::{
    ForceVec, MotionVec, RigidInertia, Rotation, SymMat3, Transform, UnitQuat, UnitVec3, Vec3,
};
use mn_model::{
    Base, Collider, JointKind, JointLimits, JointSpec, LinkId, LinkSpec, Model, ModelSpec, Plane,
    Shape,
};
use mn_physics::{
    Command, FloatingBase, JointPhysics, Motor, Pull, RobotId, Settings, Side, State, World,
    WorldError,
};
use proptest::prelude::*;

const G: f64 = 9.81;
const DT: f64 = 1e-3;

fn v(x: f64, y: f64, z: f64) -> Vec3 {
    Vec3::new(x, y, z)
}

fn collider(shape: Shape, friction: f64) -> Collider {
    Collider {
        shape,
        pose: Transform::IDENTITY,
        friction,
    }
}

/// Inercia de la forma maciza, con su centro en el origen.
fn solid(shape: Shape, mass: f64) -> RigidInertia {
    let moments = match shape {
        Shape::Sphere { radius } => {
            let i = 0.4 * mass * radius * radius;
            v(i, i, i)
        }
        Shape::Box { half_size: h } => {
            let (x, y, z) = (h.x * h.x, h.y * h.y, h.z * h.z);
            v(y + z, x + z, x + y) * (mass / 3.0)
        }
        // Un cilindro igual de largo: para lo que se prueba, da igual cuál sea.
        Shape::Capsule {
            radius,
            half_length,
        } => {
            let across = mass * (radius * radius / 4.0 + half_length * half_length / 3.0);
            v(across, across, mass * radius * radius / 2.0)
        }
    };
    let inertia = SymMat3::diagonal(moments.x, moments.y, moments.z);
    RigidInertia::new(mass, Vec3::ZERO, inertia).unwrap()
}

/// Un objeto suelto.
fn object(name: &str, shape: Shape, mass: f64, friction: f64) -> Model {
    Model::new(&ModelSpec {
        name: name.to_owned(),
        base: Base::Floating,
        links: vec![LinkSpec {
            name: name.to_owned(),
            inertia: solid(shape, mass),
            colliders: vec![collider(shape, friction)],
        }],
        joints: Vec::new(),
    })
    .unwrap()
}

fn world(gravity: Vec3) -> World {
    let mut world = World::new(Settings::new(DT)).unwrap();
    world.set_gravity(gravity).unwrap();
    world
}

fn down() -> Vec3 {
    v(0.0, 0.0, -G)
}

fn put(world: &mut World, model: Model, pose: (UnitQuat, Vec3)) -> RobotId {
    let id = world.add_robot(model);
    let base = world.robot_mut(id).state_mut().base.as_mut().unwrap();
    (base.orientation, base.position) = pose;
    id
}

fn base(world: &World, id: RobotId) -> FloatingBase {
    world.robot(id).state().base.unwrap()
}

/// Velocidad del centro, en los ejes del mundo.
fn speed(world: &World, id: RobotId) -> Vec3 {
    let base = base(world, id);
    base.orientation.to_rotation() * base.velocity.linear
}

fn run(world: &mut World, steps: usize) {
    for _ in 0..steps {
        world.step().unwrap();
    }
}

#[track_caller]
fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} != {expected}"
    );
}

const BALL: Shape = Shape::Sphere { radius: 0.1 };
const CUBE: Shape = Shape::Box {
    half_size: Vec3::new(0.1, 0.1, 0.1),
};
const UPRIGHT: UnitQuat = UnitQuat::IDENTITY;

#[test]
fn a_ball_lands_without_a_bounce_and_the_ground_holds_its_weight() {
    let mut world = world(down());
    world.add_plane(Plane::GROUND, 0.5).unwrap();
    let ball = put(
        &mut world,
        object("ball", BALL, 2.0, 0.5),
        (UPRIGHT, v(0.0, 0.0, 1.0)),
    );
    let mut landed = false;
    for _ in 0..1000 {
        run(&mut world, 1);
        let height = base(&world, ball).position.z;
        assert!(height >= 0.1 - 1e-9, "{height}");
        assert!(!landed || height <= 0.1 + 1e-9, "it bounced to {height}");
        landed |= height <= 0.1 + 1e-9;
    }
    assert!(landed);
    assert!(speed(&world, ball).norm() < 1e-9);
    let forces: Vec<_> = world.contacts().collect();
    assert_eq!(forces.len(), 1);
    assert!((forces[0].force - v(0.0, 0.0, 2.0 * G)).norm() < 1e-6);
    let link = world.robot(ball).model().link_ids().next().unwrap();
    assert_eq!(
        forces[0].sides,
        [Side::Link { robot: ball, link }, Side::Scenery]
    );
    assert!(world.residual() <= world.settings().tolerance);
}

/// A un paso de 10 ms y 100 m/s, la bala avanza un metro entre un paso y otro.
#[test]
fn nothing_goes_through_a_thin_wall() {
    let mut world = World::new(Settings::new(0.01)).unwrap();
    let wall = Shape::Box {
        half_size: v(0.001, 1.0, 1.0),
    };
    world.add_obstacle(collider(wall, 0.5)).unwrap();
    for (shape, start) in [(BALL, 0.0), (CUBE, 0.7)] {
        let bullet = put(
            &mut world,
            object("bullet", shape, 0.1, 0.5),
            (UPRIGHT, v(-2.0, start, 0.0)),
        );
        let state = world.robot_mut(bullet).state_mut();
        state.base.as_mut().unwrap().velocity.linear = v(100.0, 0.0, 0.0);
        run(&mut world, 10);
        // El golpe llega a las cuatro esquinas a la vez y no se acaba de resolver: queda a centésimas de
        // milímetro, y siempre del lado de acá.
        let place = base(&world, bullet).position.x;
        assert_close(place, -0.101, 1e-4);
        assert!(place <= -0.101 + 1e-9);
    }
}

/// Una rampa que baja hacia `heading`, con `angle` de pendiente, y la postura de quien se apoya en ella.
fn ramp(angle: f64, heading: f64) -> (Plane, UnitQuat, Vec3) {
    let turn = UnitQuat::from_rotation_vector(Vec3::Z * heading)
        * UnitQuat::from_rotation_vector(Vec3::Y * angle);
    let rotation = turn.to_rotation();
    let normal = UnitVec3::new(rotation * Vec3::Z).unwrap();
    (
        Plane {
            normal,
            offset: 0.0,
        },
        turn,
        rotation * Vec3::X,
    )
}

#[test]
fn a_block_slides_from_the_exact_angle_of_its_friction() {
    let friction = 0.5f64;
    // En varias direcciones: el rozamiento no puede tener preferidas.
    for heading in [0.0, 0.4, 0.8, 2.0] {
        for (steeper, slides) in [(0.999, false), (1.001, true)] {
            let angle = (friction * steeper).atan();
            let (plane, turn, _) = ramp(angle, heading);
            let mut world = world(down());
            world.add_plane(plane, friction).unwrap();
            let start = plane.normal.get() * 0.1;
            let block = put(
                &mut world,
                object("block", CUBE, 1.0, friction),
                (turn, start),
            );
            // El primer paso no sabe aún cómo se reparte el peso entre las esquinas, y ahí se escapan unas
            // centésimas de milímetro por segundo. Por eso se mide lo que acelera después.
            run(&mut world, 1000);
            let first = speed(&world, block).norm();
            run(&mut world, 1000);
            let moved = (base(&world, block).position - start).norm();
            if slides {
                let pull = G * (angle.sin() - friction * angle.cos());
                assert_close(speed(&world, block).norm() - first, pull, 1e-6);
            } else {
                // Al soltarlo de golpe se mueve algo hasta que los cuatro apoyos se reparten el peso.
                assert!(moved < 1e-6, "it crept {moved} m");
            }
        }
    }
}

#[test]
fn a_block_on_a_steep_ramp_accelerates_as_it_should() {
    let (plane, turn, downhill) = ramp(0.7, 1.1);
    let mut world = world(down());
    world.add_plane(plane, 0.3).unwrap();
    let block = object("block", CUBE, 3.0, 0.3);
    let block = put(&mut world, block, (turn, plane.normal.get() * 0.1));
    run(&mut world, 1000);
    let expected = G * (0.7f64.sin() - 0.3 * 0.7f64.cos());
    assert!((speed(&world, block) - downhill * expected).norm() < 1e-6);
}

#[test]
fn the_friction_of_a_pair_is_the_geometric_mean() {
    let mut world = world(down());
    world.add_plane(Plane::GROUND, 0.8).unwrap();
    let block = object("block", CUBE, 1.0, 0.2);
    let block = put(&mut world, block, (UPRIGHT, v(0.0, 0.0, 0.1)));
    let state = world.robot_mut(block).state_mut();
    state.base.as_mut().unwrap().velocity.linear = v(3.0, 0.0, 0.0);
    run(&mut world, 500);
    assert_close(speed(&world, block).x, 3.0 - 0.4 * G * 0.5, 1e-6);
}

/// Una bola maciza que rueda baja a 5/7 de lo que bajaría sin rozar; si resbala, gira aparte.
#[test]
fn a_ball_rolls_down_a_ramp() {
    let angle = 0.5f64;
    let (plane, turn, downhill) = ramp(angle, 0.3);
    // Rueda sin resbalar si el rozamiento pasa de 2/7 de la tangente.
    for friction in [0.3, 0.1] {
        let mut world = world(down());
        world.add_plane(plane, friction).unwrap();
        let ball = object("ball", BALL, 1.0, friction);
        let ball = put(&mut world, ball, (turn, plane.normal.get() * 0.1));
        run(&mut world, 1000);
        let rolls = friction > 2.0 / 7.0 * angle.tan();
        let (linear, spin) = if rolls {
            let linear = 5.0 / 7.0 * G * angle.sin();
            (linear, linear / 0.1)
        } else {
            let grip = friction * G * angle.cos();
            (G * angle.sin() - grip, grip * 2.5 / 0.1)
        };
        assert!((speed(&world, ball) - downhill * linear).norm() < 1e-5);
        assert_close(base(&world, ball).velocity.angular.norm(), spin, 1e-4);
    }
}

#[test]
fn a_tall_block_tips_over_when_its_weight_leaves_its_base() {
    // Tres veces más alto que ancho: vuelca a partir de tan(θ) = 1/3.
    let tall = Shape::Box {
        half_size: v(0.1, 0.1, 0.3),
    };
    for (slope, falls) in [(0.32f64, false), (0.35, true)] {
        let (plane, turn, _) = ramp(slope.atan(), 0.0);
        let mut world = world(down());
        world.add_plane(plane, 2.0).unwrap();
        let block = object("block", tall, 1.0, 2.0);
        let block = put(&mut world, block, (turn, plane.normal.get() * 0.3));
        run(&mut world, 3000);
        let up = base(&world, block).orientation.to_rotation() * Vec3::Z;
        assert_eq!(
            up.dot(plane.normal.get()) < 0.9,
            falls,
            "slope {slope}: {up:?}"
        );
    }
}

const UPWARDS: [i32; 10] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];

/// Diez cajas en pila, puestas en el orden de `levels` y cada una apartada una pizca de nada: perfecta, la simetría esconde cuánto se mueven de
/// verdad, y basta otra versión de las funciones de coma flotante para romperla.
fn stack(sweeps: usize, seed: i32, levels: [i32; 10]) -> (World, Vec<(RobotId, Vec3)>) {
    let mut world = World::new(Settings {
        sweeps,
        ..Settings::new(DT)
    })
    .unwrap();
    world.set_gravity(down()).unwrap();
    world.add_plane(Plane::GROUND, 0.5).unwrap();
    let boxes = levels.into_iter().map(|level| {
        let nudge = 1e-13 * f64::from((seed * 31 + level * 17) % 13 - 6);
        let place = v(nudge, -0.7 * nudge, 0.1 + 0.2 * f64::from(level));
        let id = put(&mut world, object("box", CUBE, 1.0, 0.5), (UPRIGHT, place));
        (id, place)
    });
    let boxes = boxes.collect();
    (world, boxes)
}

/// Lo que se ha movido la que más, y la velocidad de la más rápida.
fn unrest(world: &World, boxes: &[(RobotId, Vec3)]) -> (f64, f64) {
    boxes
        .iter()
        .fold((0.0, 0.0), |(moved, fastest), &(id, place)| {
            let away = (base(world, id).position - place).norm();
            (away.max(moved), speed(world, id).norm().max(fastest))
        })
}

#[test]
fn a_stack_of_boxes_stays_still() {
    for seed in 0..2 {
        let (mut world, boxes) = stack(400, seed, UPWARDS);
        let mut overlap = 0.0f64;
        for _ in 0..1000 {
            run(&mut world, 1);
            overlap = overlap.max(world.deepest_overlap());
        }
        let (moved, fastest) = unrest(&world, &boxes);
        assert!(moved < 5e-5, "{moved} m");
        assert!(fastest < 1e-6, "{fastest} m/s");
        assert!(overlap < 1e-5, "{overlap} m of overlap");
        let ground: f64 = world
            .contacts()
            .filter(|c| c.sides[1] == Side::Scenery)
            .map(|c| c.force.z)
            .sum();
        assert_close(ground, 10.0 * G, 1e-3);
    }
}

#[test]
fn a_stack_with_few_sweeps_trembles_but_stands() {
    // Con los repasos de costumbre no da tiempo a que el peso baje por diez cajas. Midiendo cuarenta pilas, la
    // que más se movió lo hizo 0,28 mm; con cuatro veces más repasos, cuatro veces menos o mejor.
    let (mut world, boxes) = stack(100, 0, UPWARDS);
    run(&mut world, 3000);
    let (moved, _) = unrest(&world, &boxes);
    assert!(moved < 1e-3, "{moved} m");
}

#[test]
fn a_stack_is_as_firm_in_whatever_order_it_was_built() {
    // Con pocos repasos, 24 pilas se movieron como mucho 0,28 mm. Repasando los contactos en un solo sentido, en
    // uno de los dos órdenes pasan siempre de un milímetro.
    for levels in [UPWARDS, [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]] {
        let (mut world, boxes) = stack(50, 1, levels);
        run(&mut world, 1000);
        let (moved, _) = unrest(&world, &boxes);
        assert!(moved < 5e-4, "{moved} m");
    }
}

#[test]
fn a_light_box_holds_a_heavy_one() {
    let mut world = world(down());
    world.add_plane(Plane::GROUND, 0.5).unwrap();
    let light = put(
        &mut world,
        object("light", CUBE, 1.0, 0.5),
        (UPRIGHT, v(0.0, 0.0, 0.1)),
    );
    let heavy = put(
        &mut world,
        object("heavy", CUBE, 100.0, 0.5),
        (UPRIGHT, v(0.0, 0.0, 0.3)),
    );
    run(&mut world, 2000);
    assert_close(base(&world, light).position.z, 0.1, 1e-4);
    assert_close(base(&world, heavy).position.z, 0.3, 1e-4);
}

#[test]
fn what_starts_overlapping_comes_apart_without_speed() {
    let mut world = world(Vec3::ZERO);
    let one = put(
        &mut world,
        object("one", BALL, 1.0, 0.5),
        (UPRIGHT, v(0.0, 0.0, 0.0)),
    );
    let other = put(
        &mut world,
        object("other", BALL, 3.0, 0.5),
        (UPRIGHT, v(0.15, 0.0, 0.0)),
    );
    run(&mut world, 1);
    assert_close(world.deepest_overlap(), 0.05, 1e-12);
    // Cada una se aparta según lo que pesa la otra.
    assert_close(base(&world, one).position.x, -0.0375, 1e-9);
    assert_close(base(&world, other).position.x, 0.1625, 1e-9);
    assert!(speed(&world, one).norm() < 1e-12 && speed(&world, other).norm() < 1e-12);
    run(&mut world, 100);
    assert!(world.deepest_overlap() < 1e-9);
    assert_close(base(&world, one).position.x, -0.0375, 1e-9);
}

/// Un brazo que aprieta contra una pared: el par del motor, entre la distancia, es la fuerza.
#[test]
fn a_motor_presses_against_a_wall() {
    let tip = Collider {
        shape: Shape::Sphere { radius: 0.02 },
        pose: Transform::new(Rotation::IDENTITY, v(0.0, 0.0, -0.5)),
        friction: 0.0,
    };
    let mut spec = arm_spec(1);
    spec.links[1].colliders.push(tip);
    let mut world = world(Vec3::ZERO);
    let arm = world.add_robot(Model::new(&spec).unwrap());
    // El brazo cuelga y la punta gira hacia -X, donde está la pared.
    world
        .add_plane(
            Plane {
                normal: UnitVec3::X,
                offset: -0.02,
            },
            0.0,
        )
        .unwrap();
    let joint = world.robot(arm).model().find_link("link 1").unwrap();
    let motor = Motor {
        stall_effort: 100.0,
        free_speed: 50.0,
        stiffness: 40.0,
        damping: 2.0,
        delay: 0.0,
    };
    let physics = JointPhysics {
        motor: Some(motor),
        ..JointPhysics::default()
    };
    let robot = world.robot_mut(arm);
    robot.set_joint(joint, physics).unwrap();
    robot.command(joint, Command::Position(0.3)).unwrap();
    run(&mut world, 2000);
    let robot = world.robot(arm);
    assert_close(robot.state().positions[0], 0.0, 1e-9);
    assert_close(robot.motor_effort(0), 40.0 * 0.3, 1e-6);
    let force = world.contacts().next().unwrap().force;
    assert!((force - v(12.0 / 0.5, 0.0, 0.0)).norm() < 1e-5, "{force:?}");
}

/// Eslabones de medio metro que cuelgan uno de otro, con un cuerpo de un kilo a la mitad.
fn arm_spec(links: usize) -> ModelSpec {
    let bone = RigidInertia::new(1.0, v(0.0, 0.0, -0.25), SymMat3::diagonal(0.02, 0.02, 0.02));
    let mut spec = ModelSpec {
        name: "arm".to_owned(),
        base: BOLTED,
        links: vec![LinkSpec {
            name: "link 0".to_owned(),
            inertia: RigidInertia::ZERO,
            colliders: Vec::new(),
        }],
        joints: Vec::new(),
    };
    for index in 1..=links {
        let drop = if index == 1 { 0.0 } else { -0.5 };
        spec.links.push(LinkSpec {
            name: format!("link {index}"),
            inertia: bone.unwrap(),
            colliders: Vec::new(),
        });
        spec.joints.push(JointSpec {
            name: format!("joint {index}"),
            parent: format!("link {}", index - 1),
            child: format!("link {index}"),
            origin: Transform::new(Rotation::IDENTITY, v(0.0, 0.0, drop)),
            kind: HINGE,
        });
    }
    spec
}

#[test]
fn links_joined_together_do_not_collide_but_the_rest_do() {
    let mut spec = arm_spec(3);
    for link in &mut spec.links {
        let pose = Transform::new(Rotation::IDENTITY, v(0.1, 0.0, -0.1));
        link.colliders.push(Collider {
            pose,
            ..collider(Shape::Sphere { radius: 0.5 }, 0.5)
        });
    }
    let mut world = world(Vec3::ZERO);
    let arm = world.add_robot(Model::new(&spec).unwrap());
    // Plegado sobre sí mismo: todas las bolas se cortan con todas.
    world.robot_mut(arm).state_mut().positions = vec![0.0, 3.0, -3.0];
    run(&mut world, 1);
    let mut pairs: Vec<(usize, usize)> = world
        .contacts()
        .map(|c| {
            let index = |side: Side| match side {
                Side::Link { link, .. } => link.index(),
                Side::Scenery => usize::MAX,
            };
            let (a, b) = (index(c.sides[0]), index(c.sides[1]));
            (a.min(b), a.max(b))
        })
        .collect();
    pairs.sort_unstable();
    assert_eq!(pairs, [(0, 2), (0, 3), (1, 3)]);
}

#[test]
fn fast_things_meet_in_the_middle_of_a_step() {
    let mut world = World::new(Settings::new(0.01)).unwrap();
    let mut shoot = |start: f64, speed: f64| {
        let id = put(
            &mut world,
            object("ball", BALL, 1.0, 0.0),
            (UPRIGHT, v(start, 0.0, 0.0)),
        );
        let base = world.robot_mut(id).state_mut().base.as_mut().unwrap();
        base.velocity.linear = v(speed, 0.0, 0.0);
        id
    };
    let (left, right) = (shoot(-0.9, 100.0), shoot(0.9, -100.0));
    assert!((world.robot_mut(left).momentum().unwrap().linear - v(100.0, 0.0, 0.0)).norm() < 1e-12);
    run(&mut world, 5);
    assert_close(base(&world, left).position.x, -0.1, 1e-9);
    assert_close(base(&world, right).position.x, 0.1, 1e-9);
}

#[test]
fn a_spinning_stick_does_not_skip_a_post() {
    // La punta va a 50 m/s: medio metro por paso, con una bola de 10 cm de radio en medio.
    let mut world = World::new(Settings::new(0.01)).unwrap();
    let stick = Shape::Capsule {
        radius: 0.02,
        half_length: 1.0,
    };
    let stick = put(
        &mut world,
        object("stick", stick, 1.0, 0.0),
        (UPRIGHT, Vec3::ZERO),
    );
    let base = world.robot_mut(stick).state_mut().base.as_mut().unwrap();
    base.velocity.angular = v(0.0, 50.0, 0.0);
    // A 0,25 radianes de la punta.
    let post = Transform::new(Rotation::from_axis_angle(UnitVec3::Y, 0.25), Vec3::ZERO)
        * Transform::new(Rotation::IDENTITY, v(0.0, 0.0, 0.95));
    world
        .add_obstacle(Collider {
            pose: post,
            ..collider(BALL, 0.0)
        })
        .unwrap();
    run(&mut world, 1);
    assert_eq!(world.contacts().count(), 1);
    let force = world.contacts().next().unwrap().force;
    assert!(force.norm() > 1.0, "it did not notice the post");
}

/// Sacar a un robot del suelo no puede meter una articulación más allá de su tope: sube entero.
#[test]
fn leaving_the_ground_respects_the_stops() {
    let foot = LinkSpec {
        name: "foot".to_owned(),
        inertia: solid(BALL, 1.0),
        colliders: vec![collider(BALL, 0.0)],
    };
    let limits = JointLimits::new(0.0, 0.5);
    let model = Model::new(&ModelSpec {
        name: "hopper".to_owned(),
        base: Base::Floating,
        links: vec![
            LinkSpec {
                name: "body".to_owned(),
                inertia: solid(CUBE, 5.0),
                colliders: Vec::new(),
            },
            foot,
        ],
        joints: vec![JointSpec {
            name: "leg".to_owned(),
            parent: "body".to_owned(),
            child: "foot".to_owned(),
            origin: Transform::new(Rotation::IDENTITY, v(0.0, 0.0, -0.5)),
            // Encoge hacia arriba, y ya está encogida del todo.
            kind: JointKind::Prismatic {
                axis: -UnitVec3::Z,
                limits,
            },
        }],
    })
    .unwrap();
    let mut world = world(Vec3::ZERO);
    world.add_plane(Plane::GROUND, 0.0).unwrap();
    let hopper = put(&mut world, model, (UPRIGHT, v(0.0, 0.0, 0.55)));
    run(&mut world, 1);
    assert_close(world.deepest_overlap(), 0.05, 1e-12);
    assert_close(base(&world, hopper).position.z, 0.6, 1e-9);
    assert_close(world.robot(hopper).state().positions[0], 0.0, 1e-9);
    assert!(speed(&world, hopper).norm() < 1e-12);
}

#[test]
fn a_joint_that_cannot_move_that_way_is_left_alone() {
    // Un carro en un raíl apoyado en una pared: empujarlo hacia ella no lo mueve. El raíl, a lo largo de las dos
    // direcciones de la pared.
    for axis in [UnitVec3::Z, UnitVec3::Y] {
        let fall = axis.get() * -G;
        let mut world = world(fall);
        let mut spec = arm_spec(1);
        let limits = JointLimits::UNLIMITED;
        spec.joints[0].kind = JointKind::Prismatic { axis, limits };
        spec.links[1].colliders.push(collider(BALL, 0.5));
        let cart = world.add_robot(Model::new(&spec).unwrap());
        world.add_plane(wall(UnitVec3::X, -0.1), 0.5).unwrap();
        run(&mut world, 100);
        assert_close(world.robot(cart).state().velocities[0], -G * 0.1, 1e-9);
        assert_eq!(world.contacts().count(), 0);
    }
}

fn wall(normal: UnitVec3, offset: f64) -> Plane {
    Plane { normal, offset }
}

#[test]
fn a_piston_lands_on_rough_ground() {
    // No puede moverse de lado, así que el rozamiento no tiene nada que hacer.
    let mut world = world(down());
    let mut spec = arm_spec(1);
    spec.joints[0].kind = SLIDER;
    spec.links[1].colliders.push(collider(BALL, 0.5));
    let piston = world.add_robot(Model::new(&spec).unwrap());
    world.add_plane(wall(UnitVec3::Z, -0.15), 0.5).unwrap();
    run(&mut world, 1000);
    let state = world.robot(piston).state();
    assert_close(state.positions[0], -0.05, 1e-9);
    assert_close(state.velocities[0], 0.0, 1e-9);
    assert!(world.residual() <= world.settings().tolerance);
}

#[test]
fn a_floor_can_face_anywhere() {
    for normal in [UnitVec3::X, UnitVec3::Y, UnitVec3::Z] {
        let along = v(normal.get().y, normal.get().z, normal.get().x);
        let mut world = world(normal.get() * -G);
        world.add_plane(wall(normal, 0.0), 0.5).unwrap();
        let start = normal.get() * 0.1;
        let block = put(&mut world, object("b", CUBE, 1.0, 0.5), (UPRIGHT, start));
        let base_state = world.robot_mut(block).state_mut().base.as_mut().unwrap();
        base_state.velocity.linear = along;
        run(&mut world, 1000);
        // v² / 2 μ g, con medio paso de más o de menos.
        let moved = base(&world, block).position - start;
        assert_close(moved.dot(along), 1.0 / G, 1e-3);
        assert!((moved - along * moved.dot(along)).norm() < 1e-3);
        assert!(speed(&world, block).norm() < 1e-9);
    }
}

#[test]
fn holding_still_is_noticed_as_solved() {
    // Con el rozamiento trabajando en cualquier dirección, los repasos se acaban porque ya nada cambia.
    for heading in [0.0, 0.8, 2.0, 4.0] {
        let (plane, turn, _) = ramp(0.3, heading);
        let mut world = world(down());
        world.add_plane(plane, 0.5).unwrap();
        let start = plane.normal.get() * 0.1;
        put(&mut world, object("b", CUBE, 1.0, 0.5), (turn, start));
        run(&mut world, 1000);
        assert!(world.residual() <= world.settings().tolerance);
    }
}

/// Un cuerpo con una pata que cae torcido, con sus topes y su rozamiento, mientras tiran de él. Todo lo que es
/// masa o fuerza va multiplicado por `scale`.
fn tumble(scale: f64) -> (World, RobotId) {
    let hinge = JointKind::Revolute {
        axis: UnitVec3::Y,
        limits: JointLimits::new(-0.3, 0.2),
    };
    let link = |name: &str, shape, mass| LinkSpec {
        name: name.to_owned(),
        inertia: solid(shape, mass * scale),
        colliders: vec![collider(shape, 0.5)],
    };
    let leg = Shape::Capsule {
        radius: 0.03,
        half_length: 0.1,
    };
    let model = Model::new(&ModelSpec {
        name: "tumble".to_owned(),
        base: Base::Floating,
        links: vec![link("body", CUBE, 1.0), link("leg", leg, 0.3)],
        joints: vec![JointSpec {
            name: "hip".to_owned(),
            parent: "body".to_owned(),
            child: "leg".to_owned(),
            origin: Transform::new(Rotation::IDENTITY, v(0.0, 0.0, -0.2)),
            kind: hinge,
        }],
    })
    .unwrap();
    let mut world = world(down());
    world.add_plane(Plane::GROUND, 0.5).unwrap();
    let turn = UnitQuat::from_rotation_vector(v(0.3, 0.4, 0.1));
    let id = put(&mut world, model, (turn, v(0.0, 0.0, 0.4)));
    let robot = world.robot_mut(id);
    // Empieza más allá de su tope, para que también haya posiciones que arreglar.
    robot.state_mut().positions[0] = 0.25;
    let physics = JointPhysics {
        friction: 0.05 * scale,
        damping: 0.01 * scale,
        ..JointPhysics::default()
    };
    let (body, leg) = (LinkId::BASE, robot.model().find_link("leg").unwrap());
    robot.set_joint(leg, physics).unwrap();
    let pull = Pull {
        link: body,
        point: v(0.1, 0.0, 0.1),
        target: v(0.5, 0.3, 0.3),
        stiffness: 20.0 * scale,
        damping: 2.0 * scale,
        limit: 5.0 * scale,
    };
    robot.set_pull(Some(pull)).unwrap();
    (world, id)
}

#[test]
fn only_the_proportions_of_the_masses_matter() {
    // Multiplicar por una potencia de cuatro no redondea nada, ni en las raíces: tiene que salir igual bit a
    // bit, también lo que se tarda en resolver cada paso. Nada puede comparar kilos con metros por segundo.
    let big = 4.0f64.powi(20);
    let mut worlds = [1.0, big, big.recip()].map(tumble);
    let mut touched = 0;
    for step in 0..1500 {
        for (world, _) in &mut worlds {
            world.step().unwrap();
        }
        let [usual, others @ ..] = &worlds;
        touched += usual.0.contacts().count();
        for other in others {
            let states = [usual, other].map(|(world, id)| world.robot(*id).state());
            assert_eq!(states[0], states[1], "step {step}");
            assert_eq!(usual.0.residual(), other.0.residual(), "step {step}");
        }
    }
    assert!(touched > 1000);
}

#[test]
fn far_things_are_not_contacts() {
    // Se acerca diez milímetros por paso: a veinte no cuenta, y a doce sí.
    let margin = Settings::new(DT).margin;
    let fast = Some(v(0.0, 0.0, -10.0));
    let cases = [
        (None, margin + 1e-3, 0),
        (None, margin - 1e-3, 1),
        (fast, 0.02, 0),
        (fast, 0.012, 1),
    ];
    let slab = Collider {
        shape: Shape::Box {
            half_size: v(5.0, 5.0, 0.5),
        },
        pose: Transform::new(Rotation::IDENTITY, v(0.0, 0.0, -0.5)),
        friction: 0.5,
    };
    // Una bola enorme: lo que mide no puede contar como velocidad.
    let ball = Shape::Sphere { radius: 3.0 };
    for (velocity, gap, count) in cases {
        for solid in [false, true] {
            let mut world = world(Vec3::ZERO);
            if solid {
                world.add_obstacle(slab).unwrap();
            } else {
                world.add_plane(Plane::GROUND, 0.5).unwrap();
            }
            let place = (UPRIGHT, v(0.0, 0.0, 3.0 + gap));
            let id = put(&mut world, object("ball", ball, 1.0, 0.5), place);
            let base = world.robot_mut(id).state_mut().base.as_mut().unwrap();
            base.velocity.linear = velocity.unwrap_or(Vec3::ZERO);
            run(&mut world, 1);
            assert_eq!(world.contacts().count(), count, "{velocity:?} {gap}");
        }
    }
}

#[test]
fn obstacles_are_the_things_that_do_not_move() {
    let mut world = world(Vec3::ZERO);
    let posts = [0.2, 0.7].map(|friction| collider(CUBE, friction));
    world.add_obstacle(posts[0]).unwrap();
    world.add_robot(object("ball", BALL, 1.0, 0.5));
    world.add_obstacle(posts[1]).unwrap();
    assert_eq!(world.obstacles().collect::<Vec<_>>(), posts);
}

#[test]
fn a_failed_step_moves_nobody() {
    let mut world = world(down());
    let good = put(
        &mut world,
        object("good", BALL, 1.0, 0.5),
        (UPRIGHT, Vec3::ZERO),
    );
    let bad = put(
        &mut world,
        object("bad", BALL, 1.0, 0.5),
        (UPRIGHT, v(1.0, 0.0, 0.0)),
    );
    run(&mut world, 3);
    let before: Vec<State> = [good, bad]
        .map(|id| world.robot(id).state().clone())
        .to_vec();
    world.robot_mut(bad).external_mut()[0] = ForceVec::new(Vec3::ZERO, v(f64::NAN, 0.0, 0.0));
    let error = world.step().unwrap_err();
    assert_eq!(
        error.to_string(),
        "step 3 failed in \"bad\": the external force of link \"bad\" is not finite"
    );
    assert_eq!(*world.robot(good).state(), before[0]);
    assert_eq!(*world.robot(bad).state(), before[1]);
    // Y se puede seguir.
    world.robot_mut(bad).external_mut()[0] = ForceVec::ZERO;
    run(&mut world, 1);
    assert_eq!(world.steps(), 4);
}

#[test]
fn scenery_has_to_make_sense() {
    let mut world = world(Vec3::ZERO);
    let nowhere = Transform::new(Rotation::IDENTITY, v(f64::NAN, 0.0, 0.0));
    let shape = Shape::Sphere { radius: -1.0 };
    for bad in [
        collider(BALL, -0.1),
        collider(BALL, f64::NAN),
        collider(shape, 0.5),
        Collider {
            pose: nowhere,
            ..collider(BALL, 0.5)
        },
    ] {
        assert_eq!(world.add_obstacle(bad), Err(WorldError::InvalidObstacle));
    }
    let far = Plane {
        normal: UnitVec3::Z,
        offset: f64::INFINITY,
    };
    assert_eq!(world.add_plane(far, 0.5), Err(WorldError::InvalidObstacle));
    for friction in [-0.1, f64::INFINITY] {
        let result = world.add_plane(Plane::GROUND, friction);
        assert_eq!(result, Err(WorldError::InvalidObstacle));
    }
    assert_eq!(
        world.set_gravity(v(0.0, f64::NAN, 0.0)),
        Err(WorldError::InvalidGravity)
    );
    assert_eq!(world.gravity(), Vec3::ZERO);
}

#[test]
fn the_order_of_building_does_not_matter() {
    let build = |ground_first: bool| {
        let mut world = world(down());
        if ground_first {
            world.add_plane(Plane::GROUND, 0.5).unwrap();
        }
        let ball = put(
            &mut world,
            object("ball", BALL, 1.0, 0.5),
            (UPRIGHT, v(0.0, 0.0, 0.2)),
        );
        if !ground_first {
            world.add_plane(Plane::GROUND, 0.5).unwrap();
        }
        run(&mut world, 300);
        base(&world, ball)
    };
    assert_eq!(build(true), build(false));
}

fn shape() -> impl Strategy<Value = Shape> {
    let size = 0.05..0.3f64;
    prop_oneof![
        size.clone().prop_map(|radius| Shape::Sphere { radius }),
        (size.clone(), size.clone()).prop_map(|(radius, half_length)| Shape::Capsule {
            radius,
            half_length
        }),
        (size.clone(), size.clone(), size).prop_map(|(x, y, z)| Shape::Box {
            half_size: v(x, y, z)
        }),
    ]
}

/// Un cuerpo cerca del origen que va, más o menos, hacia él.
fn thrown() -> impl Strategy<Value = (Shape, f64, f64, FloatingBase)> {
    (
        shape(),
        0.5..5.0f64,
        0.0..1.0f64,
        vec3(3.0),
        vec3(0.6),
        vec3(5.0),
        vec3(1.0),
    )
        .prop_map(|(shape, mass, friction, turn, position, angular, nudge)| {
            let orientation = UnitQuat::from_rotation_vector(turn);
            let linear = orientation
                .to_rotation()
                .inverse_mul(position * -3.0 + nudge);
            let velocity = MotionVec::new(angular, linear);
            (
                shape,
                mass,
                friction,
                FloatingBase {
                    orientation,
                    position,
                    velocity,
                },
            )
        })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(300))]

    /// Cuerpos que se dan golpes sin nada que los empuje: la cantidad de movimiento no cambia y la energía
    /// solo puede bajar.
    #[test]
    fn collisions_keep_momentum_and_never_add_energy(bodies in prop::collection::vec(thrown(), 2..5)) {
        let mut world = World::new(Settings::new(DT / 4.0)).unwrap();
        let ids: Vec<RobotId> = bodies
            .into_iter()
            .map(|(shape, mass, friction, base)| {
                let id = world.add_robot(object("body", shape, mass, friction));
                world.robot_mut(id).state_mut().base = Some(base);
                id
            })
            .collect();
        let totals = |world: &mut World| {
            let (mut momentum, mut energy) = (ForceVec::ZERO, 0.0);
            for &id in &ids {
                momentum += world.robot_mut(id).momentum().unwrap();
                energy += world.robot_mut(id).energy(Vec3::ZERO).unwrap().kinetic;
            }
            (momentum, energy)
        };
        let (start, mut before) = totals(&mut world);
        // Los que empiezan metidos unos en otros se apartan de golpe, y eso cambia el momento angular.
        world.step().unwrap();
        prop_assume!(world.deepest_overlap() == 0.0);
        for _ in 0..800 {
            world.step().unwrap();
            let (_, energy) = totals(&mut world);
            // Girar dando tumbos gana energía por el paso (ADR 0007): como mucho, el cuadrado de lo que se
            // gira en uno. Lo demás es lo que se deja sin resolver en un golpe.
            let spin = |id: &RobotId| base(&world, *id).velocity.angular.norm();
            let turned = ids.iter().map(spin).fold(0.0, f64::max) * DT / 4.0;
            let most = before * (1.0 + turned * turned + 1e-5) + 1e-9;
            prop_assert!(energy <= most, "{before} -> {energy}, turning {turned}");
            before = energy;
            for contact in world.contacts() {
                let normal = contact.contact.normal.get();
                let press = contact.force.dot(normal);
                prop_assert!(press >= 0.0);
                let slide = (contact.force - normal * press).norm();
                prop_assert!(slide <= press + 1e-9);
            }
            // Dos cajas que se van a dar esquina con arista pueden no verse hasta el paso siguiente
            // (ADR 0009): lo que se acercan en uno, a menos de 12 m/s entre las dos.
            prop_assert!(world.deepest_overlap() < 3e-3, "{}", world.deepest_overlap());
        }
        let (end, _) = totals(&mut world);
        let error = end - start;
        prop_assert!(error.linear.norm() < 1e-9, "{error:?}");
        prop_assert!(error.angular.norm() < 0.02, "{error:?}");
    }
}

#[test]
fn a_chain_with_no_shapes_touches_nothing() {
    let mut world = world(down());
    world.add_plane(Plane::GROUND, 0.5).unwrap();
    let model = chain(Base::Floating, solid(BALL, 1.0), &[]);
    let ghost = put(&mut world, model, (UPRIGHT, Vec3::ZERO));
    run(&mut world, 100);
    assert!(base(&world, ghost).position.z < -0.04);
}

/// Una varilla suelta que toca el suelo con la punta y se inclina hacia donde resbala: el rozamiento, al
/// tirar de la punta, la hace girar y la levanta.
#[test]
fn a_leaning_rod_that_slides_is_solved() {
    let (mass, half) = (1.0, 0.5);
    let across = mass * half * half / 3.0;
    let inertia =
        RigidInertia::new(mass, Vec3::ZERO, SymMat3::diagonal(across, across, 1e-4)).unwrap();
    let mut spinning = 0;
    for friction in [0.3, 0.8, 1.5, 3.0] {
        for degrees in (-80..=80).step_by(5) {
            for (speed, heading) in [(-3.0, 0.0), (3.0, 0.0), (-3.0, 0.7), (3.0, 0.7)] {
                let lean = f64::from(degrees).to_radians();
                let model = Model::new(&ModelSpec {
                    name: "rod".to_owned(),
                    base: Base::Floating,
                    links: vec![LinkSpec {
                        name: "rod".to_owned(),
                        inertia,
                        colliders: vec![Collider {
                            shape: Shape::Sphere { radius: 0.01 },
                            pose: Transform::new(Rotation::IDENTITY, Vec3::Z * -half),
                            friction,
                        }],
                    }],
                    joints: vec![],
                })
                .unwrap();
                let mut world = World::new(Settings::new(1e-3)).unwrap();
                world.set_gravity(Vec3::Z * -9.81).unwrap();
                world.add_plane(Plane::GROUND, friction).unwrap();
                let id = world.add_robot(model);
                let base = world.robot_mut(id).state_mut().base.as_mut().unwrap();
                // Mirando a los ejes del mundo y torcido, para que las dos direcciones de deslizar se mezclen.
                let facing = UnitQuat::from_rotation_vector(Vec3::Z * heading);
                let along = facing.to_rotation() * Vec3::X;
                base.orientation = facing * UnitQuat::from_rotation_vector(Vec3::Y * lean);
                base.position = Vec3::Z * (half * lean.cos() + 0.01);
                // Hacia abajo y de lado, en los ejes del cuerpo.
                let falling = along * speed - Vec3::Z;
                base.velocity.linear = base.orientation.to_rotation().inverse() * falling;
                world.step().unwrap();
                assert!(
                    world.residual() <= 1e-10,
                    "{friction} {degrees} {speed} {heading}: {:e}",
                    world.residual()
                );
                // La punta no entra en el suelo, y si resbala, el rozamiento es el que toca y la frena.
                let contact = world.contacts().next().unwrap();
                let base = world.robot(id).state().base.unwrap();
                let turn = base.orientation.to_rotation();
                let tip = turn * base.velocity.velocity_at(Vec3::Z * -half);
                let slip = tip + (turn * base.velocity.angular).cross(Vec3::Z * -0.01);
                let (force, pull) = (contact.force, contact.force.dot(along));
                let slip = slip.dot(along);
                assert!(force.z >= 0.0 && tip.z > -0.02, "{force:?} {tip:?}");
                assert!(pull.abs() <= friction * force.z * (1.0 + 1e-9));
                if slip.abs() > 0.05 && force.z > 0.0 {
                    assert!((pull + slip.signum() * friction * force.z).abs() < 1e-6 * force.z);
                    spinning += 1;
                }
            }
        }
    }
    assert!(spinning > 100, "{spinning}");
}
