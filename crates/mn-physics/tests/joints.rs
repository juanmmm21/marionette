//! Motores, rozamiento y topes, contra lo que se sabe escribir a mano.
#![allow(clippy::unwrap_used)]

mod common;

use std::f64::consts::{FRAC_PI_2, TAU};

use common::{BOLTED, HINGE, Scene, Solo, body, chain, scene};
use mn_math::{MotionVec, RigidInertia, UnitVec3, Vec3};
use mn_model::{Base, JointKind, JointLimits, LinkId, Model};
use mn_physics::{
    Acceleration, Command, Dynamics, Efforts, JointPhysics, Loads, MassMatrix, Motor, Settings,
    WorldError,
};
use proptest::prelude::*;

const G: f64 = 9.81;
const DT: f64 = 1e-3;
const RAIL: JointKind = JointKind::Prismatic {
    axis: UnitVec3::X,
    limits: JointLimits::UNLIMITED,
};
const MOTOR: Motor = Motor {
    stall_effort: 4.0,
    free_speed: 5.0,
    stiffness: 0.0,
    damping: 0.0,
    delay: 0.0,
};

/// Un carro de dos kilos en un raíl horizontal.
fn cart(kind: JointKind) -> Model {
    let cart = body(2.0, Vec3::ZERO, 0.1);
    chain(
        BOLTED,
        RigidInertia::ZERO,
        &[("cart", kind, Vec3::ZERO, cart)],
    )
}

/// Dos kilos a medio metro del eje: `I = 0,6`.
fn pendulum(limits: JointLimits) -> Model {
    let bob = body(2.0, Vec3::Z * -0.5, 0.1);
    let kind = JointKind::Revolute {
        axis: UnitVec3::Y,
        limits,
    };
    chain(
        BOLTED,
        RigidInertia::ZERO,
        &[("bob", kind, Vec3::ZERO, bob)],
    )
}

/// El eslabón `index`, contando la base.
fn link(model: &Model, index: usize) -> LinkId {
    model.find_link(&model.links()[index].name).unwrap()
}

/// Un robot de una articulación con estas propiedades.
fn single(model: Model, physics: JointPhysics, timestep: f64) -> Solo {
    let joint = link(&model, 1);
    let mut simulation = Solo::new(model, Settings::new(timestep)).unwrap();
    simulation.set_joint(joint, physics).unwrap();
    simulation
}

fn command(simulation: &mut Solo, command: Command) {
    let joint = link(simulation.model(), 1);
    simulation.command(joint, command).unwrap();
}

fn run(simulation: &mut Solo, steps: usize) {
    let loads = Loads::new(simulation.model(), Vec3::Z * -G);
    let efforts = vec![0.0; simulation.model().coordinate_count()];
    for _ in 0..steps {
        simulation.step(&loads, &efforts).unwrap();
        assert!(simulation.residual() <= simulation.settings().tolerance);
    }
}

fn position(simulation: &Solo) -> f64 {
    simulation.state().positions[0]
}

fn velocity(simulation: &Solo) -> f64 {
    simulation.state().velocities[0]
}

#[track_caller]
fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} != {expected}"
    );
}

#[test]
fn damping_slows_down_by_the_same_fraction_every_step() {
    let physics = JointPhysics {
        damping: 3.0,
        ..JointPhysics::default()
    };
    // Estable también con un paso diez veces más largo que lo que tarda en frenar.
    for timestep in [DT, 7.0] {
        let mut simulation = single(cart(RAIL), physics, timestep);
        simulation.state_mut().velocities[0] = 2.0;
        run(&mut simulation, 50);
        let expected = 2.0 / (1.0 + timestep * 3.0 / 2.0f64).powi(50);
        assert_close(velocity(&simulation), expected, 1e-13);
    }
}

#[test]
fn dry_friction_stops_a_cart_where_it_should_and_keeps_it_there() {
    let physics = JointPhysics {
        friction: 1.0,
        ..JointPhysics::default()
    };
    for direction in [1.0, -1.0] {
        let mut simulation = single(cart(RAIL), physics, DT);
        simulation.state_mut().velocities[0] = direction;
        run(&mut simulation, 1000);
        // A 0,5 m/s², a mitad de velocidad tras un segundo.
        assert_close(velocity(&simulation), direction * 0.5, 1e-12);
        run(&mut simulation, 1001);
        assert_eq!(velocity(&simulation), 0.0);
        // v²/2a, menos v·dt/2 por usar la velocidad nueva en cada paso.
        assert_close(position(&simulation), direction * (1.0 - 0.5 * DT), 1e-12);
        let stopped = position(&simulation);
        run(&mut simulation, 1000);
        assert_eq!(position(&simulation), stopped);
    }
}

#[test]
fn dry_friction_holds_a_pendulum_up_to_its_limit() {
    // El peso tira con 2·g·0,5·sen(θ).
    let angle = 0.3f64;
    let pull = G * angle.sin();
    for (friction, holds) in [(pull * 1.001, true), (pull * 0.999, false)] {
        let physics = JointPhysics {
            friction,
            ..JointPhysics::default()
        };
        let mut simulation = single(pendulum(JointLimits::UNLIMITED), physics, DT);
        simulation.state_mut().positions[0] = angle;
        run(&mut simulation, 2000);
        assert_eq!(
            position(&simulation) == angle,
            holds,
            "{}",
            position(&simulation)
        );
    }
}

/// `v = v₀ (1 − e^(−t/τ))`, con `τ = m v₀ / F`.
#[test]
fn a_motor_reaches_its_free_speed_as_a_real_one_does() {
    let physics = JointPhysics {
        motor: Some(MOTOR),
        ..JointPhysics::default()
    };
    let error = |timestep: f64| {
        let mut simulation = single(cart(RAIL), physics, timestep);
        command(&mut simulation, Command::Effort(100.0));
        run(&mut simulation, (2.0 / timestep).round() as usize);
        let expected = MOTOR.free_speed * (1.0 - (-2.0f64 / 2.5).exp());
        (velocity(&simulation) - expected).abs()
    };
    let (coarse, fine) = (error(DT), error(DT / 2.0));
    assert!(fine < 1e-3, "off by {fine}");
    assert_close(coarse / fine, 2.0, 0.05);

    let mut simulation = single(cart(RAIL), physics, DT);
    command(&mut simulation, Command::Effort(100.0));
    run(&mut simulation, 100_000);
    assert_close(velocity(&simulation), MOTOR.free_speed, 1e-9);
}

#[test]
fn a_motor_gives_what_its_speed_allows() {
    let physics = JointPhysics {
        motor: Some(MOTOR),
        ..JointPhysics::default()
    };
    // Pide, velocidad, da. Con un carro de mil toneladas la velocidad no cambia en el paso.
    let heavy = body(1e6, Vec3::ZERO, 0.1);
    let model = chain(
        BOLTED,
        RigidInertia::ZERO,
        &[("cart", RAIL, Vec3::ZERO, heavy)],
    );
    for (asked, speed, given) in [
        (3.0, 0.0, 3.0),
        (9.0, 0.0, 4.0),
        (9.0, 2.5, 2.0),
        (1.0, 2.5, 1.0),
        (9.0, 5.0, 0.0),
        (9.0, 7.5, -2.0),
        (9.0, 20.0, -4.0),
        // Al frenar, todo su par.
        (-9.0, 2.5, -4.0),
        (-9.0, -2.5, -2.0),
        (-9.0, -7.5, 2.0),
        (9.0, -2.5, 4.0),
    ] {
        let mut simulation = single(model.clone(), physics, DT);
        simulation.state_mut().velocities[0] = speed;
        command(&mut simulation, Command::Effort(asked));
        run(&mut simulation, 1);
        assert_close(simulation.motor_effort(0), given, 1e-8);
        // Y es lo que de verdad se ha empujado. A 1e6 kg, el redondeo de la velocidad se nota más.
        let pushed = (velocity(&simulation) - speed) * 1e6 / DT;
        assert_close(pushed, given, 1e-5);
    }
}

#[test]
fn a_motor_that_is_off_does_not_brake() {
    let physics = JointPhysics {
        motor: Some(MOTOR),
        ..JointPhysics::default()
    };
    let mut simulation = single(cart(RAIL), physics, DT);
    simulation.state_mut().velocities[0] = 8.0;
    run(&mut simulation, 100);
    assert_eq!(velocity(&simulation), 8.0);
    command(&mut simulation, Command::Effort(0.0));
    run(&mut simulation, 100);
    assert!(velocity(&simulation) < 8.0);
}

#[test]
fn a_rotor_adds_its_inertia_and_its_energy() {
    let physics = JointPhysics {
        reflected_inertia: 3.0,
        ..JointPhysics::default()
    };
    let mut simulation = single(cart(RAIL), physics, DT);
    let loads = Loads::new(simulation.model(), Vec3::ZERO);
    simulation.step(&loads, &[10.0]).unwrap();
    assert_close(velocity(&simulation), 10.0 / 5.0 * DT, 1e-15);
    simulation.state_mut().velocities[0] = 2.0;
    let energy = simulation.energy(Vec3::ZERO).unwrap();
    assert_close(energy.kinetic, 0.5 * 5.0 * 4.0, 1e-13);
}

#[test]
fn a_stop_ends_the_motion_without_a_bounce() {
    // El peso lo lleva hacia cero, así que contra el tope se queda.
    let mut simulation = single(
        pendulum(JointLimits::new(0.2, 2.0)),
        JointPhysics::default(),
        DT,
    );
    simulation.state_mut().positions[0] = 1.0;
    let mut arrived = false;
    for _ in 0..2000 {
        run(&mut simulation, 1);
        let now = position(&simulation);
        assert!(now >= 0.2);
        // Llega con la velocidad justa para el paso, así que el último bit puede no coincidir.
        let there = now - 0.2 <= f64::EPSILON;
        assert!(!arrived || there, "it bounced to {now}");
        arrived = there;
    }
    assert!(arrived);
    // El tope quita justo la velocidad que sobra.
    assert_close(velocity(&simulation), 0.0, 1e-12);
}

#[test]
fn a_joint_put_beyond_its_stop_comes_back_without_speed() {
    let limits = JointLimits::new(-0.5, 0.5);
    let kind = JointKind::Prismatic {
        axis: UnitVec3::X,
        limits,
    };
    for side in [1.0, -1.0] {
        let mut simulation = single(cart(kind), JointPhysics::default(), DT);
        simulation.state_mut().positions[0] = side * 0.8;
        simulation.state_mut().velocities[0] = side;
        run(&mut simulation, 1);
        assert_eq!(position(&simulation), side * 0.5);
        assert_close(velocity(&simulation), 0.0, 1e-15);
    }
}

#[test]
fn a_stop_that_is_no_longer_needed_lets_go() {
    // Dos carros de un kilo, el segundo subido al primero, y cada uno más allá de su tope. Traer el segundo a su
    // sitio se apoya en el primero y lo lleva más adentro del suyo: ese tope no tiene que empujar nada.
    let out = 0.01;
    let rail = |lower, upper| JointKind::Prismatic {
        axis: UnitVec3::X,
        limits: JointLimits::new(lower, upper),
    };
    let weight = body(1.0, Vec3::ZERO, 0.1);
    let model = chain(
        BOLTED,
        RigidInertia::ZERO,
        &[
            ("first", rail(0.0, f64::INFINITY), Vec3::ZERO, weight),
            ("second", rail(f64::NEG_INFINITY, 0.0), Vec3::ZERO, weight),
        ],
    );
    let mut simulation = Solo::new(model, Settings::new(DT)).unwrap();
    simulation
        .state_mut()
        .positions
        .copy_from_slice(&[-out, 4.0 * out]);
    run(&mut simulation, 1);
    // El centro de masas no se mueve: −1 + 4/2 = 1.
    assert_close(simulation.state().positions[0], out, 1e-12);
    assert_close(simulation.state().positions[1], 0.0, 1e-12);
    assert!(
        simulation
            .state()
            .velocities
            .iter()
            .all(|v| v.abs() < 1e-12)
    );
}

/// Un lazo de posición sobre un carro es un muelle con amortiguador: su solución es de libro.
#[test]
fn a_position_loop_moves_a_cart_like_a_spring() {
    let motor = Motor {
        stall_effort: 1e6,
        free_speed: f64::INFINITY,
        stiffness: 200.0,
        damping: 8.0,
        delay: 0.0,
    };
    let physics = JointPhysics {
        motor: Some(motor),
        ..JointPhysics::default()
    };
    let (time, target) = (0.5f64, 0.3);
    let decay = motor.damping / (2.0 * 2.0);
    let frequency = (motor.stiffness / 2.0 - decay * decay).sqrt();
    let (sin, cos) = (frequency * time).sin_cos();
    let expected = target * (1.0 - (-decay * time).exp() * (cos + decay / frequency * sin));
    let error = |timestep: f64| {
        let mut simulation = single(cart(RAIL), physics, timestep);
        command(&mut simulation, Command::Position(target));
        run(&mut simulation, (time / timestep).round() as usize);
        (position(&simulation) - expected).abs()
    };
    let (coarse, fine) = (error(DT / 2.0), error(DT / 4.0));
    assert!(fine < 1e-3, "off by {fine}");
    assert_close(coarse / fine, 2.0, 0.1);
}

#[test]
fn a_position_loop_sags_with_the_weight() {
    let motor = Motor {
        stall_effort: 50.0,
        stiffness: 100.0,
        damping: 10.0,
        ..MOTOR
    };
    let physics = JointPhysics {
        motor: Some(motor),
        ..JointPhysics::default()
    };
    let mut simulation = single(pendulum(JointLimits::UNLIMITED), physics, DT);
    command(&mut simulation, Command::Position(FRAC_PI_2));
    run(&mut simulation, 10_000);
    let rest = position(&simulation);
    assert_close(100.0 * (FRAC_PI_2 - rest), G * rest.sin(), 1e-9);
    assert_close(simulation.motor_effort(0), G * rest.sin(), 1e-9);
}

#[test]
fn an_order_arrives_late_by_its_delay() {
    let motor = Motor {
        delay: 0.0051,
        ..MOTOR
    };
    let physics = JointPhysics {
        motor: Some(motor),
        ..JointPhysics::default()
    };
    let mut simulation = single(cart(RAIL), physics, DT);
    // Una orden de un paso: tiene que notarse un paso, cinco después.
    command(&mut simulation, Command::Effort(1.0));
    run(&mut simulation, 1);
    command(&mut simulation, Command::Effort(0.0));
    let mut efforts = vec![simulation.motor_effort(0)];
    for _ in 0..9 {
        run(&mut simulation, 1);
        efforts.push(simulation.motor_effort(0));
    }
    let expected = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    assert_eq!(efforts, expected);
}

#[test]
fn starting_over_forgets_everything_but_the_motors() {
    let motor = Motor {
        delay: 0.003,
        stiffness: 50.0,
        ..MOTOR
    };
    let physics = JointPhysics {
        motor: Some(motor),
        friction: 0.1,
        ..JointPhysics::default()
    };
    let limits = JointLimits::UNLIMITED;
    let arm = |base| {
        let link = body(1.0, Vec3::X * 0.2, 0.1);
        let kind = JointKind::Revolute {
            axis: UnitVec3::Y,
            limits,
        };
        chain(base, link, &[("arm", kind, Vec3::X * 0.3, link)])
    };
    for base in [BOLTED, Base::Floating] {
        let mut simulation = single(arm(base), physics, DT);
        let first = |simulation: &mut Solo| {
            run(simulation, 2);
            command(simulation, Command::Position(1.0));
            run(simulation, 20);
            (simulation.state().clone(), simulation.motor_effort(0))
        };
        let before = first(&mut simulation);
        simulation.reset();
        assert_eq!(simulation.motor_effort(0), 0.0);
        assert_eq!(
            *simulation.state(),
            mn_physics::State::new(simulation.model())
        );
        assert_eq!(first(&mut simulation), before);
    }
}

#[test]
fn a_joint_that_cannot_be_is_rejected() {
    let model = cart(RAIL);
    let joint = link(&model, 1);
    let mut simulation = Solo::new(model, Settings::new(DT)).unwrap();
    let plain = JointPhysics::default();
    let with = |motor| JointPhysics {
        motor: Some(motor),
        ..plain
    };
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        for (what, physics) in [
            (
                "damping",
                JointPhysics {
                    damping: bad,
                    ..plain
                },
            ),
            (
                "friction",
                JointPhysics {
                    friction: bad,
                    ..plain
                },
            ),
            (
                "reflected inertia",
                JointPhysics {
                    reflected_inertia: bad,
                    ..plain
                },
            ),
            (
                "stall effort",
                with(Motor {
                    stall_effort: bad,
                    ..MOTOR
                }),
            ),
            (
                "stiffness",
                with(Motor {
                    stiffness: bad,
                    ..MOTOR
                }),
            ),
            (
                "motor damping",
                with(Motor {
                    damping: bad,
                    ..MOTOR
                }),
            ),
            (
                "delay",
                with(Motor {
                    delay: bad,
                    ..MOTOR
                }),
            ),
        ] {
            let error = simulation.set_joint(joint, physics).unwrap_err();
            assert_eq!(
                error.to_string(),
                format!("the {what} of joint \"cart joint\" cannot be {bad}")
            );
        }
    }
    for free_speed in [0.0, -1.0, f64::NAN] {
        let physics = with(Motor {
            free_speed,
            ..MOTOR
        });
        let error = simulation.set_joint(joint, physics).unwrap_err();
        assert!(matches!(
            error,
            WorldError::InvalidJoint {
                what: "free speed",
                ..
            }
        ));
    }
}

#[test]
fn only_a_motor_takes_orders() {
    let model = cart(RAIL);
    let (base, joint) = (link(&model, 0), link(&model, 1));
    let mut simulation = Solo::new(model, Settings::new(DT)).unwrap();
    assert_eq!(
        simulation.command(joint, Command::Off),
        Err(WorldError::NoMotor("cart joint".to_owned()))
    );
    assert_eq!(
        simulation.set_joint(base, JointPhysics::default()),
        Err(WorldError::NotAMovingJoint("base".to_owned()))
    );
    let physics = JointPhysics {
        motor: Some(MOTOR),
        ..JointPhysics::default()
    };
    simulation.set_joint(joint, physics).unwrap();
    assert_eq!(simulation.joint(joint), Some(physics));
    assert_eq!(simulation.joint(base), None);
    for bad in [Command::Effort(f64::NAN), Command::Position(f64::INFINITY)] {
        let error = simulation.command(joint, bad).unwrap_err();
        assert_eq!(
            error.to_string(),
            "a command for joint \"cart joint\" is not finite"
        );
    }
}

/// Dos eslabones de 20 y 15 cm con motores del tamaño de un servo grande, en un plano vertical.
fn two_motor_arm(stall_effort: f64) -> Solo {
    let upper = body(0.15, Vec3::X * 0.12, 4e-4);
    let lower = body(0.08, Vec3::X * 0.08, 1e-4);
    let model = chain(
        BOLTED,
        RigidInertia::ZERO,
        &[
            ("upper", HINGE, Vec3::ZERO, upper),
            ("lower", HINGE, Vec3::X * 0.20, lower),
        ],
    );
    let joints = [link(&model, 1), link(&model, 2)];
    let mut simulation = Solo::new(model, Settings::new(DT)).unwrap();
    for joint in joints {
        let motor = Motor {
            stall_effort,
            free_speed: 6.0,
            stiffness: 60.0,
            damping: 1.0,
            delay: 0.005,
        };
        let physics = JointPhysics {
            damping: 0.01,
            friction: 0.03,
            reflected_inertia: 0.004,
            motor: Some(motor),
        };
        simulation.set_joint(joint, physics).unwrap();
    }
    simulation
}

/// Ángulos que llevan la punta a `(x, z)`. Los giros positivos alrededor de Y bajan la punta.
fn reach(x: f64, z: f64) -> [f64; 2] {
    let (a, b) = (0.20, 0.15);
    let bend = ((x * x + z * z - a * a - b * b) / (2.0 * a * b)).acos();
    let shoulder = (-z).atan2(x) - (b * bend.sin()).atan2(a + b * bend.cos());
    [shoulder, bend]
}

fn tip(positions: &[f64]) -> (f64, f64) {
    let (first, both) = (positions[0], positions[0] + positions[1]);
    (
        0.20 * first.cos() + 0.15 * both.cos(),
        -0.20 * first.sin() - 0.15 * both.sin(),
    )
}

/// Lo más que se aparta la punta de un círculo de 5 cm de radio, a una vuelta cada dos segundos.
fn circle_error(stall_effort: f64) -> f64 {
    let mut simulation = two_motor_arm(stall_effort);
    let joints = [link(simulation.model(), 1), link(simulation.model(), 2)];
    let target = |time: f64| {
        let (sin, cos) = (TAU * time / 2.0).sin_cos();
        (0.22 + 0.05 * cos, 0.05 * sin)
    };
    let start = target(0.0);
    simulation
        .state_mut()
        .positions
        .copy_from_slice(&reach(start.0, start.1));
    let mut worst = 0.0f64;
    for step in 0..4000 {
        let time = f64::from(step) * DT;
        // Cincuenta órdenes por segundo, como a un servo de radiocontrol.
        if step % 20 == 0 {
            let (x, z) = target(time);
            for (joint, angle) in joints.into_iter().zip(reach(x, z)) {
                simulation.command(joint, Command::Position(angle)).unwrap();
            }
        }
        run(&mut simulation, 1);
        let ((x, z), (wanted_x, wanted_z)) =
            (tip(&simulation.state().positions), target(time + DT));
        worst = worst.max((x - wanted_x).hypot(z - wanted_z));
        assert!(simulation.motor_effort(0).abs() <= stall_effort);
    }
    worst
}

#[test]
fn an_arm_of_two_motors_follows_a_circle() {
    // A 16 cm/s, los 25 ms de retraso y de espera entre órdenes ya son 4 mm. El resto es lo que cede
    // el lazo con el peso: 0,4 N·m a 60 N·m/rad son 7 mrad, unos 2 mm en la punta.
    let error = circle_error(2.0);
    assert!(error < 0.01, "off by {error} m");
}

#[test]
fn an_arm_with_weak_motors_cannot_follow_it() {
    // Sostener el brazo estirado pide 0,4 N·m.
    let error = circle_error(0.2);
    assert!(error > 0.05, "off by only {error} m");
}

fn joint_physics() -> impl Strategy<Value = (JointPhysics, Command)> {
    let motor = (0.0..20.0f64, 0.5..10.0f64, 0.0..200.0f64, 0.0..5.0f64).prop_map(
        |(stall_effort, free_speed, stiffness, damping)| Motor {
            stall_effort,
            free_speed,
            stiffness,
            damping,
            delay: 0.0,
        },
    );
    let friction = prop_oneof![Just(0.0), 0.0..5.0f64];
    let command = prop_oneof![
        Just(Command::Off),
        (-30.0..30.0f64).prop_map(Command::Effort),
        (-2.0..2.0f64).prop_map(Command::Position),
    ];
    (
        0.0..1.0f64,
        friction,
        0.0..0.1f64,
        prop::option::of(motor),
        command,
    )
        .prop_map(|(damping, friction, reflected_inertia, motor, command)| {
            let physics = JointPhysics {
                damping,
                friction,
                reflected_inertia,
                motor,
            };
            (
                physics,
                if motor.is_some() {
                    command
                } else {
                    Command::Off
                },
            )
        })
}

/// Un paso de `scene`, y la aceleración que ha tenido en él.
fn step_of(scene: &Scene, simulation: &mut Solo) -> Acceleration {
    simulation.state_mut().clone_from(&scene.state);
    simulation.step(&scene.loads, &scene.efforts).unwrap();
    let after = simulation.state();
    let mut result = Acceleration::new(&scene.model);
    for (c, acceleration) in result.joints.iter_mut().enumerate() {
        *acceleration = (after.velocities[c] - scene.state.velocities[c]) / DT;
    }
    if let (Some(before), Some(after)) = (scene.state.base, after.base) {
        // La lineal se guarda en los ejes nuevos: se devuelve a los del principio.
        let turn = before.orientation.inverse() * after.orientation;
        let linear = turn.to_rotation() * after.velocity.linear;
        let MotionVec {
            angular: spin,
            linear: speed,
        } = before.velocity;
        result.base = MotionVec::new(
            (after.velocity.angular - spin) * (1.0 / DT),
            (linear - speed) * (1.0 / DT) - spin.cross(speed),
        );
    }
    result
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1000))]

    /// El paso descompone la matriz de masas; `forward` no la usa.
    #[test]
    fn without_motors_a_step_accelerates_as_the_articulated_body_algorithm(scene in scene(8)) {
        let mut simulation = Solo::new(scene.model.clone(), Settings::new(DT)).unwrap();
        let found = step_of(&scene, &mut simulation);
        let mut expected = Acceleration::new(&scene.model);
        Dynamics::new(scene.model.clone())
            .forward(&scene.state, &scene.loads, &scene.efforts, &mut expected)
            .unwrap();
        let values = |a: &Acceleration| {
            let (w, v) = (a.base.angular, a.base.linear);
            [&[w.x, w.y, w.z, v.x, v.y, v.z], &a.joints[..]].concat()
        };
        let (found, expected) = (values(&found), values(&expected));
        let scale = expected.iter().fold(1.0f64, |scale, x| scale.max(x.abs()));
        for (found, expected) in found.iter().zip(&expected) {
            // Al dividir por el paso se pierden tres cifras, y otras tantas por masas dispares.
            prop_assert!((found - expected).abs() <= 1e-8 * scale, "{found} != {expected}");
        }
    }

    /// El esfuerzo que hizo falta para lo que se movió, calculado aparte, es el que da la ley.
    #[test]
    fn every_joint_does_what_its_law_says(
        scene in scene(6),
        joints in prop::collection::vec(joint_physics(), 6),
    ) {
        let mut settings = Settings::new(DT);
        settings.sweeps = 10_000;
        let mut simulation = Solo::new(scene.model.clone(), settings).unwrap();
        let mut moving = Vec::new();
        for (index, link_data) in scene.model.links().iter().enumerate() {
            if link_data.joint.as_ref().is_some_and(|joint| joint.coordinate.is_some()) {
                let (physics, order) = joints[index];
                let id = link(&scene.model, index);
                simulation.set_joint(id, physics).unwrap();
                if physics.motor.is_some() {
                    simulation.command(id, order).unwrap();
                }
                moving.push((physics, order));
            }
        }
        let acceleration = step_of(&scene, &mut simulation);
        prop_assert!(simulation.residual() <= settings.tolerance);
        let mut needed = Efforts::new(&scene.model);
        Dynamics::new(scene.model.clone())
            .inverse(&scene.state, &scene.loads, &acceleration, &mut needed)
            .unwrap();
        let mut matrix = MassMatrix::new(&scene.model);
        Dynamics::new(scene.model.clone()).mass_matrix(&scene.state, &mut matrix).unwrap();

        for (c, (physics, order)) in moving.into_iter().enumerate() {
            let speed = simulation.state().velocities[c];
            // Un error de la tolerancia en una velocidad es este esfuerzo.
            let inertia = matrix.row(matrix.base_size() + c).iter().map(|x| x.abs()).sum::<f64>();
            let slack = 1e-8 * (1.0 + (inertia + 1.0) / DT);
            let total = needed.joints[c] - scene.efforts[c]
                + physics.reflected_inertia * acceleration.joints[c]
                + physics.damping * speed;
            let motor = match (physics.motor, order) {
                (None, _) | (_, Command::Off) => 0.0,
                (Some(motor), order) => {
                    let asked = match order {
                        Command::Off => 0.0,
                        Command::Effort(effort) => effort,
                        Command::Position(target) =>
                            motor.stiffness * (target - simulation.state().positions[c])
                                - motor.damping * speed,
                    };
                    let (used, stall) = (speed / motor.free_speed, motor.stall_effort);
                    asked
                        .min((stall * (1.0 - used)).clamp(-stall, stall))
                        .max((-stall * (1.0 + used)).clamp(-stall, stall))
                }
            };
            prop_assert!((simulation.motor_effort(c) - motor).abs() <= slack);
            let rubbing = motor - total;
            if speed.abs() > 1e-9 {
                let expected = physics.friction * speed.signum();
                prop_assert!((rubbing - expected).abs() <= slack, "{rubbing} != {expected}");
            } else {
                prop_assert!(rubbing.abs() <= physics.friction + slack, "{rubbing}");
            }
        }
    }
}

#[test]
fn a_joint_may_have_a_single_stop() {
    for (limits, stop) in [
        (JointLimits::new(-0.1, f64::INFINITY), -0.1),
        (JointLimits::new(f64::NEG_INFINITY, 0.1), 0.1),
    ] {
        let kind = JointKind::Prismatic {
            axis: UnitVec3::X,
            limits,
        };
        let mut simulation = Solo::new(cart(kind), Settings::new(DT)).unwrap();
        simulation.state_mut().velocities[0] = stop * 10.0;
        run(&mut simulation, 200);
        assert_close(position(&simulation), stop, 1e-15);
        assert_close(velocity(&simulation), 0.0, 1e-15);
    }
}

#[test]
fn too_few_sweeps_are_noticed() {
    let mut simulation = two_motor_arm(2.0);
    let mut settings = simulation.settings();
    settings.sweeps = 1;
    let mut hurried = Solo::new(simulation.model().clone(), settings).unwrap();
    let physics = JointPhysics {
        friction: 0.03,
        ..JointPhysics::default()
    };
    let loads = Loads::new(simulation.model(), Vec3::Z * -G);
    for index in [1, 2] {
        let joint = link(simulation.model(), index);
        hurried.set_joint(joint, physics).unwrap();
        simulation.set_joint(joint, physics).unwrap();
    }
    hurried.step(&loads, &[0.0, 0.0]).unwrap();
    simulation.step(&loads, &[0.0, 0.0]).unwrap();
    assert!(hurried.residual() > settings.tolerance);
    assert!(simulation.residual() <= settings.tolerance);
}

#[test]
fn an_inertia_lost_to_rounding_stops_the_step() {
    // La muñeca lleva algo diecisiete órdenes de magnitud más pesado que ella: al restarlo no queda nada.
    let model = chain(
        BOLTED,
        RigidInertia::ZERO,
        &[
            ("wrist", HINGE, Vec3::ZERO, body(1e-9, Vec3::ZERO, 1e-9)),
            ("load", HINGE, Vec3::ZERO, body(1e9, Vec3::X, 1e9)),
        ],
    );
    let mut simulation = Solo::new(model.clone(), Settings::new(DT)).unwrap();
    let error = simulation
        .step(&Loads::new(&model, Vec3::ZERO), &[0.0, 0.0])
        .unwrap_err();
    assert!(
        error.to_string().contains("\"wrist\" has no inertia left"),
        "{error}"
    );
}
