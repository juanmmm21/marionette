//! Los robots ya enseñados, los de `policies/`: que siguen sabiendo lo suyo y no hacen trampas. Si un cambio en
//! la física los estropea, se ve aquí.
#![allow(clippy::unwrap_used)]

use mn_learn::tasks::{Hop, Order, Pick, Reach, Start, Variety, Walk};
use mn_learn::{Audit, Environment, Policy, evaluate};
use serde_json::Value;

const EXAMS: usize = 40;

fn learned(text: &str, task: &str) -> Policy {
    let lesson: Value = serde_json::from_str(text).unwrap();
    assert_eq!(lesson["task"], task);
    serde_json::from_value(lesson["policy"].clone()).unwrap()
}

/// Cuántos exámenes aprueba, y lo peor que ha visto el vigilante. `look` ve cada paso.
fn examine<E: Environment>(policy: &Policy, mut task: E, look: impl FnMut(&E)) -> (usize, Audit) {
    let mut look = look;
    let mut worst = Audit::default();
    task.watch(true);
    let played = evaluate(policy, &mut task, EXAMS, 11, |task| {
        look(task);
        worst = worst.worst(task.audit().unwrap());
    });
    let solved = played
        .unwrap()
        .iter()
        .filter(|episode| episode.solved)
        .count();
    (solved, worst)
}

fn assert_honest(audit: Audit) {
    // Que el vigilante estaba mirando.
    assert!(audit.work > 1.0, "{audit:?}");
    // Lo que tiembla la cuenta de la energía con pasos de dos milisegundos (ADR 0020).
    assert!(audit.created_energy < 0.05, "{audit:?}");
    assert!(audit.overlap < 1e-3, "{audit:?}");
    // Lo que queda sin converger en el peor golpe.
    assert!(audit.excess_effort < 0.05, "{audit:?}");
}

#[test]
fn the_arm_reaches() {
    let policy = learned(include_str!("../../../policies/reach.json"), "reach");
    let task = Reach::new(Variety::USUAL).unwrap();
    let (solved, audit) = examine(&policy, task, |_| {});
    // En los exámenes largos acierta al menos el 96 %: con cuarenta, menos de 35 sería muy raro.
    assert!(solved >= 35, "{solved}");
    assert_honest(audit);
}

#[test]
fn the_hopper_hops_at_the_speed_it_is_asked() {
    let policy = learned(include_str!("../../../policies/hop.json"), "hop");
    let task = Hop::new(Variety::USUAL).unwrap();
    let (mut places, mut asked) = (Vec::new(), 0.0);
    let mut flying = 0;
    let (solved, audit) = examine(&policy, task, |task| {
        // Otra velocidad es otro episodio, aunque el anterior acabase antes de tiempo.
        if task.asked_speed() != asked {
            places.clear();
            asked = task.asked_speed();
        }
        places.push(task.place());
        flying += usize::from(!task.is_on_the_ground());
        if places.len() == 500 {
            // La velocidad media, contada aparte: lo avanzado en los últimos cinco segundos.
            let speed: f64 = (places[499] - places[249]) / 5.0;
            assert!((task.average_speed() - speed).abs() < 1e-9, "{speed}");
            let near = (speed - task.asked_speed()).abs() < 0.2 * task.asked_speed();
            assert_eq!(task.solved(), near);
        }
    });
    assert!(solved >= 38, "{solved}");
    assert_honest(audit);
    // Salta: pasa buena parte del tiempo sin tocar el suelo.
    let share = flying as f64 / (500 * EXAMS) as f64;
    println!("in the air {share}");
    assert!(share > 0.2, "{share}");
}

#[test]
fn the_quadruped_walks_where_it_is_told_and_stays_up_when_pushed() {
    const FEET: [&str; 4] = [
        "front_left_foot",
        "front_right_foot",
        "rear_left_foot",
        "rear_right_foot",
    ];
    let policy = learned(include_str!("../../../policies/walk.json"), "walk");
    let task = Walk::new(Variety::USUAL).unwrap();
    let mut feet = Vec::new();
    // Pasos del episodio, lo que lleva hecho desde que se le juzga y la altura de cada pie al andar.
    let (mut steps, mut done) = (0, [0.0; 3]);
    let (mut lifted, mut looked) = ([0u32; 4], 0u32);
    let mut last = 0.0;
    let (solved, audit) = examine(&policy, task, |task| {
        // El trabajo solo crece dentro de un episodio: si baja, es que ha empezado otro.
        let work = task.audit().unwrap().work;
        if work < last || steps == 500 {
            (steps, done) = (0, [0.0; 3]);
        }
        last = work;
        steps += 1;
        let (doing, order) = (task.doing(), task.order());
        if steps > 350 {
            for (sum, now) in done
                .iter_mut()
                .zip([doing.forward, doing.sideways, doing.turn])
            {
                *sum += now;
            }
        }
        if steps == 500 {
            let [ahead, aside, turn] = done.map(|sum| sum / 150.0);
            let off = (ahead - order.forward).hypot(aside - order.sideways);
            let near = off < 0.1 && (turn - order.turn).abs() < 0.2;
            assert_eq!(task.solved(), near, "{done:?} {order:?}");
        } else {
            assert!(!task.solved());
        }
        if order != Order::default() {
            let robot = task.robot();
            if feet.is_empty() {
                feet.extend(FEET.map(|name| robot.model().find_link(name).unwrap()));
            }
            looked += 1;
            for (lifted, &foot) in lifted.iter_mut().zip(&feet) {
                // El radio del pie es de centímetro y medio.
                let height = robot.link_pose(foot).translation.z - 0.015;
                *lifted += u32::from(height > 0.005);
            }
        }
    });
    println!("solved {solved}, feet up {lifted:?} of {looked}, {audit:?}");
    // En los exámenes largos acierta el 96 %: con cuarenta, menos de 34 sería muy raro.
    assert!(solved >= 34, "{solved}");
    assert_honest(audit);
    // Anda, no se arrastra: levanta las cuatro patas.
    for lifted in lifted {
        assert!(f64::from(lifted) > 0.1 * f64::from(looked));
    }
}

#[test]
fn the_arm_leaves_the_cube_on_the_pedestal() {
    let policy = learned(include_str!("../../../policies/pick.json"), "pick");
    let task = Pick::new(Variety::USUAL, Start::Beginning).unwrap();
    let mut highest = 0.0f64;
    let (solved, audit) = examine(&policy, task, |task| {
        let cube = task.cube().position;
        highest = highest.max(cube.z);
        if task.solved() {
            let away = cube - Pick::goal();
            assert!(away.x.hypot(away.y) < 0.025 && away.z.abs() < 0.004);
        }
    });
    println!("solved {solved}, highest {highest}, {audit:?}");
    // En los exámenes largos acierta el 99 %: con cuarenta, menos de 37 sería muy raro.
    assert!(solved >= 37, "{solved}");
    // En el pedestal, el centro del cubo queda a siete centímetros: para dejarlo hay que pasar por encima.
    assert!(highest > 0.07, "{highest}");
    assert!(audit.work > 1.0, "{audit:?}");
    assert!(audit.created_energy < 0.05, "{audit:?}");
    // Un cubo que gira entre los dedos se mete algo, y con cien repasos al dedo le sobra algo de fuerza de sus ocho
    // newtons. El ADR 0022 mide las dos cosas, y que el brazo acierta igual sin ellas.
    assert!(audit.overlap < 2e-3, "{audit:?}");
    assert!(audit.excess_effort < 0.4, "{audit:?}");
}
