//! Los robots ya enseñados, los de `policies/`: que siguen sabiendo lo suyo y no hacen trampas. Si un cambio en
//! la física los estropea, se ve aquí.
#![allow(clippy::unwrap_used)]

use mn_learn::tasks::{Hop, Reach, Variety};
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
