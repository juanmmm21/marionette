//! Guardar y seguir: que salga lo mismo, y que lo que no puede ser no entre.
#![allow(clippy::unwrap_used)]

use mn_learn::tasks::{CartPole, Pendulum};
use mn_learn::{Checkpoint, Config, Environment, Network, NetworkError, TrainError, Trainer};
use serde_json::{Value, json};

/// Entrena, guarda, y compara el que sigue con el que se recupera de un texto.
fn resumes<E: Environment + Clone>(task: &E) {
    let copies = || vec![task.clone(); 12];
    let mut trainer = Trainer::new(copies(), Config::default(), 9).unwrap();
    for _ in 0..3 {
        trainer.iterate().unwrap();
        let saved = trainer.checkpoint().unwrap();
        assert_eq!(saved.iteration(), trainer.iteration());
        let text = serde_json::to_string(&saved).unwrap();
        let read: Checkpoint = serde_json::from_str(&text).unwrap();
        assert_eq!(read, saved);
        let mut other = Trainer::resume(copies(), Config::default(), read).unwrap();
        for _ in 0..3 {
            assert_eq!(other.iterate().unwrap(), trainer.iterate().unwrap());
        }
        assert_eq!(other.checkpoint().unwrap(), trainer.checkpoint().unwrap());
    }
}

#[test]
fn a_resumed_training_is_the_same_training() {
    resumes(&Pendulum::new().unwrap());
    resumes(&CartPole::new().unwrap());
}

#[test]
fn what_does_not_belong_is_refused() {
    let copies = || vec![Pendulum::new().unwrap(); 2];
    let mut trainer = Trainer::new(copies(), Config::default(), 0).unwrap();
    let saved = serde_json::to_value(trainer.checkpoint().unwrap()).unwrap();
    let resume = |saved: &Value| {
        let saved = serde_json::from_value(saved.clone()).unwrap();
        Trainer::resume(copies(), Config::default(), saved).map(|_| ())
    };
    resume(&saved).unwrap();
    let small = json!({"count": 0.0, "means": [0.0], "spreads": [0.0]});
    let pair = json!({"count": 0.0, "means": [0.0, 0.0], "spreads": [0.0, 0.0]});
    let net = json!({"sizes": [3, 1], "parameters": [0.0, 0.0, 0.0, 0.0]});
    let adam = json!({"means": [0.0, 0.0], "squares": [0.0, 0.0], "steps": 0});
    for (place, value, name) in [
        ("/policy/sight", &small, "the policy"),
        ("/policy/log_widths", &json!([0.0, 0.0]), "the policy"),
        ("/policy/network", &net, "the policy"),
        ("/critic", &net, "the value network"),
        ("/policy_optimizer", &adam, "the optimizer"),
        ("/width_optimizer", &adam, "the optimizer"),
        ("/critic_optimizer", &adam, "the optimizer"),
        ("/width_optimizer/squares", &json!([-1.0]), "the optimizer"),
        ("/width_optimizer/squares", &json!([]), "the optimizer"),
        ("/width_optimizer/means", &json!([1e300]), "the optimizer"),
        ("/earnings", &pair, "the scale of the rewards"),
        ("/rate", &json!(0.0), "the learning rate"),
    ] {
        let mut wrong = saved.clone();
        *wrong.pointer_mut(place).unwrap() = value.clone();
        assert_eq!(resume(&wrong), Err(TrainError::Foreign(name)), "{place}");
    }
}

#[test]
fn impossible_numbers_do_not_get_in() {
    let read = |parameters: Value| {
        serde_json::from_value::<Network<f32>>(json!({"sizes": [1, 1], "parameters": parameters}))
    };
    assert!(read(json!([0.5, 1.0])).is_ok());
    // Cabe en un f64, pero en un f32 es infinito.
    let error = read(json!([1e300, 1.0])).unwrap_err();
    assert_eq!(error.to_string(), NetworkError::NotFinite.to_string());
    let error = read(json!([1.0])).unwrap_err();
    assert!(error.to_string().contains("has 2 parameters, not 1"));
}
