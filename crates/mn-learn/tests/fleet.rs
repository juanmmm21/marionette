//! Muchas copias a la vez: que no se estorban, que se reparten bien y que siempre sale lo mismo.
#![allow(clippy::unwrap_used)]

use mn_learn::tasks::{CartPole, Pendulum};
use mn_learn::{End, Environment, Episode, Fleet, FleetError, Outcome, Random};
use mn_physics::WorldError;
use rayon::ThreadPoolBuilder;

/// Todo lo que se ve de una carrera con acciones al azar.
fn race<E: Environment + Sync>(threads: usize, seed: u64, make: fn() -> E) -> Vec<u32> {
    let pool = ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    pool.install(|| {
        let mut fleet = Fleet::new((0..13).map(|_| make()).collect(), seed).unwrap();
        let mut random = Random::new(99, 0);
        let mut seen = Vec::new();
        for _ in 0..120 {
            let actions: Vec<f32> = (0..13).map(|_| random.between(-1.0, 1.0) as f32).collect();
            fleet.step(&actions).unwrap();
            seen.extend(fleet.observations().iter().map(|x| x.to_bits()));
            seen.extend(fleet.outcomes().map(|(reward, _)| reward.to_bits()));
            seen.extend(fleet.finished().map(|episode| episode.steps));
        }
        seen
    })
}

#[test]
fn threads_do_not_change_anything() {
    let alone = race(1, 7, || CartPole::new().unwrap());
    for threads in [2, 5, 16] {
        assert_eq!(race(threads, 7, || CartPole::new().unwrap()), alone);
    }
    assert_ne!(race(1, 8, || CartPole::new().unwrap()), alone);
    let pendulum = race(1, 7, || Pendulum::new().unwrap());
    assert_eq!(race(4, 7, || Pendulum::new().unwrap()), pendulum);
}

#[test]
fn copies_are_not_twins() {
    let copies = (0..8).map(|_| Pendulum::new().unwrap()).collect();
    let fleet = Fleet::new(copies, 0).unwrap();
    let seen: Vec<&[f32]> = fleet.observations().chunks(3).collect();
    for (index, one) in seen.iter().enumerate() {
        assert!(seen[..index].iter().all(|other| other != one));
    }
}

/// Una tarea sin física para ver qué hace la flota con los finales. Acaba a los `length` pasos y enseña
/// cuántos lleva.
#[derive(Debug)]
struct Counter {
    length: u32,
    end: End,
    now: u32,
    sizes: (usize, usize),
    fails_at: Option<u32>,
}

impl Counter {
    fn new(length: u32, end: End) -> Self {
        Self {
            length,
            end,
            now: 0,
            sizes: (1, 1),
            fails_at: None,
        }
    }
}

impl Environment for Counter {
    fn observation_size(&self) -> usize {
        self.sizes.0
    }

    fn action_size(&self) -> usize {
        self.sizes.1
    }

    fn longest_episode(&self) -> u32 {
        10
    }

    fn solved(&self) -> bool {
        self.length == 3
    }

    fn reset(&mut self, _: &mut Random, observation: &mut [f32]) -> Result<(), WorldError> {
        self.now = 0;
        observation[0] = 0.0;
        Ok(())
    }

    fn step(
        &mut self,
        action: &[f32],
        _: &mut Random,
        observation: &mut [f32],
    ) -> Result<Outcome, WorldError> {
        self.now += 1;
        if self.fails_at == Some(self.now) {
            return Err(WorldError::InvalidGravity);
        }
        observation[0] = self.now as f32;
        Ok(Outcome {
            reward: action[0],
            end: (self.now == self.length).then_some(self.end),
        })
    }
}

#[test]
fn an_episode_that_ends_starts_again_and_keeps_its_last_sight() {
    let copies = vec![Counter::new(2, End::Failed), Counter::new(3, End::TimeUp)];
    let mut fleet = Fleet::new(copies, 0).unwrap();
    assert_eq!((fleet.size(), fleet.observation_size()), (2, 1));
    let mut history = Vec::new();
    for _ in 0..4 {
        fleet.step(&[1.0, 10.0]).unwrap();
        history.push((
            fleet.observations().to_vec(),
            fleet.outcomes().collect::<Vec<_>>(),
            fleet.finished().collect::<Vec<_>>(),
        ));
    }
    let episode = |reward, steps| Episode {
        reward,
        steps,
        solved: steps == 3,
    };
    let (failed, cut) = (Some(End::Failed), Some(End::TimeUp));
    let expected = [
        (vec![1.0, 1.0], vec![(1.0, None), (10.0, None)], vec![]),
        (
            vec![0.0, 2.0],
            vec![(1.0, failed), (10.0, None)],
            vec![episode(2.0, 2)],
        ),
        (
            vec![1.0, 0.0],
            vec![(1.0, None), (10.0, cut)],
            vec![episode(30.0, 3)],
        ),
        (
            vec![0.0, 1.0],
            vec![(1.0, failed), (10.0, None)],
            vec![episode(2.0, 2)],
        ),
    ];
    assert_eq!(history, expected);
    assert_eq!(fleet.finals(), [2.0, 3.0]);
}

#[test]
fn what_cannot_work_is_an_error() {
    let none: Vec<Counter> = Vec::new();
    assert_eq!(Fleet::new(none, 0).unwrap_err(), FleetError::Empty);

    let mut other = Counter::new(1, End::Failed);
    other.sizes = (1, 2);
    let error = Fleet::new(vec![Counter::new(1, End::Failed), other], 0).unwrap_err();
    assert_eq!(
        error.to_string(),
        "environment 1 sees 1 numbers and decides 2, unlike the first"
    );

    let mut blind = Counter::new(1, End::Failed);
    blind.sizes = (0, 1);
    let error = Fleet::new(vec![blind], 0).unwrap_err();
    assert_eq!(error, FleetError::Idle);

    let mut wide = Counter::new(1, End::Failed);
    wide.sizes = (4, 3);
    let mut fleet = Fleet::new(vec![wide], 0).unwrap();
    assert_eq!((fleet.observation_size(), fleet.action_size()), (4, 3));
    assert!(fleet.step(&[0.0]).is_err());
    fleet.step(&[0.0; 3]).unwrap();
    assert_eq!(fleet.environments().count(), 1);

    // Fallan dos a la vez: siempre se cuenta la primera.
    let mut copies: Vec<_> = (0..20).map(|_| Counter::new(9, End::Failed)).collect();
    copies[11].fails_at = Some(2);
    copies[17].fails_at = Some(2);
    let mut fleet = Fleet::new(copies, 0).unwrap();
    let error = fleet.step(&[0.0; 19]).unwrap_err();
    assert_eq!(
        error,
        FleetError::WrongActions {
            expected: 20,
            actual: 19
        }
    );
    fleet.step(&[0.0; 20]).unwrap();
    let error = fleet.step(&[0.0; 20]).unwrap_err();
    assert!(matches!(error, FleetError::Environment { index: 11, .. }));
}

#[test]
fn staggered_copies_are_cut_once_and_each_at_its_time() {
    // Episodios de diez pasos y cuatro copias: los cortes van en 3, 5, 8 y 10.
    let copies = (0..4).map(|_| Counter::new(10, End::Failed)).collect();
    let mut fleet = Fleet::new(copies, 0).unwrap();
    fleet.stagger();
    let mut ends = vec![Vec::new(); 4];
    let mut whole = Vec::new();
    for step in 1..=20 {
        fleet.step(&[1.0; 4]).unwrap();
        for (ends, (_, end)) in ends.iter_mut().zip(fleet.outcomes()) {
            ends.extend(end.map(|end| (step, end)));
        }
        whole.extend(fleet.finished().map(|episode| (step, episode.steps)));
        if step == 3 {
            assert_eq!(fleet.finals()[0], 3.0);
            assert_eq!(fleet.observations(), [0.0, 3.0, 3.0, 3.0]);
        }
    }
    let (cut, failed) = (End::TimeUp, End::Failed);
    assert_eq!(ends[0], [(3, cut), (13, failed)]);
    assert_eq!(ends[1], [(5, cut), (15, failed)]);
    assert_eq!(ends[2], [(8, cut), (18, failed)]);
    // El corte de la última cae en un final de verdad, y manda el de verdad.
    assert_eq!(ends[3], [(10, failed), (20, failed)]);
    assert_eq!(whole, [(10, 10), (13, 10), (15, 10), (18, 10), (20, 10)]);
}
