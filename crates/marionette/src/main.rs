//! La línea de órdenes: enseñar a un robot, seguir donde se dejó y examinar lo aprendido.

mod run;
mod settings;

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use clap::{Parser, Subcommand};
use mn_learn::tasks::{Start, TaskError};
use mn_learn::{
    Audit, Checkpoint, Environment, Episode, Level, Policy, TrainError, Trainer, evaluate, pack,
};
use mn_physics::WorldError;
use thiserror::Error;

use crate::run::{Lesson, Run, RunError, averages, read_lesson, read_settings, replace};
use crate::settings::{Settings, Task, TaskName};

#[derive(Debug, Parser)]
#[command(version, about)]
struct Arguments {
    #[command(subcommand)]
    order: Order,
}

#[derive(Debug, Subcommand)]
enum Order {
    /// Start a training
    Train {
        /// What to teach and how (TOML)
        settings: PathBuf,
        /// Folder for the results
        #[arg(long)]
        out: PathBuf,
        /// Use this seed instead of the one in the settings
        #[arg(long)]
        seed: Option<u64>,
        /// Stop at the first save after this long
        #[arg(long)]
        minutes: Option<f64>,
    },
    /// Go on with a training that was stopped
    Resume {
        /// Folder of the training
        run: PathBuf,
        /// Stop at the first save after this long
        #[arg(long)]
        minutes: Option<f64>,
    },
    /// See how well a trained policy does
    Eval {
        /// Folder of the training, or a policy file
        policy: PathBuf,
        #[arg(long, default_value_t = 100, value_parser = clap::value_parser!(u32).range(1..))]
        episodes: u32,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// How different robots are from each other, compared with those of the training
        #[arg(long, default_value_t = 1.0)]
        variety: f64,
    },
    /// Put what a robot knew at several moments in one small file, with its marks
    Pack {
        /// Policy files, from the one that knows least to the one that knows most
        #[arg(required = true)]
        policies: Vec<PathBuf>,
        #[arg(long)]
        out: PathBuf,
        /// Exams for each one
        #[arg(long, default_value_t = 100, value_parser = clap::value_parser!(u32).range(1..))]
        episodes: u32,
        #[arg(long, default_value_t = 0)]
        seed: u64,
    },
}

#[derive(Debug, Error)]
enum Failure {
    #[error(transparent)]
    Run(#[from] RunError),
    #[error(transparent)]
    Task(#[from] TaskError),
    #[error(transparent)]
    Train(#[from] TrainError),
    #[error(transparent)]
    World(#[from] WorldError),
    #[error("--minutes has to be a positive number")]
    Minutes,
    #[error("save_every cannot be zero")]
    NeverSaved,
    #[error("the policy does not fit its task")]
    Misfit,
    #[error("the policies are of different tasks")]
    Mixed,
}

fn main() -> ExitCode {
    match obey(Arguments::parse().order) {
        Ok(()) => ExitCode::SUCCESS,
        Err(failure) => {
            eprintln!("error: {failure}");
            ExitCode::FAILURE
        }
    }
}

fn obey(order: Order) -> Result<(), Failure> {
    match order {
        Order::Train {
            settings,
            out,
            seed,
            minutes,
        } => {
            let limit = limit(minutes)?;
            let mut settings = read_settings(&settings)?;
            settings.seed = seed.unwrap_or(settings.seed);
            check(&settings)?;
            let run = Run::create(&out, &settings)?;
            teach(run, &settings, None, limit)
        }
        Order::Resume { run, minutes } => {
            let limit = limit(minutes)?;
            let (run, settings, saved) = Run::open(&run)?;
            check(&settings)?;
            teach(run, &settings, saved, limit)
        }
        Order::Eval {
            policy,
            episodes,
            seed,
            variety,
        } => {
            let Lesson { task, policy } = read_lesson(&policy)?;
            let sheet = grade(task, &policy, variety, episodes, seed)?;
            print(&sheet);
            Ok(())
        }
        Order::Pack {
            policies,
            out,
            episodes,
            seed,
        } => {
            let lessons = policies.iter().map(|path| read_lesson(path));
            let lessons = lessons.collect::<Result<Vec<Lesson>, _>>()?;
            if lessons.windows(2).any(|pair| pair[0].task != pair[1].task) {
                return Err(Failure::Mixed);
            }
            let mut levels = Vec::with_capacity(lessons.len());
            for (Lesson { task, policy }, path) in lessons.into_iter().zip(&policies) {
                let sheet = grade(task, &policy, 1.0, episodes, seed)?;
                let solved = sheet.solved();
                println!("{}  solved {solved}/{episodes}", path.display());
                levels.push(Level {
                    policy,
                    solved,
                    exams: episodes,
                });
            }
            Ok(replace(&out, &pack(&levels))?)
        }
    }
}

/// Examina a un robot en su tarea, siempre desde el principio.
fn grade(
    task: TaskName,
    policy: &Policy,
    variety: f64,
    episodes: u32,
    seed: u64,
) -> Result<Sheet, Failure> {
    match task.build(variety, Start::Beginning)? {
        Task::Pendulum(task) => examine(policy, task, episodes, seed),
        Task::CartPole(task) => examine(policy, task, episodes, seed),
        Task::Reach(task) => examine(policy, *task, episodes, seed),
        Task::Hop(task) => examine(policy, *task, episodes, seed),
        Task::Walk(task) => examine(policy, *task, episodes, seed),
        Task::Pick(task) => examine(policy, *task, episodes, seed),
    }
}

fn limit(minutes: Option<f64>) -> Result<Option<Duration>, Failure> {
    minutes
        .map(|minutes| {
            Duration::try_from_secs_f64(minutes * 60.0)
                .ok()
                .filter(|limit| !limit.is_zero())
                .ok_or(Failure::Minutes)
        })
        .transpose()
}

/// Lo que se puede saber mal antes de crear ninguna carpeta.
fn check(settings: &Settings) -> Result<(), Failure> {
    if settings.save_every == 0 {
        return Err(Failure::NeverSaved);
    }
    Ok(())
}

fn teach(
    run: Run,
    settings: &Settings,
    saved: Option<Checkpoint>,
    limit: Option<Duration>,
) -> Result<(), Failure> {
    match settings.task.build(1.0, Start::Anywhere)? {
        Task::Pendulum(task) => train(run, settings, saved, limit, &task),
        Task::CartPole(task) => train(run, settings, saved, limit, &task),
        Task::Reach(task) => train(run, settings, saved, limit, &*task),
        Task::Hop(task) => train(run, settings, saved, limit, &*task),
        Task::Walk(task) => train(run, settings, saved, limit, &*task),
        Task::Pick(task) => train(run, settings, saved, limit, &*task),
    }
}

fn train<E: Environment + Clone>(
    mut run: Run,
    settings: &Settings,
    saved: Option<Checkpoint>,
    limit: Option<Duration>,
    task: &E,
) -> Result<(), Failure> {
    let start = Instant::now();
    let copies = vec![task.clone(); settings.copies];
    let config = settings.trainer.clone();
    let mut trainer = match saved {
        Some(saved) => Trainer::resume(copies, config, saved)?,
        None => Trainer::new(copies, config, settings.seed)?,
    };
    if trainer.iteration() >= settings.iterations {
        println!("nothing to do: {} iterations done", trainer.iteration());
        return Ok(());
    }
    let mut lately = Vec::new();
    while trainer.iteration() < settings.iterations {
        let report = trainer.iterate()?;
        run.record(&report)?;
        lately.extend(report.episodes);
        let last = report.iteration == settings.iterations;
        if !last && !report.iteration.is_multiple_of(settings.save_every) {
            continue;
        }
        let saved = trainer.checkpoint()?;
        let lesson = Lesson {
            task: settings.task,
            policy: trainer.policy().clone(),
        };
        run.save(&saved, &lesson)?;
        let lesson = averages(&lately).map_or_else(
            || "no episode ended".to_owned(),
            |a| {
                format!(
                    "reward {:.2}  length {:.0}  solved {:.0} %",
                    a.reward,
                    a.length,
                    100.0 * a.solved
                )
            },
        );
        lately.clear();
        println!(
            "iteration {}/{}  steps {}  {lesson}  width {:.3}  {:.0} s",
            report.iteration,
            settings.iterations,
            report.steps,
            report.width,
            start.elapsed().as_secs_f64(),
        );
        if !last && limit.is_some_and(|limit| start.elapsed() >= limit) {
            println!("time is up: resume to go on");
            break;
        }
    }
    let [physics, deciding, learning] = trainer.spent().shares();
    println!("time: {physics:.0} % physics, {deciding:.0} % deciding, {learning:.0} % learning");
    Ok(())
}

/// Las notas de unos cuantos exámenes.
struct Sheet {
    played: Vec<Episode>,
    /// Lo peor de todos ellos, si la tarea tiene vigilante.
    worst: Option<Audit>,
}

impl Sheet {
    fn solved(&self) -> u32 {
        self.played
            .iter()
            .map(|episode| u32::from(episode.solved))
            .sum()
    }
}

/// Lo peor de varios episodios seguidos, a partir de lo que va viendo el vigilante en cada uno.
#[derive(Default)]
struct Watch {
    past: Option<Audit>,
    current: Option<Audit>,
}

impl Watch {
    fn see(&mut self, now: Option<Audit>) {
        // Dentro de un episodio lo que ve solo crece: si baja, es que ha empezado otro.
        if now
            .zip(self.current)
            .is_some_and(|(now, before)| now.work < before.work)
        {
            self.past = self.worst();
        }
        self.current = now;
    }

    fn worst(&self) -> Option<Audit> {
        match (self.past, self.current) {
            (Some(past), Some(current)) => Some(past.worst(current)),
            (past, current) => past.or(current),
        }
    }
}

fn examine<E: Environment>(
    policy: &Policy,
    mut task: E,
    episodes: u32,
    seed: u64,
) -> Result<Sheet, Failure> {
    if !policy.fits(task.observation_size(), task.action_size()) {
        return Err(Failure::Misfit);
    }
    task.watch(true);
    let mut watch = Watch::default();
    let played = evaluate(policy, &mut task, episodes as usize, seed, |task| {
        watch.see(task.audit());
    })?;
    Ok(Sheet {
        played,
        worst: watch.worst(),
    })
}

fn print(sheet: &Sheet) {
    let Sheet { played, worst } = sheet;
    let episodes = played.len();
    let mut rewards: Vec<f64> = played.iter().map(|episode| episode.reward).collect();
    rewards.sort_by(f64::total_cmp);
    if let Some(average) = averages(played) {
        let solved = sheet.solved();
        println!("episodes  {episodes}");
        println!(
            "reward    {:.2} on average, from {:.2} to {:.2}",
            average.reward,
            rewards[0],
            rewards[rewards.len() - 1]
        );
        println!("length    {:.1} steps on average", average.length);
        println!("solved    {solved}/{episodes}");
    }
    if let Some(audit) = worst {
        println!(
            "audit     {:.3} J out of nowhere at most, with {:.1} J of work per episode",
            audit.created_energy,
            audit.work / episodes as f64
        );
        println!(
            "          {:.2} mm of overlap, {:.1e} N m over what a motor can give",
            1e3 * audit.overlap,
            audit.excess_effort
        );
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn the_limit_is_in_minutes() {
        assert_eq!(limit(None).unwrap(), None);
        assert_eq!(limit(Some(1.5)).unwrap(), Some(Duration::from_secs(90)));
        assert!(limit(Some(f64::INFINITY)).is_err());
    }

    #[test]
    fn the_worst_of_every_episode_is_kept() {
        let seen = |work, overlap| {
            Some(Audit {
                work,
                overlap,
                ..Audit::default()
            })
        };
        let mut watch = Watch::default();
        assert_eq!(watch.worst(), None);
        // Tres episodios, con ratos sin trabajar. El peor solape es del segundo.
        for (work, overlap) in [
            (1.0, 0.1),
            (4.0, 0.2),
            (4.0, 0.2),
            (2.0, 0.5),
            (3.0, 0.5),
            (0.5, 0.0),
            (0.5, 0.3),
        ] {
            watch.see(seen(work, overlap));
        }
        assert_eq!(watch.worst(), seen(4.0 + 3.0 + 0.5, 0.5));
    }
}
