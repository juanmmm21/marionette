//! Cuántos pasos por segundo salen, con cada tarea y según los hilos.
//!
//! `cargo run --release -p mn-learn --example throughput`

use std::error::Error;
use std::time::{Duration, Instant};

use mn_learn::tasks::{CartPole, Pendulum};
use mn_learn::{End, Environment, Fleet, Outcome, Random};
use mn_math::Vec3;
use mn_model::{Base, LinkId, Model, Plane, UrdfOptions, read_urdf};
use mn_physics::{Command, FloatingBase, RobotId, Settings, World, WorldError};
use rayon::ThreadPoolBuilder;

type Outcomes<T> = Result<T, Box<dyn Error + Send + Sync>>;

const COPIES: usize = 256;
const MEASURE: Duration = Duration::from_millis(1200);

/// El cuadrúpedo con órdenes al azar alrededor de estar de pie: contactos, motores y caídas, que es lo que
/// cuesta de verdad.
#[derive(Clone)]
struct Flailing {
    world: World,
    robot: RobotId,
    motors: Vec<(LinkId, f64)>,
    steps: u32,
}

impl Flailing {
    fn new() -> Outcomes<Self> {
        let text = include_str!("../../../robots/quadruped.urdf");
        let options = UrdfOptions {
            base: Base::Floating,
            friction: 0.8,
        };
        let urdf = read_urdf(text, options)?;
        let mut world = World::new(Settings::new(0.002))?;
        world.set_gravity(Vec3::Z * -9.81)?;
        world.add_plane(Plane::GROUND, 0.8)?;
        let robot = world.add_robot(Model::new(&urdf.spec)?);
        world.robot_mut(robot).fit(&urdf.drives)?;
        let model = world.robot(robot).model();
        let motors = urdf
            .drives
            .iter()
            .filter_map(|drive| {
                let rest = match drive.joint.rsplit('_').next()? {
                    "flexion" => 0.7,
                    "knee" => -1.4,
                    _ => 0.0,
                };
                Some((model.find_joint(&drive.joint)?, rest))
            })
            .collect();
        Ok(Self {
            world,
            robot,
            motors,
            steps: 0,
        })
    }

    fn height(&self) -> f64 {
        let base = self.world.robot(self.robot).state().base;
        base.map_or(0.0, |base| base.position.z)
    }
}

impl Environment for Flailing {
    fn observation_size(&self) -> usize {
        1
    }

    fn action_size(&self) -> usize {
        self.motors.len()
    }

    fn longest_episode(&self) -> u32 {
        u32::MAX
    }

    fn solved(&self) -> bool {
        false
    }

    fn reset(&mut self, _: &mut Random, observation: &mut [f32]) -> Result<(), WorldError> {
        self.steps = 0;
        let robot = self.world.robot_mut(self.robot);
        robot.reset();
        let state = robot.state_mut();
        state.base = Some(FloatingBase {
            position: Vec3::Z * 0.21,
            ..FloatingBase::AT_REST
        });
        for (position, (_, rest)) in state.positions.iter_mut().zip(&self.motors) {
            *position = *rest;
        }
        observation[0] = self.height() as f32;
        Ok(())
    }

    fn step(
        &mut self,
        action: &[f32],
        _: &mut Random,
        observation: &mut [f32],
    ) -> Result<Outcome, WorldError> {
        let robot = self.world.robot_mut(self.robot);
        for (&(link, rest), &action) in self.motors.iter().zip(action) {
            robot.command(link, Command::Position(rest + 0.3 * f64::from(action)))?;
        }
        for _ in 0..10 {
            self.world.step()?;
        }
        self.steps += 1;
        observation[0] = self.height() as f32;
        Ok(Outcome {
            reward: 0.0,
            end: (self.steps >= 500).then_some(End::TimeUp),
        })
    }
}

/// Pasos de control por segundo, sumando todas las copias.
fn measure<E: Environment + Clone + Sync>(task: &E, threads: usize) -> Outcomes<f64> {
    let pool = ThreadPoolBuilder::new().num_threads(threads).build()?;
    pool.install(|| {
        let mut fleet = Fleet::new(vec![task.clone(); COPIES], 0)?;
        let mut random = Random::new(1, 0);
        let mut actions = vec![0.0f32; COPIES * fleet.action_size()];
        let mut done = 0;
        let start = Instant::now();
        while start.elapsed() < MEASURE {
            actions.fill_with(|| random.between(-1.0, 1.0) as f32);
            fleet.step(&actions)?;
            done += COPIES;
        }
        Ok(done as f64 / start.elapsed().as_secs_f64())
    })
}

/// `physics` son los pasos de física que hay en uno de control.
fn report<E: Environment + Clone + Sync>(
    name: &str,
    task: &E,
    physics: f64,
    timestep: f64,
) -> Outcomes<()> {
    let most = std::thread::available_parallelism()?.get();
    let mut alone = 0.0;
    let mut threads = 1;
    loop {
        let rate = measure(task, threads)?;
        if threads == 1 {
            alone = rate;
        }
        println!(
            "{name:<10} {threads:>2} threads  {rate:>9.0} actions/s  {:>10.0} physics steps/s  {:>6.0}x real time  {:.1}x",
            rate * physics,
            rate * physics * timestep,
            rate / alone
        );
        if threads == most {
            return Ok(());
        }
        threads = (2 * threads).min(most);
    }
}

fn main() -> Outcomes<()> {
    report("pendulum", &Pendulum::new()?, 10.0, 0.005)?;
    report("cart-pole", &CartPole::new()?, 4.0, 0.005)?;
    report("quadruped", &Flailing::new()?, 10.0, 0.002)
}
