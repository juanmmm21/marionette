//! La orden entera, como la usa una persona: se para, se mata, se sigue, y tiene que salir lo mismo.
#![allow(clippy::unwrap_used)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::thread::sleep;
use std::time::{Duration, Instant};

use tempfile::TempDir;

fn order(arguments: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_marionette"));
    command.args(arguments);
    command
}

fn run(arguments: &[&str]) -> Output {
    order(arguments).output().unwrap()
}

fn good(arguments: &[&str]) -> String {
    let output = run(arguments);
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{arguments:?}: {error}");
    String::from_utf8(output.stdout).unwrap()
}

fn bad(arguments: &[&str]) -> String {
    let output = run(arguments);
    assert!(!output.status.success(), "{arguments:?}");
    String::from_utf8(output.stderr).unwrap()
}

struct Desk {
    folder: TempDir,
}

impl Desk {
    fn new(settings: &str) -> Self {
        let desk = Self {
            folder: TempDir::new().unwrap(),
        };
        fs::write(desk.path("settings.toml"), settings).unwrap();
        desk
    }

    fn path(&self, name: &str) -> PathBuf {
        self.folder.path().join(name)
    }

    fn text(&self, name: &str) -> String {
        self.path(name).to_str().unwrap().to_owned()
    }

    fn train(&self, out: &str, more: &[&str]) -> Vec<String> {
        let mut arguments = vec![
            "train".to_owned(),
            self.text("settings.toml"),
            "--out".to_owned(),
            self.text(out),
        ];
        arguments.extend(more.iter().map(|&x| x.to_owned()));
        arguments
    }
}

fn as_str(arguments: &[String]) -> Vec<&str> {
    arguments.iter().map(String::as_str).collect()
}

/// Lo que tiene que ser igual en dos carpetas, byte a byte.
fn results(folder: &Path) -> Vec<String> {
    [
        "settings.toml",
        "curve.csv",
        "checkpoint.json",
        "policy.json",
    ]
    .iter()
    .map(|name| fs::read_to_string(folder.join(name)).unwrap())
    .collect()
}

/// Lo que se espera como mucho a algo que tarda milésimas.
const PATIENCE: Duration = Duration::from_secs(20);

const SMALL: &str = "
task = \"cart-pole\"
copies = 24
iterations = 18
save_every = 3
seed = 4

[trainer]
hidden = [16, 16]
";

#[test]
fn a_training_stopped_by_the_clock_ends_like_one_that_never_stopped() {
    let desk = Desk::new(SMALL);
    good(&as_str(&desk.train("whole", &[])));
    let mut said = good(&as_str(&desk.train("parts", &["--minutes", "0.0000001"])));
    let mut times = 1;
    while said.contains("time is up") {
        said = good(&["resume", &desk.text("parts"), "--minutes", "0.0000001"]);
        times += 1;
        assert!(times <= 6, "it does not go on");
    }
    assert_eq!(times, 6);
    assert_eq!(results(&desk.path("parts")), results(&desk.path("whole")));
    let curve = fs::read_to_string(desk.path("whole/curve.csv")).unwrap();
    assert_eq!(curve.lines().count(), 19);

    let said = good(&["resume", &desk.text("parts")]);
    assert!(said.contains("nothing to do: 18"));
    // Con otra semilla sale otra cosa, o la prueba no diría nada.
    good(&as_str(&desk.train("other", &["--seed", "5"])));
    let curve = |name: &str| fs::read_to_string(desk.path(name).join("curve.csv")).unwrap();
    assert_ne!(curve("other"), curve("whole"));
}

/// Mata el proceso sin avisar cuando haya pasado `wait` desde que existe la carpeta.
fn kill_after(mut child: Child, wait: Duration) {
    sleep(wait);
    child.kill().unwrap();
    child.wait().unwrap();
}

#[test]
fn a_training_killed_at_any_moment_ends_like_one_that_never_stopped() {
    // Guarda en cada vuelta para que muchas muertes caigan mientras escribe.
    let settings = SMALL
        .replace("save_every = 3", "save_every = 1")
        .replace("iterations = 18", "iterations = 60");
    let desk = Desk::new(&settings);
    let start = Instant::now();
    good(&as_str(&desk.train("whole", &[])));
    let whole = start.elapsed();

    let arguments = desk.train("killed", &[]);
    let child = order(&as_str(&arguments))
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    while !desk.path("killed/curve.csv").exists() {
        assert!(start.elapsed() < whole + PATIENCE, "it never started");
        sleep(Duration::from_millis(1));
    }
    kill_after(child, whole / 23);
    for cut in 1..12u32 {
        let child = order(&["resume", &desk.text("killed")])
            .stdout(Stdio::null())
            .spawn()
            .unwrap();
        // Momentos repartidos que no se repiten.
        kill_after(child, whole * (cut * 7 % 12 + 1) / 60);
    }
    good(&["resume", &desk.text("killed")]);
    assert_eq!(results(&desk.path("killed")), results(&desk.path("whole")));
}

#[test]
fn what_was_learned_can_be_examined() {
    let desk = Desk::new(SMALL);
    good(&as_str(&desk.train("run", &[])));
    let exam = |policy: &str| good(&["eval", &desk.text(policy), "--episodes", "7", "--seed", "3"]);
    let said = exam("run");
    assert!(
        said.contains("episodes  7") && said.contains("/7"),
        "{said}"
    );
    assert_eq!(exam("run/policy.json"), said);

    // Una política de otra tarea se reconoce por lo que ve.
    let policy = fs::read_to_string(desk.path("run/policy.json")).unwrap();
    fs::write(
        desk.path("lie.json"),
        policy.replace("cart-pole", "pendulum"),
    )
    .unwrap();
    assert!(bad(&["eval", &desk.text("lie.json")]).contains("does not fit"));
    // Y no hay robots tan distintos que se queden sin masa.
    fs::write(desk.path("arm.json"), policy.replace("cart-pole", "reach")).unwrap();
    let far = ["eval", &desk.text("arm.json"), "--variety", "2"];
    assert!(bad(&far).contains("cannot vary 2 times"));
}

#[test]
fn an_exam_counts_the_episodes_that_went_well() {
    // Con una vuelta no se aprende nada: el péndulo aguanta los diez segundos, pero no acaba de pie.
    let desk = Desk::new("task = \"pendulum\"\ncopies = 2\niterations = 1\n");
    good(&as_str(&desk.train("run", &[])));
    let said = good(&["eval", &desk.text("run"), "--episodes", "3"]);
    assert!(said.contains("solved    0/3"), "{said}");
    assert!(said.contains("length    200.0"), "{said}");
    let settings = fs::read_to_string(desk.path("run/settings.toml")).unwrap();
    assert!(settings.contains("save_every = 20"), "{settings}");
}

#[test]
fn mistakes_are_explained_and_touch_nothing() {
    let desk = Desk::new(SMALL);
    good(&as_str(&desk.train("run", &["--minutes", "0.0000001"])));
    let before = results(&desk.path("run"));
    assert!(bad(&as_str(&desk.train("run", &[]))).contains("already has a training"));
    for minutes in ["0", "-1", "nan"] {
        let flag = format!("--minutes={minutes}");
        assert!(bad(&["resume", &desk.text("run"), &flag]).contains("positive"));
    }
    assert!(bad(&["resume", &desk.text("nowhere")]).contains("settings.toml"));
    assert!(!desk.path("nowhere").exists());
    assert_eq!(results(&desk.path("run")), before);

    // Otro proceso lo tiene cogido.
    let lock = fs::File::create(desk.path("run/lock")).unwrap();
    lock.lock().unwrap();
    assert!(bad(&["resume", &desk.text("run")]).contains("another process"));
    drop(lock);

    // Lo guardado es de una red de otro tamaño.
    let settings = fs::read_to_string(desk.path("run/settings.toml")).unwrap();
    let changed = settings.replace("hidden = [16, 16]", "hidden = [8]");
    assert_ne!(changed, settings);
    fs::write(desk.path("run/settings.toml"), changed).unwrap();
    assert!(bad(&["resume", &desk.text("run")]).contains("the policy does not fit"));

    for (from, to, said) in [
        ("cart-pole", "juggling", "unknown variant"),
        ("save_every = 3", "save_every = 0", "save_every"),
        ("copies = 24", "copies = 0", "at least one"),
        ("hidden", "hiden", "unknown field"),
    ] {
        fs::write(desk.path("settings.toml"), SMALL.replace(from, to)).unwrap();
        let error = bad(&as_str(&desk.train("wrong", &[])));
        assert!(error.contains(said), "{error}");
    }
}

#[test]
fn the_trainings_of_the_repository_are_valid() {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../trainings");
    let desk = Desk::new("");
    let mut seen = 0;
    for entry in fs::read_dir(folder).unwrap() {
        let path = entry.unwrap().path();
        // Con la primera vuelta basta para saber que se entiende y arranca.
        let text = fs::read_to_string(&path).unwrap();
        let lines = text.lines().filter(|line| !line.starts_with("save_every"));
        let text = lines.fold("save_every = 1\n".to_owned(), |text, line| {
            text + line + "\n"
        });
        fs::write(desk.path("settings.toml"), text).unwrap();
        good(&as_str(
            &desk.train(&format!("run{seen}"), &["--minutes", "0.0000001"]),
        ));
        seen += 1;
    }
    assert!(seen >= 2);
}

#[test]
fn levels_go_together_in_one_file() {
    let desk = Desk::new("");
    let policies = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../policies");
    let [hop, reach] = ["hop.json", "reach.json"].map(|name| policies.join(name));
    let (hop, reach) = (hop.to_str().unwrap(), reach.to_str().unwrap());
    let out = desk.text("levels.bin");
    let more = ["--out", &out, "--episodes", "4", "--seed", "3"];

    let said = good(&[&["pack", hop, hop][..], &more].concat());
    let levels = mn_learn::unpack(&fs::read(&out).unwrap()).unwrap();
    assert_eq!(levels.len(), 2);
    assert_eq!(levels[0], levels[1]);
    assert_eq!(levels[0].exams, 4);
    // El saltador del repositorio aprueba casi siempre, y estos cuatro también.
    assert_eq!(levels[0].solved, 4);
    // Los mismos exámenes que con `eval`, y la misma nota.
    let marks = format!("solved {}/4", levels[0].solved);
    assert_eq!(said.matches(&marks).count(), 2);
    let sheet = good(&["eval", hop, "--episodes", "4", "--seed", "3"]);
    assert!(sheet.contains(&format!("{}/4", levels[0].solved)));

    assert!(bad(&[&["pack", hop, reach][..], &more].concat()).contains("different tasks"));

    // También en la carpeta en la que se está, sin decir ninguna.
    let here = order(&[
        "pack",
        hop,
        "--out",
        "here.bin",
        "--episodes",
        "4",
        "--seed",
        "3",
    ])
    .current_dir(desk.folder.path())
    .output()
    .unwrap();
    assert!(here.status.success());
    let one = mn_learn::unpack(&fs::read(desk.path("here.bin")).unwrap()).unwrap();
    assert_eq!(one, levels[..1]);
}
