use std::fs::{self, File, TryLockError};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use mn_learn::{Checkpoint, Episode, Policy, Report};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::settings::{Settings, TaskName};

#[derive(Debug, Error)]
pub enum RunError {
    #[error("{path}: {source}")]
    File { path: PathBuf, source: io::Error },
    #[error("{path}: {message}")]
    Content { path: PathBuf, message: String },
    #[error("{0} already has a training: resume it, or choose another folder")]
    Taken(PathBuf),
    #[error("another process is training in {0}")]
    Busy(PathBuf),
}

/// Lo que hace falta para usar un robot ya enseñado.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lesson {
    pub task: TaskName,
    pub policy: Policy,
}

/// La carpeta de un entrenamiento. Mientras vive, nadie más escribe en ella.
#[derive(Debug)]
pub struct Run {
    folder: PathBuf,
    curve: File,
    /// Lo suelta el sistema al cerrarse el fichero, aunque el programa muera de golpe.
    _lock: File,
}

const SETTINGS: &str = "settings.toml";
const CHECKPOINT: &str = "checkpoint.json";
const POLICY: &str = "policy.json";
const CURVE: &str = "curve.csv";
const LOCK: &str = "lock";
const HEADER: &str =
    "iteration,steps,episodes,reward,length,solved,divergence,value_error,width,rate";

impl Run {
    /// Prepara la carpeta de un entrenamiento nuevo.
    pub fn create(folder: &Path, settings: &Settings) -> Result<Self, RunError> {
        fs::create_dir_all(folder).map_err(at(folder))?;
        let lock = lock(folder)?;
        let path = folder.join(SETTINGS);
        if path.try_exists().map_err(at(&path))? {
            return Err(RunError::Taken(folder.to_path_buf()));
        }
        let text = toml::to_string(settings).map_err(|e| content(&path, &e))?;
        replace(&path, text.as_bytes())?;
        let curve = start_curve(folder, 0)?;
        Ok(Self {
            folder: folder.to_path_buf(),
            curve,
            _lock: lock,
        })
    }

    /// Abre un entrenamiento que ya existía. Si no le dio tiempo a guardar nada, no hay punto de partida.
    pub fn open(folder: &Path) -> Result<(Self, Settings, Option<Checkpoint>), RunError> {
        // Antes que el cerrojo, para no dejar un fichero en una carpeta que no es de un entrenamiento.
        let settings = read_settings(&folder.join(SETTINGS))?;
        let lock = lock(folder)?;
        let path = folder.join(CHECKPOINT);
        let saved: Option<Checkpoint> = if path.try_exists().map_err(at(&path))? {
            Some(read_json(&path)?)
        } else {
            None
        };
        let curve = start_curve(folder, saved.as_ref().map_or(0, Checkpoint::iteration))?;
        let run = Self {
            folder: folder.to_path_buf(),
            curve,
            _lock: lock,
        };
        Ok((run, settings, saved))
    }

    /// Apunta una vuelta.
    pub fn record(&mut self, report: &Report) -> Result<(), RunError> {
        let average = averages(&report.episodes).map_or_else(
            || ",,".to_owned(),
            |a| format!("{},{},{}", a.reward, a.length, a.solved),
        );
        let line = format!(
            "{},{},{},{average},{},{},{},{}\n",
            report.iteration,
            report.steps,
            report.episodes.len(),
            report.divergence,
            report.value_error,
            report.width,
            report.rate,
        );
        let path = self.folder.join(CURVE);
        self.curve.write_all(line.as_bytes()).map_err(at(&path))
    }

    /// Guarda dónde va. La curva, primero: lo que le sobre se quita al reanudar, pero lo que falte no vuelve.
    pub fn save(&mut self, saved: &Checkpoint, lesson: &Lesson) -> Result<(), RunError> {
        let path = self.folder.join(CURVE);
        self.curve.sync_all().map_err(at(&path))?;
        write_json(&self.folder.join(POLICY), lesson)?;
        write_json(&self.folder.join(CHECKPOINT), saved)
    }
}

/// Lo aprendido en una carpeta de entrenamiento, o en un fichero suelto.
pub fn read_lesson(path: &Path) -> Result<Lesson, RunError> {
    if path.is_dir() {
        read_json(&path.join(POLICY))
    } else {
        read_json(path)
    }
}

pub fn read_settings(path: &Path) -> Result<Settings, RunError> {
    let text = fs::read_to_string(path).map_err(at(path))?;
    toml::from_str(&text).map_err(|e| content(path, &e))
}

/// Cómo fueron unos cuantos episodios, de media.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Average {
    pub reward: f64,
    pub length: f64,
    /// Qué parte acabó como se quería.
    pub solved: f64,
}

/// La media, si hay algún episodio.
pub fn averages(episodes: &[Episode]) -> Option<Average> {
    let average = |value: fn(&Episode) -> f64| {
        episodes.iter().map(value).sum::<f64>() / episodes.len() as f64
    };
    (!episodes.is_empty()).then(|| Average {
        reward: average(|e| e.reward),
        length: average(|e| f64::from(e.steps)),
        solved: average(|e| f64::from(u8::from(e.solved))),
    })
}

fn at(path: &Path) -> impl FnOnce(io::Error) -> RunError {
    let path = path.to_path_buf();
    move |source| RunError::File { path, source }
}

fn content(path: &Path, error: &dyn std::fmt::Display) -> RunError {
    RunError::Content {
        path: path.to_path_buf(),
        message: error.to_string(),
    }
}

fn lock(folder: &Path) -> Result<File, RunError> {
    let path = folder.join(LOCK);
    let file = File::create(&path).map_err(at(&path))?;
    match file.try_lock() {
        Ok(()) => Ok(file),
        Err(TryLockError::WouldBlock) => Err(RunError::Busy(folder.to_path_buf())),
        Err(TryLockError::Error(source)) => Err(RunError::File { path, source }),
    }
}

fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T, RunError> {
    let text = fs::read_to_string(path).map_err(at(path))?;
    serde_json::from_str(&text).map_err(|e| content(path, &e))
}

fn write_json<T: Serialize>(path: &Path, value: &T) -> Result<(), RunError> {
    let text = serde_json::to_vec(value).map_err(|e| content(path, &e))?;
    replace(path, &text)
}

/// Cambia un fichero por otro de golpe: quien lo lea ve el viejo entero o el nuevo entero.
pub fn replace(path: &Path, bytes: &[u8]) -> Result<(), RunError> {
    let mut name = path.as_os_str().to_owned();
    name.push(".new");
    let new = PathBuf::from(name);
    let write = || -> io::Result<()> {
        let mut file = File::create(&new)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        fs::rename(&new, path)?;
        // El cambio de nombre es de la carpeta, y también tiene que llegar al disco.
        if let Some(folder) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            File::open(folder)?.sync_all()?;
        }
        Ok(())
    };
    write().map_err(at(path))
}

/// Deja la curva hasta la vuelta `last`, sin lo que se hiciera después ni una línea a medias, y lista para
/// seguir.
fn start_curve(folder: &Path, last: u64) -> Result<File, RunError> {
    let path = folder.join(CURVE);
    let old = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == io::ErrorKind::NotFound => String::new(),
        Err(error) => return Err(at(&path)(error)),
    };
    let mut kept = format!("{HEADER}\n");
    for line in old.split_inclusive('\n').skip(1) {
        let iteration = line.split(',').next().and_then(|n| n.parse::<u64>().ok());
        if line.ends_with('\n') && iteration.is_some_and(|n| n <= last) {
            kept.push_str(line);
        }
    }
    replace(&path, kept.as_bytes())?;
    File::options().append(true).open(&path).map_err(at(&path))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn a_curve_loses_only_what_was_not_saved() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join(CURVE);
        drop(start_curve(folder.path(), 0).unwrap());
        assert_eq!(fs::read_to_string(&path).unwrap(), format!("{HEADER}\n"));

        // La última línea se quedó a medias, y parece la dos.
        fs::write(&path, format!("{HEADER}\n1,a\n2,b\n3,c\n2")).unwrap();
        let mut curve = start_curve(folder.path(), 2).unwrap();
        curve.write_all(b"3,d\n").unwrap();
        let text = fs::read_to_string(&path).unwrap();
        assert_eq!(text, format!("{HEADER}\n1,a\n2,b\n3,d\n"));

        // Si no se entiende, no se borra.
        fs::write(&path, [0xff, 0xfe]).unwrap();
        assert!(start_curve(folder.path(), 2).is_err());
        assert_eq!(fs::read(&path).unwrap(), [0xff, 0xfe]);
    }

    #[test]
    fn averages_need_something_to_average() {
        assert_eq!(averages(&[]), None);
        let episode = |reward, steps, solved| Episode {
            reward,
            steps,
            solved,
        };
        let episodes = [
            episode(1.0, 10, true),
            episode(4.0, 20, false),
            episode(4.0, 30, false),
            episode(3.0, 40, false),
        ];
        let expected = Average {
            reward: 3.0,
            length: 25.0,
            solved: 0.25,
        };
        assert_eq!(averages(&episodes), Some(expected));
    }
}
