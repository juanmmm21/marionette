use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Error)]
pub enum DynamicsError {
    #[error("the {what} do not fit this robot: were they made for another one?")]
    Mismatch { what: &'static str },
    #[error("the {what} of link \"{link}\" is not finite")]
    NonFinite { what: &'static str, link: String },
    #[error(
        "link \"{link}\" has no inertia left to resist its motion: the masses of the robot are too far apart"
    )]
    Singular { link: String },
}

#[derive(Debug, Clone, PartialEq, Error)]
pub enum SimulationError {
    #[error("the time step must be a positive number of seconds, got {0}")]
    InvalidTimestep(f64),
    #[error("the {what} of joint \"{joint}\" cannot be {value}")]
    InvalidJoint {
        joint: String,
        what: &'static str,
        value: f64,
    },
    #[error("joint \"{0}\" is not one of those that move in this robot")]
    NotAMovingJoint(String),
    #[error("joint \"{0}\" has no motor to command")]
    NoMotor(String),
    /// El primer paso es el cero.
    #[error("step {step} failed: {source}")]
    Step { step: u64, source: DynamicsError },
}
