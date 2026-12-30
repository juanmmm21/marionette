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
