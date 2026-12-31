use thiserror::Error;

/// Por qué una descripción no es un robot que se pueda simular.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum ModelError {
    #[error("the robot has no links")]
    NoLinks,
    #[error("two links are called \"{0}\"")]
    DuplicateLink(String),
    #[error("two joints are called \"{0}\"")]
    DuplicateJoint(String),
    #[error("joint \"{joint}\" refers to link \"{link}\", which does not exist")]
    UnknownLink { joint: String, link: String },
    #[error("link \"{link}\" is the child of two joints, \"{first}\" and \"{second}\"")]
    SeveralParents {
        link: String,
        first: String,
        second: String,
    },
    #[error("links \"{first}\" and \"{second}\" both have no parent: a robot has a single base")]
    SeveralBases { first: String, second: String },
    #[error("link \"{link}\" is its own ancestor: closed loops are not supported")]
    Loop { link: String },
    #[error("the pose of the base is not finite")]
    NonFiniteBase,
    #[error("the origin of joint \"{joint}\" is not finite")]
    NonFiniteOrigin { joint: String },
    #[error(
        "a shape of link \"{link}\" needs a finite pose, positive sizes and a friction of zero or more"
    )]
    InvalidCollider { link: String },
    #[error("joint \"{joint}\" needs a lower limit below the upper one, got {lower} and {upper}")]
    InvalidLimits {
        joint: String,
        lower: f64,
        upper: f64,
    },
    #[error(
        "joint \"{joint}\" would move link \"{link}\" with no effort: the link and whatever is fixed to it have no {missing}"
    )]
    NoInertia {
        joint: String,
        link: String,
        missing: &'static str,
    },
    #[error(
        "the floating base \"{link}\" and whatever is fixed to it need mass, and inertia about every axis"
    )]
    NoBaseInertia { link: String },
}
