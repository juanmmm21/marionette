//! Lector de URDF. Qué se acepta y qué no está en el ADR 0011.

use mn_math::{MathError, RigidInertia, Rotation, SymMat3, Transform, UnitVec3, Vec3};
use roxmltree::{Document, Node};
use thiserror::Error;

use crate::{Base, Collider, JointKind, JointLimits, JointSpec, LinkSpec, ModelSpec, Shape};

/// Lo que un URDF no dice.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UrdfOptions {
    pub base: Base,
    /// Rozamiento de los eslabones que no traen el suyo.
    pub friction: f64,
}

/// Lo que se saca de un URDF.
#[derive(Debug, Clone, PartialEq)]
pub struct Urdf {
    /// Aún sin comprobar: lo hace [`Model::new`](crate::Model::new).
    pub spec: ModelSpec,
    /// Uno por articulación que se mueve, en el orden del fichero.
    pub drives: Vec<Drive>,
    /// Lo que se ha cambiado o dejado fuera.
    pub notes: Vec<Note>,
}

/// Lo que frena y mueve a una articulación, según el fichero.
#[derive(Debug, Clone, PartialEq)]
pub struct Drive {
    pub joint: String,
    /// Rozamiento viscoso.
    pub damping: f64,
    /// Rozamiento seco.
    pub friction: f64,
    /// Los límites de esfuerzo y de velocidad. Una articulación `continuous` puede no traerlos.
    pub effort: Option<f64>,
    pub velocity: Option<f64>,
    pub servo: Option<Servo>,
}

/// El lazo de posición de un motor y su rotor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Servo {
    pub stiffness: f64,
    pub damping: f64,
    /// Vista desde la articulación.
    pub rotor_inertia: f64,
    /// Segundos.
    pub delay: f64,
}

/// Algo que no se ha leído tal cual.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Note {
    pub line: u32,
    pub link: String,
    pub change: Change,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Change {
    /// Con una malla no se choca: el eslabón se queda sin esa forma.
    MeshLeftOut,
    /// Un cilindro más ancho que largo no se parece a una cápsula: también se queda fuera.
    ShortCylinderLeftOut,
    /// Ahora es una cápsula igual de larga y de gruesa.
    CylinderRounded,
    /// Era imposible por poco, y se han subido sus momentos.
    InertiaRaised,
}

#[derive(Debug, Clone, PartialEq, Error)]
pub enum UrdfError {
    #[error("this is not valid XML: {0}")]
    Xml(String),
    #[error("the file describes a <{0}>, not a <robot>")]
    NotARobot(String),
    #[error("line {line}: <{element}> needs a <{child}>")]
    MissingElement {
        line: u32,
        element: String,
        child: &'static str,
    },
    #[error("line {line}: <{element}> needs the attribute \"{attribute}\"")]
    MissingAttribute {
        line: u32,
        element: String,
        attribute: &'static str,
    },
    #[error("line {line}: \"{attribute}\" should be {expected}, not \"{value}\"")]
    BadValue {
        line: u32,
        attribute: &'static str,
        expected: &'static str,
        value: String,
    },
    #[error("line {line}: joint \"{joint}\" is {what}, which cannot be simulated")]
    UnsupportedJoint {
        line: u32,
        joint: String,
        what: String,
    },
    #[error("line {line}: the inertia of link \"{link}\" is wrong: {source}")]
    BadInertia {
        line: u32,
        link: String,
        source: MathError,
    },
}

/// Lee un robot de un texto en URDF.
///
/// # Errors
///
/// Si no es XML, le falta algo, algún número no lo es o pide algo que el motor no sabe simular. El error
/// dice en qué línea. Que el robot tenga sentido lo comprueba después [`Model::new`](crate::Model::new).
pub fn read_urdf(text: &str, options: UrdfOptions) -> Result<Urdf, UrdfError> {
    let document = Document::parse(text).map_err(|error| UrdfError::Xml(error.to_string()))?;
    let robot = document.root_element();
    if !robot.has_tag_name("robot") {
        return Err(UrdfError::NotARobot(robot.tag_name().name().to_owned()));
    }
    let mut urdf = Urdf {
        spec: ModelSpec {
            name: robot.attribute("name").unwrap_or("robot").to_owned(),
            base: options.base,
            links: Vec::new(),
            joints: Vec::new(),
        },
        drives: Vec::new(),
        notes: Vec::new(),
    };
    for node in children(robot, "link") {
        let link = read_link(node, options, &mut urdf.notes)?;
        urdf.spec.links.push(link);
    }
    for node in children(robot, "joint") {
        let joint = read_joint(node)?;
        if joint.kind != JointKind::Fixed {
            urdf.drives.push(read_drive(node, &joint.name)?);
        }
        urdf.spec.joints.push(joint);
    }
    Ok(urdf)
}

fn read_link(
    node: Node<'_, '_>,
    options: UrdfOptions,
    notes: &mut Vec<Note>,
) -> Result<LinkSpec, UrdfError> {
    let name = text(node, "name")?.to_owned();
    let inertia = match child(node, "inertial") {
        Some(inertial) => read_inertia(inertial, &name, notes)?,
        None => RigidInertia::ZERO,
    };
    let grip = child(node, "contact").and_then(|contact| child(contact, "lateral_friction"));
    let friction = grip.map_or(Ok(options.friction), |grip| number(grip, "value"))?;
    let mut colliders = Vec::new();
    for collision in children(node, "collision") {
        let geometry = needed(collision, "geometry")?;
        let (shape, change) = read_shape(geometry)?;
        if let Some(change) = change {
            notes.push(Note {
                line: line(geometry),
                link: name.clone(),
                change,
            });
        }
        if let Some(shape) = shape {
            colliders.push(Collider {
                shape,
                pose: read_origin(collision)?,
                friction,
            });
        }
    }
    Ok(LinkSpec {
        name,
        inertia,
        colliders,
    })
}

fn read_inertia(
    node: Node<'_, '_>,
    link: &str,
    notes: &mut Vec<Note>,
) -> Result<RigidInertia, UrdfError> {
    let mass = number(needed(node, "mass")?, "value")?;
    let tensor = needed(node, "inertia")?;
    let written = SymMat3 {
        xx: number(tensor, "ixx")?,
        yy: number(tensor, "iyy")?,
        zz: number(tensor, "izz")?,
        xy: number_or(tensor, "ixy", 0.0)?,
        xz: number_or(tensor, "ixz", 0.0)?,
        yz: number_or(tensor, "iyz", 0.0)?,
    };
    // Así se escribe un marco sin cuerpo en muchos ficheros.
    if mass == 0.0 && written == SymMat3::ZERO {
        return Ok(RigidInertia::ZERO);
    }
    let origin = read_origin(node)?;
    let turned = written.congruence(origin.rotation.matrix());
    let build = |moments| RigidInertia::new(mass, origin.translation, moments);
    let raised = |by: f64| turned + SymMat3::diagonal(by, by, by);
    let error = match build(turned) {
        Ok(inertia) => return Ok(inertia),
        Err(error) => error,
    };
    if error == MathError::ImpossibleInertia {
        /// Lo que puede fallar un número escrito con dos cifras, en parte de la traza.
        const MOST: f64 = 0.01;
        let most = MOST * turned.trace();
        // La menor subida que vale, a medias entre la última que no y la primera que sí. Con cuarenta
        // vueltas no queda más que redondeo.
        if let Ok(mut best) = build(raised(most)) {
            let (mut low, mut high) = (0.0, most);
            for _ in 0..40 {
                let middle = 0.5 * (low + high);
                match build(raised(middle)) {
                    Ok(inertia) => (best, high) = (inertia, middle),
                    Err(_) => low = middle,
                }
            }
            notes.push(Note {
                line: line(tensor),
                link: link.to_owned(),
                change: Change::InertiaRaised,
            });
            return Ok(best);
        }
    }
    Err(UrdfError::BadInertia {
        line: line(node),
        link: link.to_owned(),
        source: error,
    })
}

fn read_shape(geometry: Node<'_, '_>) -> Result<(Option<Shape>, Option<Change>), UrdfError> {
    if let Some(node) = child(geometry, "sphere") {
        let radius = number(node, "radius")?;
        return Ok((Some(Shape::Sphere { radius }), None));
    }
    if let Some(node) = child(geometry, "box") {
        let half_size = vector(node, "size")? * 0.5;
        return Ok((Some(Shape::Box { half_size }), None));
    }
    if let Some(node) = child(geometry, "capsule") {
        let shape = Shape::Capsule {
            radius: number(node, "radius")?,
            half_length: 0.5 * number(node, "length")?,
        };
        return Ok((Some(shape), None));
    }
    if let Some(node) = child(geometry, "cylinder") {
        let (radius, length) = (number(node, "radius")?, number(node, "length")?);
        let half_length = 0.5 * length - radius;
        return Ok(if half_length > 0.0 {
            let shape = Shape::Capsule {
                radius,
                half_length,
            };
            (Some(shape), Some(Change::CylinderRounded))
        } else {
            (None, Some(Change::ShortCylinderLeftOut))
        });
    }
    if child(geometry, "mesh").is_some() {
        return Ok((None, Some(Change::MeshLeftOut)));
    }
    Err(UrdfError::MissingElement {
        line: line(geometry),
        element: "geometry".to_owned(),
        child: "sphere>, <box>, <capsule>, <cylinder> or <mesh",
    })
}

fn read_joint(node: Node<'_, '_>) -> Result<JointSpec, UrdfError> {
    let name = text(node, "name")?.to_owned();
    let unsupported = |what: &str| UrdfError::UnsupportedJoint {
        line: line(node),
        joint: name.clone(),
        what: what.to_owned(),
    };
    if child(node, "mimic").is_some() {
        return Err(unsupported("a copy of another one"));
    }
    let limits = || {
        let limit = needed(node, "limit")?;
        let (lower, upper) = (
            number_or(limit, "lower", 0.0)?,
            number_or(limit, "upper", 0.0)?,
        );
        Ok(JointLimits::new(lower, upper))
    };
    let kind = match text(node, "type")? {
        "fixed" => JointKind::Fixed,
        "revolute" => JointKind::Revolute {
            axis: read_axis(node)?,
            limits: limits()?,
        },
        "continuous" => JointKind::Revolute {
            axis: read_axis(node)?,
            limits: JointLimits::UNLIMITED,
        },
        "prismatic" => JointKind::Prismatic {
            axis: read_axis(node)?,
            limits: limits()?,
        },
        other => return Err(unsupported(other)),
    };
    Ok(JointSpec {
        parent: text(needed(node, "parent")?, "link")?.to_owned(),
        child: text(needed(node, "child")?, "link")?.to_owned(),
        origin: read_origin(node)?,
        kind,
        name,
    })
}

fn read_axis(node: Node<'_, '_>) -> Result<UnitVec3, UrdfError> {
    let Some(axis) = child(node, "axis") else {
        return Ok(UnitVec3::X);
    };
    UnitVec3::new(vector(axis, "xyz")?)
        .map_err(|_| bad_value(axis, "xyz", "a direction other than zero"))
}

fn read_drive(node: Node<'_, '_>, joint: &str) -> Result<Drive, UrdfError> {
    let (dynamics, limit) = (child(node, "dynamics"), child(node, "limit"));
    let drag = |name| dynamics.map_or(Ok(0.0), |dynamics| number_or(dynamics, name, 0.0));
    let most = |name| limit.map(|limit| number(limit, name)).transpose();
    let servo = child(node, "motor")
        .map(|motor| {
            // Sin sus límites no se sabe cuánto da.
            needed(node, "limit")?;
            Ok(Servo {
                stiffness: number(motor, "stiffness")?,
                damping: number(motor, "damping")?,
                rotor_inertia: number_or(motor, "rotor_inertia", 0.0)?,
                delay: number_or(motor, "delay", 0.0)?,
            })
        })
        .transpose()?;
    Ok(Drive {
        joint: joint.to_owned(),
        damping: drag("damping")?,
        friction: drag("friction")?,
        effort: most("effort")?,
        velocity: most("velocity")?,
        servo,
    })
}

/// La pose de `<origin>`. Los ángulos son giros alrededor de los ejes fijos X, Y y Z, en ese orden.
fn read_origin(node: Node<'_, '_>) -> Result<Transform, UrdfError> {
    let Some(origin) = child(node, "origin") else {
        return Ok(Transform::IDENTITY);
    };
    let part = |name| origin.attribute(name).map(|_| vector(origin, name));
    let xyz = part("xyz").unwrap_or(Ok(Vec3::ZERO))?;
    let rpy = part("rpy").unwrap_or(Ok(Vec3::ZERO))?;
    let turn = Rotation::from_axis_angle;
    let rotation = turn(UnitVec3::Z, rpy.z) * turn(UnitVec3::Y, rpy.y) * turn(UnitVec3::X, rpy.x);
    Ok(Transform::new(rotation, xyz))
}

fn children<'a, 'input>(
    node: Node<'a, 'input>,
    name: &'static str,
) -> impl Iterator<Item = Node<'a, 'input>> {
    node.children()
        .filter(move |child| child.has_tag_name(name))
}

fn child<'a, 'input>(node: Node<'a, 'input>, name: &'static str) -> Option<Node<'a, 'input>> {
    children(node, name).next()
}

fn needed<'a, 'input>(
    node: Node<'a, 'input>,
    name: &'static str,
) -> Result<Node<'a, 'input>, UrdfError> {
    child(node, name).ok_or_else(|| UrdfError::MissingElement {
        line: line(node),
        element: node.tag_name().name().to_owned(),
        child: name,
    })
}

fn text<'a>(node: Node<'a, '_>, name: &'static str) -> Result<&'a str, UrdfError> {
    node.attribute(name)
        .ok_or_else(|| UrdfError::MissingAttribute {
            line: line(node),
            element: node.tag_name().name().to_owned(),
            attribute: name,
        })
}

fn number(node: Node<'_, '_>, name: &'static str) -> Result<f64, UrdfError> {
    let value = text(node, name)?.trim().parse::<f64>().ok();
    value
        .filter(|value| value.is_finite())
        .ok_or_else(|| bad_value(node, name, "a number"))
}

fn number_or(node: Node<'_, '_>, name: &'static str, missing: f64) -> Result<f64, UrdfError> {
    if node.has_attribute(name) {
        number(node, name)
    } else {
        Ok(missing)
    }
}

fn vector(node: Node<'_, '_>, name: &'static str) -> Result<Vec3, UrdfError> {
    let wrong = || bad_value(node, name, "three numbers");
    let mut parts = text(node, name)?.split_whitespace().map(str::parse::<f64>);
    let mut next = || {
        let part = parts.next()?.ok()?;
        part.is_finite().then_some(part)
    };
    let (x, y, z) = (next(), next(), next());
    match (x, y, z, parts.next()) {
        (Some(x), Some(y), Some(z), None) => Ok(Vec3::new(x, y, z)),
        _ => Err(wrong()),
    }
}

fn bad_value(node: Node<'_, '_>, name: &'static str, expected: &'static str) -> UrdfError {
    UrdfError::BadValue {
        line: line(node),
        attribute: name,
        expected,
        value: node.attribute(name).unwrap_or_default().to_owned(),
    }
}

fn line(node: Node<'_, '_>) -> u32 {
    node.document().text_pos_at(node.range().start).row
}
