use std::collections::{BTreeMap, BTreeSet};

use mn_math::{RigidInertia, Rotation, Transform, Vec3};

use crate::{Base, Collider, JointKind, JointSpec, LinkSpec, ModelError, ModelSpec};

/// Posición de un eslabón en [`Model::links`]. Tiene tipo propio para no confundirla con la de una
/// articulación en el estado, que se salta las fijas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LinkId(usize);

impl LinkId {
    pub const BASE: Self = Self(0);

    #[must_use]
    pub const fn index(self) -> usize {
        self.0
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Link {
    pub name: String,
    pub inertia: RigidInertia,
    pub colliders: Vec<Collider>,
    /// La articulación que lo une a su padre. Solo le falta a la base.
    pub joint: Option<Joint>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Joint {
    pub name: String,
    pub parent: LinkId,
    /// Pose del hijo en el padre con la articulación en cero.
    pub origin: Transform,
    pub kind: JointKind,
    /// Su sitio en los vectores de posiciones y velocidades. Una articulación fija no tiene.
    pub coordinate: Option<usize>,
}

impl Joint {
    /// Pose del hijo en el padre.
    #[must_use]
    pub fn pose(&self, position: f64) -> Transform {
        self.origin * self.kind.displacement(position)
    }
}

/// Robot comprobado: un árbol en el que todo lo que se mueve tiene inercia.
#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    name: String,
    base: Base,
    links: Vec<Link>,
    coordinate_count: usize,
}

impl Model {
    /// # Errors
    ///
    /// Si los eslabones no forman un solo árbol, hay nombres repetidos, algún número no vale o algo se
    /// movería sin tener inercia. El error dice qué eslabón o articulación es.
    pub fn new(spec: &ModelSpec) -> Result<Self, ModelError> {
        if let Base::Fixed(pose) = spec.base
            && !pose.is_finite()
        {
            return Err(ModelError::NonFiniteBase);
        }
        check_joints(&spec.joints)?;
        check_colliders(&spec.links)?;
        let (links, coordinate_count) = sort_links(spec)?;
        check_inertias(spec.base, &links)?;
        Ok(Self {
            name: spec.name.clone(),
            base: spec.base,
            links,
            coordinate_count,
        })
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub const fn base(&self) -> Base {
        self.base
    }

    /// Empieza por la base, y cada eslabón va después de su padre.
    #[must_use]
    pub fn links(&self) -> &[Link] {
        &self.links
    }

    /// Los de todos los eslabones, en el orden de [`links`](Self::links).
    pub fn link_ids(&self) -> impl Iterator<Item = LinkId> + use<> {
        (0..self.links.len()).map(LinkId)
    }

    /// Cambia lo que pesa un eslabón. Si con eso algo se quedara sin inercia, no cambia nada.
    ///
    /// # Errors
    ///
    /// Si el robot no podría haberse creado así.
    ///
    /// # Panics
    ///
    /// Si `link` es de un robot con más eslabones que este.
    pub fn set_inertia(&mut self, link: LinkId, inertia: RigidInertia) -> Result<(), ModelError> {
        let before = std::mem::replace(&mut self.links[link.0].inertia, inertia);
        let checked = check_inertias(self.base, &self.links);
        if checked.is_err() {
            self.links[link.0].inertia = before;
        }
        checked
    }

    /// Cuántas articulaciones se mueven. No cuenta la base libre.
    #[must_use]
    pub const fn coordinate_count(&self) -> usize {
        self.coordinate_count
    }

    #[must_use]
    pub fn find_link(&self, name: &str) -> Option<LinkId> {
        self.links
            .iter()
            .position(|link| link.name == name)
            .map(LinkId)
    }

    /// El eslabón que mueve la articulación `name`.
    #[must_use]
    pub fn find_joint(&self, name: &str) -> Option<LinkId> {
        self.links
            .iter()
            .position(|link| link.joint.as_ref().is_some_and(|joint| joint.name == name))
            .map(LinkId)
    }
}

fn check_joints(joints: &[JointSpec]) -> Result<(), ModelError> {
    let mut names = BTreeSet::new();
    for joint in joints {
        if !names.insert(joint.name.as_str()) {
            return Err(ModelError::DuplicateJoint(joint.name.clone()));
        }
        if !joint.origin.is_finite() {
            return Err(ModelError::NonFiniteOrigin {
                joint: joint.name.clone(),
            });
        }
        if let Some(limits) = joint.kind.limits() {
            // Dos topes iguales también sobran: eso es una articulación fija. Un NaN tampoco pasa.
            let ordered = limits.lower < limits.upper;
            if !ordered {
                return Err(ModelError::InvalidLimits {
                    joint: joint.name.clone(),
                    lower: limits.lower,
                    upper: limits.upper,
                });
            }
        }
    }
    Ok(())
}

fn check_colliders(links: &[LinkSpec]) -> Result<(), ModelError> {
    for link in links {
        for collider in &link.colliders {
            let grips = collider.friction.is_finite() && collider.friction >= 0.0;
            if !collider.shape.is_valid() || !collider.pose.is_finite() || !grips {
                return Err(ModelError::InvalidCollider {
                    link: link.name.clone(),
                });
            }
        }
    }
    Ok(())
}

/// Un eslabón de la descripción con las articulaciones que lo tocan.
#[derive(Default, Clone)]
struct Node<'a> {
    parent: Option<(usize, &'a JointSpec)>,
    children: Vec<usize>,
}

/// Pone cada eslabón después de su padre y numera las articulaciones que se mueven.
fn sort_links(spec: &ModelSpec) -> Result<(Vec<Link>, usize), ModelError> {
    let nodes = connect(spec)?;
    let base = find_base(spec, &nodes)?;

    let mut links: Vec<Link> = Vec::with_capacity(nodes.len());
    let mut coordinate_count = 0;
    let mut sorted = vec![None; nodes.len()];
    let mut pending = vec![base];
    while let Some(current) = pending.pop() {
        let joint = nodes[current].parent.and_then(|(parent, joint)| {
            let coordinate = match joint.kind {
                JointKind::Fixed => None,
                JointKind::Revolute { .. } | JointKind::Prismatic { .. } => {
                    coordinate_count += 1;
                    Some(coordinate_count - 1)
                }
            };
            sorted[parent].map(|parent| Joint {
                name: joint.name.clone(),
                parent,
                origin: joint.origin,
                kind: joint.kind,
                coordinate,
            })
        });
        sorted[current] = Some(LinkId(links.len()));
        links.push(Link {
            name: spec.links[current].name.clone(),
            inertia: spec.links[current].inertia,
            colliders: spec.links[current].colliders.clone(),
            joint,
        });
        // Al revés, para que salgan de la pila en el orden en que se escribieron.
        pending.extend(nodes[current].children.iter().rev());
    }

    // Con una sola base y un padre como mucho, lo que no cuelga de la base cuelga de un bucle.
    match sorted.iter().position(Option::is_none) {
        Some(unreached) => Err(loop_above(spec, &nodes, unreached)),
        None => Ok((links, coordinate_count)),
    }
}

fn connect(spec: &ModelSpec) -> Result<Vec<Node<'_>>, ModelError> {
    let mut indices = BTreeMap::new();
    for (index, link) in spec.links.iter().enumerate() {
        if indices.insert(link.name.as_str(), index).is_some() {
            return Err(ModelError::DuplicateLink(link.name.clone()));
        }
    }
    let find = |joint: &JointSpec, link: &str| {
        indices
            .get(link)
            .copied()
            .ok_or_else(|| ModelError::UnknownLink {
                joint: joint.name.clone(),
                link: link.to_owned(),
            })
    };

    let mut nodes = vec![Node::default(); spec.links.len()];
    for joint in &spec.joints {
        let parent = find(joint, &joint.parent)?;
        let child = find(joint, &joint.child)?;
        if let Some((_, first)) = nodes[child].parent {
            return Err(ModelError::SeveralParents {
                link: joint.child.clone(),
                first: first.name.clone(),
                second: joint.name.clone(),
            });
        }
        nodes[child].parent = Some((parent, joint));
        nodes[parent].children.push(child);
    }
    Ok(nodes)
}

fn find_base(spec: &ModelSpec, nodes: &[Node<'_>]) -> Result<usize, ModelError> {
    if nodes.is_empty() {
        return Err(ModelError::NoLinks);
    }
    let mut orphans = (0..nodes.len()).filter(|&index| nodes[index].parent.is_none());
    match (orphans.next(), orphans.next()) {
        (None, _) => Err(loop_above(spec, nodes, 0)),
        (Some(base), None) => Ok(base),
        (Some(first), Some(second)) => Err(ModelError::SeveralBases {
            first: spec.links[first].name.clone(),
            second: spec.links[second].name.clone(),
        }),
    }
}

/// `start` puede colgar del bucle sin ser parte de él. Subiendo tantas veces como eslabones hay se
/// acaba dentro seguro.
fn loop_above(spec: &ModelSpec, nodes: &[Node<'_>], start: usize) -> ModelError {
    let inside = (0..nodes.len()).fold(start, |index, _| {
        nodes[index].parent.map_or(index, |(parent, _)| parent)
    });
    ModelError::Loop {
        link: spec.links[inside].name.clone(),
    }
}

/// Lo que queda de una inercia que debería ser cero es redondeo, de 1e-16 de su tamaño. Con cuatro
/// cifras de margen aún se acepta una varilla de un metro que gire sobre sí misma, hasta un par de
/// micras de grosor.
const ROUNDING: f64 = 1e-12;

/// Si cada cuerpo se resiste a su propia articulación, la matriz de masas es definida positiva en
/// cualquier postura. La demostración está en el ADR 0005.
fn check_inertias(base: Base, links: &[Link]) -> Result<(), ModelError> {
    // La de cada eslabón con todo lo que lleva fijo. De las hojas a la base, para que cada uno ya
    // tenga lo suyo cuando se suma a su padre.
    let mut bodies: Vec<RigidInertia> = links.iter().map(|link| link.inertia).collect();
    for (index, link) in links.iter().enumerate().rev() {
        if let Some(joint) = &link.joint
            && joint.kind == JointKind::Fixed
        {
            let carried = joint.origin.inertia_to_parent(bodies[index]);
            bodies[joint.parent.index()] += carried;
        }
    }

    for (link, body) in links.iter().zip(bodies) {
        let Some(joint) = &link.joint else {
            if base == Base::Floating && !resists_everything(body) {
                return Err(ModelError::NoBaseInertia {
                    link: link.name.clone(),
                });
            }
            continue;
        };
        let missing = match joint.kind {
            JointKind::Revolute { axis, .. } if !resists_turning(body, axis.get()) => {
                "inertia about its axis"
            }
            JointKind::Prismatic { .. } if body.mass() <= 0.0 => "mass",
            _ => continue,
        };
        return Err(ModelError::NoInertia {
            joint: joint.name.clone(),
            link: link.name.clone(),
            missing,
        });
    }
    Ok(())
}

fn resists_turning(body: RigidInertia, axis: Vec3) -> bool {
    let inertia = body.rotational();
    axis.dot(inertia * axis) > ROUNDING * inertia.trace()
}

/// Suelto en el aire, un cuerpo gira alrededor de su centro de masas: ahí es donde no puede faltarle
/// inercia en ninguna dirección.
fn resists_everything(body: RigidInertia) -> bool {
    if body.mass() <= 0.0 {
        return false;
    }
    let center = body.first_moment() * body.mass().recip();
    let at_center = Transform::new(Rotation::IDENTITY, -center)
        .inertia_to_parent(body)
        .rotational();
    // El redondeo va con la inercia de la que se parte, no con lo que queda al quitarle el centro.
    let scale = body.rotational().trace();
    if at_center.trace() <= ROUNDING * scale {
        return false;
    }
    // Ningún momento principal pasa de la suma de los otros dos. Si uno es casi cero, los otros son
    // casi la mitad de la traza cada uno, y el determinante es la cuarta parte del pequeño.
    let unit = at_center * at_center.trace().recip();
    unit.determinant() * at_center.trace() > ROUNDING * scale
}
