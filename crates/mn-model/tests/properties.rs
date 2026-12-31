//! Lo que tiene que cumplirse con cualquier robot.
#![allow(clippy::unwrap_used)]

use mn_math::{RigidInertia, SymMat3, Transform, UnitQuat, UnitVec3, Vec3};
use mn_model::{
    Base, Joint, JointKind, JointLimits, JointSpec, LinkId, LinkSpec, Model, ModelSpec,
};
use proptest::prelude::*;

fn vec3(limit: f64) -> impl Strategy<Value = Vec3> {
    let range = -limit..limit;
    (range.clone(), range.clone(), range).prop_map(|(x, y, z)| Vec3::new(x, y, z))
}

fn axis() -> impl Strategy<Value = UnitVec3> {
    vec3(1.0).prop_filter_map("a direction needs a length", |v| UnitVec3::new(v).ok())
}

fn pose() -> impl Strategy<Value = Transform> {
    (vec3(3.0), vec3(1.0)).prop_map(|(rotation, translation)| {
        Transform::new(
            UnitQuat::from_rotation_vector(rotation).to_rotation(),
            translation,
        )
    })
}

fn moving() -> impl Strategy<Value = JointKind> {
    let limits = JointLimits::new(-1.0, 2.0);
    (axis(), any::<bool>()).prop_map(move |(axis, turns)| {
        if turns {
            JointKind::Revolute { axis, limits }
        } else {
            JointKind::Prismatic { axis, limits }
        }
    })
}

/// Caja maciza de entre cinco y treinta centímetros de lado: resiste cualquier movimiento.
fn solid_box() -> impl Strategy<Value = RigidInertia> {
    let side = 0.05..0.3f64;
    (0.1..5.0f64, vec3(0.5), side.clone(), side.clone(), side).prop_map(
        |(mass, center, a, b, c)| {
            let inertia = SymMat3::diagonal(b * b + c * c, a * a + c * c, a * a + b * b);
            RigidInertia::new(mass, center, inertia * (mass / 12.0)).unwrap()
        },
    )
}

fn maybe_massless() -> impl Strategy<Value = RigidInertia> {
    prop_oneof![1 => Just(RigidInertia::ZERO), 3 => solid_box()]
}

/// Un robot escrito en desorden. El eslabón `i` se llama `link i` y cuelga de
/// otro con número menor por la articulación `joint i`.
fn robot(inertia: impl Strategy<Value = RigidInertia>) -> impl Strategy<Value = ModelSpec> {
    let kind = prop_oneof![Just(JointKind::Fixed), moving()];
    let node = (inertia, any::<prop::sample::Index>(), pose(), kind);
    let base = prop_oneof![Just(Base::Floating), pose().prop_map(Base::Fixed)];
    (base, prop::collection::vec(node, 1..10))
        .prop_flat_map(|(base, nodes)| {
            let mut links = Vec::new();
            let mut joints = Vec::new();
            for (index, (inertia, parent, origin, kind)) in nodes.into_iter().enumerate() {
                links.push(LinkSpec {
                    name: format!("link {index}"),
                    inertia,
                    colliders: Vec::new(),
                });
                if index > 0 {
                    joints.push(JointSpec {
                        name: format!("joint {index}"),
                        parent: format!("link {}", parent.index(index)),
                        child: format!("link {index}"),
                        origin,
                        kind,
                    });
                }
            }
            (
                Just(base),
                Just(links).prop_shuffle(),
                Just(joints).prop_shuffle(),
            )
        })
        .prop_map(|(base, links, joints)| ModelSpec {
            name: "random".to_owned(),
            base,
            links,
            joints,
        })
}

/// Con cajas macizas, un cuerpo resiste si alguna de sus piezas tiene masa. Se busca subiendo desde
/// cada pieza por las uniones fijas, al revés de como lo hace el modelo.
fn should_be_accepted(spec: &ModelSpec) -> bool {
    let joint_of = |link: &str| spec.joints.iter().find(|joint| joint.child == link);
    let carrier = |link: &str| {
        let mut name = link.to_owned();
        while let Some(joint) = joint_of(&name)
            && joint.kind == JointKind::Fixed
        {
            name.clone_from(&joint.parent);
        }
        name
    };
    spec.links
        .iter()
        .filter(|link| match joint_of(&link.name) {
            Some(joint) => joint.kind != JointKind::Fixed,
            None => spec.base == Base::Floating,
        })
        .all(|body| {
            spec.links
                .iter()
                .any(|piece| piece.inertia.mass() > 0.0 && carrier(&piece.name) == body.name)
        })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2000))]

    #[test]
    fn a_robot_is_accepted_only_if_every_body_has_inertia(spec in robot(maybe_massless())) {
        prop_assert_eq!(Model::new(&spec).is_ok(), should_be_accepted(&spec));
    }

    #[test]
    fn the_model_is_the_same_tree_with_parents_first(spec in robot(solid_box())) {
        let model = Model::new(&spec).unwrap();
        let links = model.links();
        prop_assert_eq!(links.len(), spec.links.len());
        prop_assert!(links[LinkId::BASE.index()].joint.is_none());

        for link in &spec.links {
            let id = model.find_link(&link.name).unwrap();
            prop_assert_eq!(links[id.index()].inertia, link.inertia);
        }
        for joint in &spec.joints {
            let id = model.find_joint(&joint.name).unwrap();
            prop_assert_eq!(Some(id), model.find_link(&joint.child));
            let found = links[id.index()].joint.as_ref().unwrap();
            prop_assert!(found.parent < id);
            prop_assert_eq!(Some(found.parent), model.find_link(&joint.parent));
            prop_assert_eq!(found.origin, joint.origin);
            prop_assert_eq!(found.kind, joint.kind);
        }

        // Las coordenadas van seguidas, en el orden de los eslabones y solo en lo que se mueve.
        let moving: Vec<&Joint> = links
            .iter()
            .filter_map(|link| link.joint.as_ref())
            .filter(|joint| joint.kind != JointKind::Fixed)
            .collect();
        let coordinates: Vec<usize> = links
            .iter()
            .filter_map(|link| link.joint.as_ref()?.coordinate)
            .collect();
        prop_assert_eq!(moving.len(), model.coordinate_count());
        prop_assert!(moving.iter().all(|joint| joint.coordinate.is_some()));
        prop_assert_eq!(coordinates, (0..model.coordinate_count()).collect::<Vec<_>>());
    }

    #[test]
    fn a_joint_moves_points_as_its_motion_says(
        kind in moving(),
        origin in pose(),
        position in -3.0..3.0f64,
        point in vec3(1.0),
    ) {
        // Diferencia centrada: se deja h²/6 por la distancia al eje, 3e-11, y el redondeo de restar
        // dos posiciones de unos pocos metros entre 2h, otro tanto.
        const STEP: f64 = 1e-5;
        const TOLERANCE: f64 = 5e-10;

        let joint = Joint {
            name: "joint".to_owned(),
            parent: LinkId::BASE,
            origin,
            kind,
            coordinate: Some(0),
        };
        let at = |position: f64| joint.pose(position).point_to_parent(point);
        let measured = (at(position + STEP) - at(position - STEP)) * (0.5 / STEP);
        let expected = joint.pose(position).rotation * kind.motion().velocity_at(point);
        prop_assert!((measured - expected).norm() < TOLERANCE);
        prop_assert_eq!(joint.pose(0.0), origin);
    }

    #[test]
    fn a_fixed_joint_does_not_move(origin in pose(), position in -3.0..3.0f64) {
        let kind = JointKind::Fixed;
        prop_assert_eq!(kind.displacement(position), Transform::IDENTITY);
        prop_assert_eq!(kind.motion(), mn_math::MotionVec::ZERO);
        prop_assert_eq!(kind.limits(), None);
        let joint = Joint {
            name: "weld".to_owned(),
            parent: LinkId::BASE,
            origin,
            kind,
            coordinate: None,
        };
        prop_assert_eq!(joint.pose(position), origin);
    }
}
