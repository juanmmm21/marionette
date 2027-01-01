//! Qué robots se aceptan, cuáles no, y qué dice el error.
#![allow(clippy::unwrap_used)]

use mn_math::{RigidInertia, Rotation, SymMat3, Transform, UnitVec3, Vec3};
use mn_model::{
    Base, Collider, JointKind, JointLimits, JointSpec, LinkId, LinkSpec, Model, ModelError,
    ModelSpec, Plane, Shape,
};

const FREE: JointLimits = JointLimits::UNLIMITED;

fn solid() -> RigidInertia {
    RigidInertia::new(
        2.0,
        Vec3::new(0.0, 0.0, 0.1),
        SymMat3::diagonal(0.01, 0.01, 0.01),
    )
    .unwrap()
}

fn point_mass(position: Vec3) -> RigidInertia {
    RigidInertia::new(1.0, position, SymMat3::ZERO).unwrap()
}

/// Varilla sin grosor de un kilo y un metro, centrada en `center` y a lo largo de `direction`.
fn thin_rod(center: Vec3, direction: UnitVec3) -> RigidInertia {
    let d = direction.get();
    let along = SymMat3 {
        xx: d.x * d.x,
        yy: d.y * d.y,
        zz: d.z * d.z,
        xy: d.x * d.y,
        xz: d.x * d.z,
        yz: d.y * d.z,
    };
    let inertia = (SymMat3::diagonal(1.0, 1.0, 1.0) - along) * (1.0 / 12.0);
    RigidInertia::new(1.0, center, inertia).unwrap()
}

fn link(name: &str, inertia: RigidInertia) -> LinkSpec {
    LinkSpec {
        name: name.to_owned(),
        inertia,
        colliders: Vec::new(),
    }
}

fn joint(name: &str, parent: &str, child: &str, kind: JointKind) -> JointSpec {
    JointSpec {
        name: name.to_owned(),
        parent: parent.to_owned(),
        child: child.to_owned(),
        origin: Transform::new(Rotation::IDENTITY, Vec3::new(0.0, 0.0, 0.5)),
        kind,
    }
}

fn revolute(axis: UnitVec3) -> JointKind {
    JointKind::Revolute { axis, limits: FREE }
}

fn prismatic(axis: UnitVec3) -> JointKind {
    JointKind::Prismatic { axis, limits: FREE }
}

/// Un brazo con el hombro, una brida fija y una pinza que se desliza.
fn arm() -> ModelSpec {
    ModelSpec {
        name: "arm".to_owned(),
        base: Base::Fixed(Transform::IDENTITY),
        links: vec![
            link("stand", RigidInertia::ZERO),
            link("upper", solid()),
            link("flange", RigidInertia::ZERO),
            link("gripper", solid()),
        ],
        joints: vec![
            joint("shoulder", "stand", "upper", revolute(UnitVec3::Y)),
            joint("bolts", "upper", "flange", JointKind::Fixed),
            joint("slide", "flange", "gripper", prismatic(UnitVec3::X)),
        ],
    }
}

/// Un solo eslabón colgado del mundo por `kind`.
fn single(kind: JointKind, inertia: RigidInertia) -> Result<Model, ModelError> {
    Model::new(&ModelSpec {
        name: "single".to_owned(),
        base: Base::Fixed(Transform::IDENTITY),
        links: vec![link("ground", RigidInertia::ZERO), link("body", inertia)],
        joints: vec![joint("pivot", "ground", "body", kind)],
    })
}

fn floating(inertia: RigidInertia) -> Result<Model, ModelError> {
    Model::new(&ModelSpec {
        name: "loose".to_owned(),
        base: Base::Floating,
        links: vec![link("body", inertia)],
        joints: vec![],
    })
}

fn rejected(change: impl FnOnce(&mut ModelSpec)) -> ModelError {
    let mut spec = arm();
    change(&mut spec);
    Model::new(&spec).unwrap_err()
}

#[test]
fn an_arm_keeps_its_data_and_numbers_only_the_joints_that_move() {
    let spec = arm();
    let model = Model::new(&spec).unwrap();
    assert_eq!(model.name(), "arm");
    assert_eq!(model.base(), spec.base);
    assert_eq!(model.coordinate_count(), 2);

    assert_eq!(model.find_link("stand"), Some(LinkId::BASE));
    assert_eq!(model.find_link("shoulder"), None);
    assert_eq!(model.find_joint("upper"), None);
    let coordinate = |name| {
        let id = model.find_joint(name).unwrap();
        model.links()[id.index()].joint.as_ref().unwrap().coordinate
    };
    assert_eq!(coordinate("shoulder"), Some(0));
    assert_eq!(coordinate("bolts"), None);
    assert_eq!(coordinate("slide"), Some(1));

    let gripper = &model.links()[model.find_joint("slide").unwrap().index()];
    assert_eq!(gripper.name, "gripper");
    assert_eq!(gripper.inertia, solid());
    assert_eq!(
        gripper.joint.as_ref().map(|joint| joint.parent),
        model.find_link("flange")
    );
}

#[test]
fn siblings_keep_the_order_they_were_written_in() {
    let mut spec = arm();
    for name in ["left", "right"] {
        spec.links.push(link(name, solid()));
        spec.joints
            .push(joint(name, "stand", name, revolute(UnitVec3::Z)));
    }
    let model = Model::new(&spec).unwrap();
    let names: Vec<&str> = model.links().iter().map(|l| l.name.as_str()).collect();
    assert_eq!(
        names,
        ["stand", "upper", "flange", "gripper", "left", "right"]
    );
}

#[test]
fn a_robot_needs_links() {
    let error = rejected(|spec| {
        spec.links.clear();
        spec.joints.clear();
    });
    assert_eq!(error, ModelError::NoLinks);
}

#[test]
fn names_cannot_repeat() {
    assert_eq!(
        rejected(|spec| spec.links.push(link("upper", solid()))),
        ModelError::DuplicateLink("upper".to_owned())
    );
    assert_eq!(
        rejected(|spec| spec.joints[2].name = "shoulder".to_owned()),
        ModelError::DuplicateJoint("shoulder".to_owned())
    );
}

#[test]
fn both_ends_of_a_joint_must_exist() {
    let missing = ModelError::UnknownLink {
        joint: "slide".to_owned(),
        link: "wrist".to_owned(),
    };
    assert_eq!(
        rejected(|spec| spec.joints[2].parent = "wrist".to_owned()),
        missing
    );
    assert_eq!(
        rejected(|spec| spec.joints[2].child = "wrist".to_owned()),
        missing
    );
}

#[test]
fn a_link_has_one_parent_and_a_robot_one_base() {
    assert_eq!(
        rejected(|spec| {
            spec.joints
                .push(joint("extra", "stand", "gripper", JointKind::Fixed));
        }),
        ModelError::SeveralParents {
            link: "gripper".to_owned(),
            first: "slide".to_owned(),
            second: "extra".to_owned(),
        }
    );
    assert_eq!(
        rejected(|spec| {
            spec.joints.remove(1);
        }),
        ModelError::SeveralBases {
            first: "stand".to_owned(),
            second: "flange".to_owned(),
        }
    );
}

#[test]
fn a_loop_is_reported_on_a_link_that_is_part_of_it() {
    // Con la base dentro del bucle ya no hay base.
    let error = rejected(|spec| {
        spec.joints
            .push(joint("back", "gripper", "stand", JointKind::Fixed));
    });
    assert!(matches!(error, ModelError::Loop { .. }), "{error:?}");

    // `tail` cuelga del bucle, pero no es parte de él.
    let error = rejected(|spec| {
        spec.links.insert(0, link("tail", solid()));
        spec.links.push(link("wheel", solid()));
        spec.joints
            .push(joint("spin", "wheel", "wheel", JointKind::Fixed));
        spec.joints
            .push(joint("hitch", "wheel", "tail", JointKind::Fixed));
    });
    assert_eq!(
        error,
        ModelError::Loop {
            link: "wheel".to_owned()
        }
    );
}

#[test]
fn shapes_must_be_possible() {
    let good = Collider {
        shape: Shape::Sphere { radius: 0.1 },
        pose: Transform::IDENTITY,
        friction: 0.0,
    };
    let nowhere = Transform::new(Rotation::IDENTITY, Vec3::X * f64::NAN);
    let flat = Shape::Sphere { radius: 0.0 };
    for bad in [
        Collider {
            shape: flat,
            ..good
        },
        Collider {
            pose: nowhere,
            ..good
        },
        Collider {
            friction: -0.1,
            ..good
        },
        Collider {
            friction: f64::INFINITY,
            ..good
        },
    ] {
        let error = rejected(|spec| spec.links[1].colliders = vec![good, bad]);
        assert!(
            matches!(error, ModelError::InvalidCollider { .. }),
            "{error}"
        );
    }
}

#[test]
fn every_measure_of_a_shape_counts() {
    let capsule = |radius, half_length| Shape::Capsule {
        radius,
        half_length,
    };
    let half = |x, y, z| Shape::Box {
        half_size: Vec3::new(x, y, z),
    };
    for good in [capsule(0.1, 0.2), half(0.1, 0.2, 0.3)] {
        assert!(good.is_valid(), "{good:?}");
    }
    for bad in [
        capsule(0.0, 0.2),
        capsule(0.1, 0.0),
        capsule(0.1, f64::INFINITY),
        half(0.0, 0.2, 0.3),
        half(0.1, -0.2, 0.3),
        half(0.1, 0.2, f64::NAN),
    ] {
        assert!(!bad.is_valid(), "{bad:?}");
    }
}

#[test]
fn a_plane_measures_from_its_surface() {
    let floor = Plane {
        normal: UnitVec3::Z,
        offset: 0.5,
    };
    assert_eq!(floor.distance(Vec3::new(7.0, -3.0, 2.0)), 1.5);
    assert_eq!(floor.distance(Vec3::new(7.0, -3.0, 0.25)), -0.25);
}

#[test]
fn poses_must_be_finite() {
    let not_finite = [
        Transform::new(Rotation::IDENTITY, Vec3::new(0.0, f64::INFINITY, 0.0)),
        Transform::new(Rotation::from_axis_angle(UnitVec3::X, f64::NAN), Vec3::ZERO),
    ];
    for pose in not_finite {
        assert_eq!(
            rejected(|spec| spec.base = Base::Fixed(pose)),
            ModelError::NonFiniteBase
        );
        assert_eq!(
            rejected(|spec| spec.joints[1].origin = pose),
            ModelError::NonFiniteOrigin {
                joint: "bolts".to_owned()
            }
        );
    }
}

#[test]
fn limits_go_from_lower_to_upper() {
    let with = |lower, upper| {
        let kind = JointKind::Revolute {
            axis: UnitVec3::Y,
            limits: JointLimits::new(lower, upper),
        };
        single(kind, solid())
    };
    assert!(with(-1.0, 1.0).is_ok());
    // Una rodilla no tiene por qué poder ponerse en cero.
    assert!(with(0.5, 2.0).is_ok());
    assert!(with(0.0, f64::INFINITY).is_ok());

    assert_eq!(
        with(1.0, -1.0),
        Err(ModelError::InvalidLimits {
            joint: "pivot".to_owned(),
            lower: 1.0,
            upper: -1.0,
        })
    );
    for (lower, upper) in [(0.0, 0.0), (f64::NAN, 1.0), (0.0, f64::NAN)] {
        assert!(matches!(
            with(lower, upper),
            Err(ModelError::InvalidLimits { .. })
        ));
    }
}

#[test]
fn a_moving_link_needs_mass() {
    assert_eq!(
        single(prismatic(UnitVec3::X), RigidInertia::ZERO),
        Err(ModelError::NoInertia {
            joint: "pivot".to_owned(),
            link: "body".to_owned(),
            missing: "mass",
        })
    );
    assert!(single(prismatic(UnitVec3::X), point_mass(Vec3::ZERO)).is_ok());
    assert!(single(JointKind::Fixed, RigidInertia::ZERO).is_ok());
}

#[test]
fn a_turning_link_needs_inertia_about_its_own_axis() {
    let weightless = Err(ModelError::NoInertia {
        joint: "pivot".to_owned(),
        link: "body".to_owned(),
        missing: "inertia about its axis",
    });
    assert_eq!(
        single(revolute(UnitVec3::Y), RigidInertia::ZERO),
        weightless
    );

    // El péndulo ideal gira; la misma masa puesta sobre el eje, no. En un eje torcido lo que queda no
    // es cero sino redondeo.
    let tilted = UnitVec3::new(Vec3::new(0.3, -0.7, 0.2)).unwrap();
    let on_axis = point_mass(tilted.get() * 1.7);
    assert_eq!(single(revolute(tilted), on_axis), weightless);
    assert!(single(revolute(UnitVec3::Y), on_axis).is_ok());

    // Una aguja de un metro y una centésima de milímetro de radio es muy fina, pero existe.
    let axial = 0.5 * 1e-5 * 1e-5;
    let needle = RigidInertia::new(
        1.0,
        Vec3::ZERO,
        SymMat3::diagonal(1.0 / 12.0, 1.0 / 12.0, axial),
    )
    .unwrap();
    assert!(single(revolute(UnitVec3::Z), needle).is_ok());
    assert!(floating(needle).is_ok());
}

#[test]
fn a_floating_base_needs_inertia_in_every_direction() {
    let weightless = Err(ModelError::NoBaseInertia {
        link: "body".to_owned(),
    });
    assert!(floating(solid()).is_ok());
    assert_eq!(floating(RigidInertia::ZERO), weightless);

    let far = Vec3::new(3.0, -2.0, 0.7);
    let tilted = UnitVec3::new(Vec3::new(0.3, -0.7, 0.2)).unwrap();
    let nearly_x = UnitVec3::new(Vec3::new(1.0, 1e-4, 1e-5)).unwrap();
    // Respecto al origen todos tienen inercia. Respecto a su centro de masas, a la varilla le falta
    // alrededor de sí misma y a la masa puntual, alrededor de todo.
    assert_eq!(floating(point_mass(far)), weightless);
    for direction in [UnitVec3::X, UnitVec3::Y, UnitVec3::Z, tilted, nearly_x] {
        for center in [Vec3::ZERO, far] {
            assert_eq!(floating(thin_rod(center, direction)), weightless);
        }
    }
}

#[test]
fn very_large_and_very_small_robots_are_judged_the_same() {
    for scale in [1e-60, 1e-3, 1e60] {
        let inertia = SymMat3::diagonal(0.01, 0.02, 0.02) * scale;
        let body = RigidInertia::new(scale, Vec3::X, inertia).unwrap();
        assert!(floating(body).is_ok(), "{scale}");
        let point = RigidInertia::new(scale, Vec3::X, SymMat3::ZERO).unwrap();
        assert!(floating(point).is_err(), "{scale}");

        let tilted = UnitVec3::new(Vec3::new(0.3, -0.7, 0.2)).unwrap();
        let on_axis = RigidInertia::new(scale, tilted.get() * 1.7, SymMat3::ZERO).unwrap();
        assert!(single(revolute(tilted), on_axis).is_err(), "{scale}");
        assert!(single(revolute(UnitVec3::Y), on_axis).is_ok(), "{scale}");
    }
}

#[test]
fn whatever_is_fixed_to_a_link_counts_as_part_of_it() {
    // Una rueda sin masa con dos pesos atornillados, uno detrás de otro.
    let spec = |weight| ModelSpec {
        name: "wheel".to_owned(),
        base: Base::Fixed(Transform::IDENTITY),
        links: vec![
            link("ground", RigidInertia::ZERO),
            link("hub", RigidInertia::ZERO),
            link("spoke", RigidInertia::ZERO),
            link("weight", weight),
        ],
        joints: vec![
            joint("axle", "ground", "hub", revolute(UnitVec3::X)),
            joint("weld", "hub", "spoke", JointKind::Fixed),
            joint("bolt", "spoke", "weight", JointKind::Fixed),
        ],
    };
    // Las dos uniones suben un metro en Z, así que la masa queda lejos del eje.
    assert!(Model::new(&spec(point_mass(Vec3::ZERO))).is_ok());
    // Y si baja ese mismo metro, vuelve a quedar encima.
    assert_eq!(
        Model::new(&spec(point_mass(Vec3::new(0.0, 0.0, -1.0)))),
        Err(ModelError::NoInertia {
            joint: "axle".to_owned(),
            link: "hub".to_owned(),
            missing: "inertia about its axis",
        })
    );
}

#[test]
fn mass_beyond_a_moving_joint_does_not_count() {
    // El cardán con la cruceta sin masa: la decisión está en el ADR 0005.
    let error = rejected(|spec| spec.links[1].inertia = RigidInertia::ZERO);
    assert_eq!(
        error,
        ModelError::NoInertia {
            joint: "shoulder".to_owned(),
            link: "upper".to_owned(),
            missing: "inertia about its axis",
        }
    );
    assert_eq!(
        error.to_string(),
        "joint \"shoulder\" would move link \"upper\" with no effort: the link and whatever is fixed \
         to it have no inertia about its axis"
    );
}

#[test]
fn a_link_can_change_its_weight_if_it_can_still_move() {
    let spec = ModelSpec {
        name: "door".to_owned(),
        base: Base::Fixed(Transform::IDENTITY),
        links: vec![link("frame", RigidInertia::ZERO), link("door", solid())],
        joints: vec![joint("hinge", "frame", "door", revolute(UnitVec3::Z))],
    };
    let mut model = Model::new(&spec).unwrap();
    let ids: Vec<LinkId> = model.link_ids().collect();
    assert_eq!(ids, [LinkId::BASE, model.find_link("door").unwrap()]);

    let rod = thin_rod(Vec3::ZERO, UnitVec3::X);
    model.set_inertia(ids[1], rod).unwrap();
    assert_eq!(model.links()[1].inertia, rod);
    // Una masa en el mismo eje no se resiste a girar, y se queda la de antes.
    let error = model.set_inertia(ids[1], point_mass(Vec3::Z)).unwrap_err();
    assert!(error.to_string().contains("door"), "{error}");
    assert_eq!(model.links()[1].inertia, rod);
}
