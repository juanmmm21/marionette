//! Qué se saca de un URDF y qué dice el error cuando no se puede.
#![allow(clippy::unwrap_used)]

use std::f64::consts::FRAC_PI_2;

use mn_math::{RigidInertia, Rotation, SymMat3, Transform, UnitVec3, Vec3};
use mn_model::{
    Base, Change, Collider, JointKind, JointLimits, Model, Servo, Shape, Urdf, UrdfError,
    UrdfOptions, read_urdf,
};
use proptest::prelude::*;

const OPTIONS: UrdfOptions = UrdfOptions {
    base: Base::Floating,
    friction: 0.7,
};

fn read(body: &str) -> Result<Urdf, UrdfError> {
    read_urdf(&format!("<robot name=\"r\">\n{body}\n</robot>"), OPTIONS)
}

/// Un eslabón que pesa, con `extra` dentro.
fn link(name: &str, extra: &str) -> String {
    format!(
        "<link name=\"{name}\"><inertial><mass value=\"2\"/>\
         <inertia ixx=\"0.1\" iyy=\"0.1\" izz=\"0.1\"/></inertial>{extra}</link>"
    )
}

fn joint(kind: &str, extra: &str) -> String {
    format!(
        "{}{}<joint name=\"j\" type=\"{kind}\"><parent link=\"a\"/><child link=\"b\"/>{extra}</joint>",
        link("a", ""),
        link("b", "")
    )
}

#[test]
fn a_whole_robot_is_read() {
    let text = r#"<?xml version="1.0"?>
        <!-- un comentario -->
        <robot name="two links">
          <material name="grey"><color rgba="0.5 0.5 0.5 1"/></material>
          <joint name="elbow" type="revolute">
            <parent link="upper"/> <child link="lower"/>
            <origin xyz="0 0 0.5" rpy="0 0 1.5707963267948966"/>
            <axis xyz="0 2 0"/>
            <limit lower="-1" upper="2" effort="3" velocity="6"/>
            <dynamics damping="0.1" friction="0.2"/>
            <motor stiffness="50" damping="1" rotor_inertia="0.01" delay="0.004"/>
          </joint>
          <link name="lower">
            <inertial>
              <origin xyz="0 0 0.1"/> <mass value="1.5"/>
              <inertia ixx="0.01" ixy="0.001" ixz="0" iyy="0.02" iyz="0" izz="0.015"/>
            </inertial>
            <visual><geometry><mesh filename="lower.stl"/></geometry></visual>
            <collision><geometry><box size="0.2 0.4 0.6"/></geometry></collision>
            <collision><origin xyz="1 2 3"/><geometry><sphere radius="0.3"/></geometry></collision>
            <contact><lateral_friction value="1.2"/></contact>
          </link>
          <link name="upper">
            <collision><geometry><capsule radius="0.1" length="0.4"/></geometry></collision>
          </link>
          <gazebo reference="upper"/>
        </robot>"#;
    let base = Base::Fixed(Transform::IDENTITY);
    let urdf = read_urdf(
        text,
        UrdfOptions {
            base,
            friction: 0.7,
        },
    )
    .unwrap();
    assert_eq!(urdf.notes, []);
    assert_eq!(urdf.spec.name, "two links");
    let model = Model::new(&urdf.spec).unwrap();
    assert_eq!(model.links()[0].name, "upper");
    let capsule = Shape::Capsule {
        radius: 0.1,
        half_length: 0.2,
    };
    let collider = |shape, pose, friction| Collider {
        shape,
        pose,
        friction,
    };
    assert_eq!(
        model.links()[0].colliders,
        [collider(capsule, Transform::IDENTITY, 0.7)]
    );
    assert_eq!(model.links()[0].inertia, RigidInertia::ZERO);

    let lower = &model.links()[1];
    let moments = SymMat3 {
        xy: 0.001,
        ..SymMat3::diagonal(0.01, 0.02, 0.015)
    };
    let inertia = RigidInertia::new(1.5, Vec3::Z * 0.1, moments).unwrap();
    assert_eq!(lower.inertia, inertia);
    let far = Transform::new(Rotation::IDENTITY, Vec3::new(1.0, 2.0, 3.0));
    let half_size = Vec3::new(0.1, 0.2, 0.3);
    assert_eq!(
        lower.colliders,
        [
            collider(Shape::Box { half_size }, Transform::IDENTITY, 1.2),
            collider(Shape::Sphere { radius: 0.3 }, far, 1.2),
        ]
    );
    let joint = lower.joint.as_ref().unwrap();
    let limits = JointLimits::new(-1.0, 2.0);
    assert_eq!(
        joint.kind,
        JointKind::Revolute {
            axis: UnitVec3::Y,
            limits
        }
    );
    // Girado un cuarto de vuelta alrededor de Z: X va a parar a Y.
    assert!((joint.origin.point_to_parent(Vec3::X) - Vec3::new(0.0, 1.0, 0.5)).norm() < 1e-15);

    let [drive] = &urdf.drives[..] else {
        panic!("{:?}", urdf.drives)
    };
    assert_eq!(
        (drive.joint.as_str(), drive.damping, drive.friction),
        ("elbow", 0.1, 0.2)
    );
    assert_eq!((drive.effort, drive.velocity), (Some(3.0), Some(6.0)));
    let servo = Servo {
        stiffness: 50.0,
        damping: 1.0,
        rotor_inertia: 0.01,
        delay: 0.004,
    };
    assert_eq!(drive.servo, Some(servo));
}

#[test]
fn every_kind_of_joint_has_its_defaults() {
    let limit = "<limit lower=\"-1\" upper=\"1\" effort=\"1\" velocity=\"1\"/>";
    let read = |kind, extra| read(&joint(kind, extra)).unwrap();
    let fixed = read("fixed", "");
    assert_eq!(fixed.spec.joints[0].kind, JointKind::Fixed);
    assert_eq!(fixed.spec.joints[0].origin, Transform::IDENTITY);
    assert_eq!(fixed.drives, []);

    let free = read("continuous", "");
    let (axis, limits) = (UnitVec3::X, JointLimits::UNLIMITED);
    assert_eq!(
        free.spec.joints[0].kind,
        JointKind::Revolute { axis, limits }
    );
    let drive = &free.drives[0];
    assert_eq!(
        (drive.damping, drive.friction, drive.servo),
        (0.0, 0.0, None)
    );
    assert_eq!((drive.effort, drive.velocity), (None, None));

    let limits = JointLimits::new(-1.0, 1.0);
    let slider = read("prismatic", limit);
    assert_eq!(
        slider.spec.joints[0].kind,
        JointKind::Prismatic { axis, limits }
    );
    let motor = format!("{limit}<motor stiffness=\"2\" damping=\"1\"/>");
    let servo = read("revolute", &motor).drives[0].servo.unwrap();
    assert_eq!((servo.rotor_inertia, servo.delay), (0.0, 0.0));
}

/// Roll, pitch y yaw giran alrededor de ejes que no se mueven, en ese orden.
#[test]
fn angles_follow_the_convention_of_the_format() {
    let quarter = FRAC_PI_2.to_string();
    let at = |rpy: &str| {
        let origin = format!("<origin rpy=\"{rpy}\"/>");
        read(&joint("fixed", &origin)).unwrap().spec.joints[0]
            .origin
            .rotation
    };
    let close = |a: Vec3, b: Vec3| assert!((a - b).norm() < 1e-15, "{a:?} != {b:?}");
    close(at(&format!("{quarter} 0 0")) * Vec3::Y, Vec3::Z);
    close(at(&format!("0 {quarter} 0")) * Vec3::Z, Vec3::X);
    close(at(&format!("0 0 {quarter}")) * Vec3::X, Vec3::Y);
    // Primero X lleva Y a Z, luego Y lleva Z a X, y luego Z lleva X a Y.
    close(
        at(&format!("{quarter} {quarter} {quarter}")) * Vec3::Y,
        Vec3::Y,
    );
    close(at(&format!("{quarter} {quarter} 0")) * Vec3::Y, Vec3::X);
}

#[test]
fn inertias_turn_with_their_frame() {
    let body = "<link name=\"a\"><inertial><origin rpy=\"0 0 1.5707963267948966\"/>\
        <mass value=\"1\"/><inertia ixx=\"1\" iyy=\"2\" izz=\"2.5\"/></inertial></link>";
    let inertia = read(body).unwrap().spec.links[0].inertia.rotational();
    assert!((inertia.xx - 2.0).abs() < 1e-15 && (inertia.yy - 1.0).abs() < 1e-15);
}

#[test]
fn shapes_that_do_not_exist_here_are_noted() {
    let shape = |shape: &str| {
        let collision = format!("\n<collision><geometry>{shape}</geometry></collision>");
        let urdf = read(&link("a", &collision)).unwrap();
        assert!(
            urdf.notes
                .iter()
                .all(|note| note.line == 3 && note.link == "a")
        );
        let changes: Vec<Change> = urdf.notes.iter().map(|note| note.change).collect();
        (
            urdf.spec.links[0].colliders.first().map(|c| c.shape),
            changes,
        )
    };
    let (found, changes) = shape("<cylinder radius=\"0.25\" length=\"1.5\"/>");
    assert_eq!(
        found,
        Some(Shape::Capsule {
            radius: 0.25,
            half_length: 0.5
        })
    );
    assert_eq!(changes, [Change::CylinderRounded]);
    for (wheel, change) in [
        (
            "<cylinder radius=\"0.5\" length=\"1\"/>",
            Change::ShortCylinderLeftOut,
        ),
        ("<mesh filename=\"a.stl\"/>", Change::MeshLeftOut),
    ] {
        assert_eq!(shape(wheel), (None, vec![change]));
    }
}

fn inertia(moments: [f64; 3]) -> Result<Urdf, UrdfError> {
    let [x, y, z] = moments;
    read(&format!(
        "<link name=\"a\"><inertial><mass value=\"1\"/>\n<inertia ixx=\"{x}\" iyy=\"{y}\" izz=\"{z}\"/>\
         </inertial></link>"
    ))
}

#[test]
fn a_rounded_inertia_is_raised_just_enough() {
    let urdf = inertia([0.1, 0.1, 0.201]).unwrap();
    assert_eq!(urdf.notes.len(), 1);
    assert_eq!(
        (urdf.notes[0].line, urdf.notes[0].change),
        (3, Change::InertiaRaised)
    );
    // Falta una milésima, y cada momento que sube pone una vez de más: 0,101 + 0,101 = 0,202.
    let found = urdf.spec.links[0].inertia.rotational();
    assert!(
        (found.xx - 0.101).abs() < 1e-9 && (found.zz - 0.202).abs() < 1e-9,
        "{found:?}"
    );
    assert_eq!(inertia([0.1, 0.1, 0.2]).unwrap().notes, []);
}

#[test]
fn a_wrong_inertia_is_an_error() {
    let message = |moments| inertia(moments).unwrap_err().to_string();
    assert!(
        message([0.1, 0.1, 0.3]).starts_with("line 2: the inertia of link \"a\" is wrong: no body")
    );
    assert!(inertia([-0.1, 0.1, 0.1]).is_err());
    let weightless = "<link name=\"a\"><inertial><mass value=\"0\"/>\
        <inertia ixx=\"1\" iyy=\"1\" izz=\"1\"/></inertial></link>";
    assert!(matches!(
        read(weightless),
        Err(UrdfError::BadInertia { .. })
    ));
    let nothing = weightless.replace("=\"1\"", "=\"0\"");
    assert_eq!(
        read(&nothing).unwrap().spec.links[0].inertia,
        RigidInertia::ZERO
    );
}

#[test]
fn errors_say_the_line_and_what_is_missing() {
    let limit = "<limit lower=\"-1\" upper=\"1\" effort=\"1\" velocity=\"1\"/>";
    let cases = [
        (
            joint("floating", ""),
            "line 2: joint \"j\" is floating, which cannot be simulated",
        ),
        (
            joint("planar", ""),
            "line 2: joint \"j\" is planar, which cannot be simulated",
        ),
        (
            joint("continuous", "<mimic joint=\"k\"/>"),
            "line 2: joint \"j\" is a copy of another one, which cannot be simulated",
        ),
        (joint("revolute", ""), "line 2: <joint> needs a <limit>"),
        (
            joint("continuous", "<motor stiffness=\"1\" damping=\"1\"/>"),
            "line 2: <joint> needs a <limit>",
        ),
        (
            joint(
                "prismatic",
                "<limit lower=\"0\" upper=\"1\" velocity=\"1\"/>",
            ),
            "line 2: <limit> needs the attribute \"effort\"",
        ),
        (
            joint("revolute", &format!("{limit}\n<axis xyz=\"0 0 0\"/>")),
            "line 3: \"xyz\" should be a direction other than zero, not \"0 0 0\"",
        ),
        (
            joint("fixed", "\n\n<origin xyz=\"0 0\"/>"),
            "line 4: \"xyz\" should be three numbers, not \"0 0\"",
        ),
        (
            joint("fixed", "<origin rpy=\"0 0 0 0\"/>"),
            "line 2: \"rpy\" should be three numbers, not \"0 0 0 0\"",
        ),
        (
            joint("fixed", "<origin xyz=\"0 inf 0\"/>"),
            "line 2: \"xyz\" should be three numbers, not \"0 inf 0\"",
        ),
        (
            "<link name=\"a\"><inertial><mass value=\"heavy\"/></inertial></link>".to_owned(),
            "line 2: \"value\" should be a number, not \"heavy\"",
        ),
        (
            "<link name=\"a\"><inertial><mass value=\"NaN\"/></inertial></link>".to_owned(),
            "line 2: \"value\" should be a number, not \"NaN\"",
        ),
        (
            "<link/>".to_owned(),
            "line 2: <link> needs the attribute \"name\"",
        ),
        (
            link("a", "<collision><geometry/></collision>"),
            "line 2: <geometry> needs a <sphere>, <box>, <capsule>, <cylinder> or <mesh>",
        ),
    ];
    for (body, expected) in cases {
        assert_eq!(read(&body).unwrap_err().to_string(), expected);
    }
    let sdf = read_urdf("<sdf/>", OPTIONS).unwrap_err();
    assert_eq!(sdf.to_string(), "the file describes a <sdf>, not a <robot>");
    let broken = read_urdf("<robot>\n<link", OPTIONS)
        .unwrap_err()
        .to_string();
    assert!(broken.starts_with("this is not valid XML: "), "{broken}");
}

proptest! {
    /// Un fichero roto da un error, pero nunca hace caer el programa.
    #[test]
    fn a_damaged_file_never_panics(cut in 0usize..4000, put in "[<>/=\" a-z0-9.-]{0,6}") {
        let whole = include_str!("../../../robots/arm.urdf");
        let cut = cut % whole.len();
        prop_assume!(whole.is_char_boundary(cut));
        let end = whole.len().min(cut + 5);
        let damaged = format!("{}{put}{}", &whole[..cut], whole.get(end..).unwrap_or(""));
        if let Ok(urdf) = read_urdf(&damaged, OPTIONS) {
            // Que salga lo que salga, pero que salga.
            let _ = Model::new(&urdf.spec);
        }
    }
}
