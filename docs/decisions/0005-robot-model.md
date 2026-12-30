# ADR 0005: The robot is a validated tree, and links without inertia cannot move

- Status: accepted
- Date: 2026-12-30

## Context

The dynamics algorithms assume a well-formed tree and a mass matrix that can be inverted. A robot
that breaks either assumption fails later, inside a simulation step, with a message that says nothing
about which part of the robot is wrong. Robots come from code and from URDF files, which list links
and joints by name and in any order.

## Decision

1. **A description and a model are different types.** `ModelSpec` is plain data, close to URDF: links
   and joints by name, in any order. `Model` can only be obtained by checking one, and cannot be
   changed afterwards. The rest of the engine takes a `Model` and does not repeat the checks.
2. **Links are stored parent first**, so a pass over the tree is a loop over an array, forwards or
   backwards.
3. **The base is not a joint.** It is either fixed at a pose or floating. Joints are fixed, revolute or
   prismatic, with one coordinate at most, so a floating joint in the middle of a robot cannot be
   written.
4. **Links joined by fixed joints are kept**, because contacts, drawings and errors refer to them, but
   they count as one rigid body when inertia is checked.
5. **Every body must resist its own joint**: mass for a prismatic joint, inertia about the axis for a
   revolute one, and both, in every direction, for a floating base.
6. **Limits are only the range of the joint.** Torque and speed limits belong to the motor.

## Consequences

- Rule 5 makes the mass matrix positive definite in every pose. If a floating base moves, it has
  kinetic energy. If it does not and the robot moves, take a moving joint with nothing moving between it
  and the base: its body moves only along that joint, and so has kinetic energy. The check does not
  depend on the pose, so it is done once.
- Rule 5 is stricter than necessary. Two crossed joints with a massless link between them, a common way
  to write a universal joint, are rejected even though most poses would work. The link needs a small
  real inertia.
- Several robots, or a robot and loose objects, are several models.
