# ADR 0004: One convention for spatial vectors, enforced by types

- Status: accepted
- Date: 2026-12-30

## Context

Featherstone's algorithms work with six-dimensional vectors that join rotation and translation.
Published code disagrees on the order of the two halves, on the frame they are written in and on the
direction of the transforms. Mixing two conventions often still compiles and gives motion that looks
plausible.

## Decision

1. **Angular first, linear second**, as in Featherstone's book. For a force, that is moment first and
   force second.
2. **Everything is written in a link's own frame**: its axes, and its origin as the reference point.
   The linear half of a velocity is that of the point of the body that passes through that origin,
   not that of the centre of mass.
3. **Motions and forces are different types.** They transform differently, and the only product
   between them is the one that gives power. Adding one to the other does not compile.
4. **A transform is the pose of a child frame in its parent**: `parent = rotation * child +
   translation`, the same as the `origin` of a URDF joint. This is the inverse of the transform that
   Featherstone writes for the same joint. Methods say where they go (`motion_to_parent`,
   `force_to_child`), so the direction is never guessed.
5. **Accelerations are spatial**, the plain derivative of the spatial velocity. The acceleration that
   an accelerometer would see at the origin is `linear + angular x velocity`.
6. **Orientations that are integrated over time are unit quaternions**; those used to transform are
   matrices, rebuilt from the state at each step so that rounding does not pile up.

## Consequences

- The formulas live in one place, the documentation of the `mn-math` crate.
- The convention is tested by its meaning: the velocity of a point and the moment of a force are
  computed with ordinary three-dimensional vectors in both frames and compared.
- MuJoCo uses other conventions in places; the comparison tool converts them on its side.
