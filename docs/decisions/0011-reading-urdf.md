# ADR 0011: What is read from a URDF, and what is refused

- Status: accepted
- Date: 2026-12-31

## Context

Robots are described in URDF (ADR 0001). The format allows more than this engine does, files in the wild are
often careless, and some of what a simulation needs has no place in it: friction with the ground, the gains
of a servo, the inertia of its rotor.

## Decision

1. **The reader lives in `mn-model`** and takes text, not a path, so the browser can use it. The XML itself is
   parsed by `roxmltree`.
2. **A joint that cannot be simulated is an error**: `planar`, `floating` and any `mimic`. The robot would move
   in another way.
3. **A shape that does not exist here is left out or replaced, and noted.** A long cylinder becomes a capsule of
   the same length and radius; a mesh or a short cylinder is left out. The caller gets the list of notes and
   decides what to do with them.
4. **An inertia that is impossible only because it was rounded is corrected and noted.** It gets the smallest
   equal addition to its three moments that makes it possible, up to one percent. Beyond that it is an error:
   the check of `mn-math` keeps its margin.
5. **Errors give the line** of the element at fault.
6. **Whether the base is bolted is not in the file**, so the caller says it.
7. **Two additions, which other readers ignore**: `<contact><lateral_friction value="..."/></contact>` in a link,
   as Bullet does, and `<motor stiffness damping rotor_inertia delay/>` in a joint. The stall effort and the free
   speed of the motor are the `effort` and `velocity` of the standard `<limit>`.

## Consequences

- What only affects the looks (`visual`, `material`) or other programs (`gazebo`, `transmission`) is skipped
  without a note.
- `effort` and `velocity` in a URDF are often limits of the controller and not of the motor. For robots of
  others, they have to be checked.
