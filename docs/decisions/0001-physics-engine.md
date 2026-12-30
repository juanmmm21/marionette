# ADR 0001: Physics in joint coordinates, with one reference engine

- Status: accepted
- Date: 2026-12-30

## Context

marionette simulates robots: rigid links joined by motors, touching the ground and objects. The
engine is the project, so it is written here and does not wrap Rapier, MuJoCo or PhysX. It has to
be stable enough to train on, fast enough to run many robots at once, and small enough to run in a
browser.

## Decision

1. **Joint coordinates.** A robot is a tree of links, and its state is the pose of the base plus one
   number per joint. Joints cannot drift apart, which is the usual failure of engines that keep every
   body free and pull them together with constraints. Loops of links are not supported.
2. **Featherstone's algorithms.** Articulated-body for forward dynamics, recursive Newton-Euler for
   inverse dynamics and composite-rigid-body for the mass matrix. The three are independent enough
   to check each other.
3. **Fixed step, semi-implicit Euler**, with joint damping treated implicitly. The control step is a
   whole number of physics steps.
4. **Contacts are solved as velocity impulses** with Coulomb friction, by projected Gauss-Seidel with
   a fixed number of iterations and warm starting. Shapes start as spheres, capsules and boxes
   against a plane, and then against each other. Triangle meshes are only drawn, never collided.
5. **A motor is not a perfect torque.** It has a stall torque, a no-load speed, friction, reflected
   inertia and a position loop with delay. Asking for more than it can give yields what it can give.
6. **SI units, right-handed axes, Z up**, as in URDF. Robots are read from URDF.
7. **The `f64` CPU engine is the reference.** Any faster version is measured against it.
8. **Deterministic.** No clock, no global randomness and no dependence on thread order: the same
   build, state and seed give the same trajectory. Equality across architectures is not promised.

## Consequences

- An error (a singular mass matrix, a non-finite state) is reported with the link and step where it
  appeared. A simulation never carries on with NaN.
- Gauss-Seidel is approximate. The error left in the contacts is measured and shown, not hidden.
- Soft bodies, fluids and closed chains are out of scope.
