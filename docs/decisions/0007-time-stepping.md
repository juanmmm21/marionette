# ADR 0007: How a step moves the robot forward

- Status: accepted
- Date: 2026-12-31

## Context

ADR 0001 chose semi-implicit Euler with a fixed step: the velocity is updated with the acceleration, and
the position with the new velocity. For joints that is the whole rule. A floating base also has an
orientation, and its velocity is written in axes that turn with it (ADR 0004), so there are several ways
to apply the same rule, all of first order.

## Decision

1. **The linear velocity of the base is updated in axes that do not turn**: those of the base at the start
   of the step. Adding the spatial acceleration to the components in the moving frame is simpler, but a
   body that spins at `w` would then multiply its speed by `sqrt(1 + (w dt)^2)` at every step with nothing
   pushing it.
2. **The orientation turns about the new angular velocity** by the exact rotation of that vector, and is
   kept as a unit quaternion.
3. **The velocity is stored in the axes at the end of the step**, so the state is always consistent.
4. **A step either happens or not.** The new state is prepared apart and checked. If something is not
   finite, the error names the link and the step, and the robot stays where it was.
5. **Energy and momentum are measured, never corrected.** Nothing is rescaled to make them look constant.

## Consequences

- A body whose origin is its centre of mass flies in a straight line, however it spins, with no error but
  rounding.
- For the rest, the error is of first order: halving the step halves it. The exception is a system with a
  constant mass matrix, such as one pendulum, where the method is symplectic: energy oscillates and does
  not drift, and the error of the period falls by four.
- With a mass matrix that depends on the pose, or a body that tumbles, energy can drift. The step has to be
  small enough for the motion, and the tests show how fast the error falls.
