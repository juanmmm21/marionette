# ADR 0008: Motors, friction and stops are laws solved within the step

- Status: accepted
- Date: 2026-12-31

## Context

ADR 0001 asks for motors with real limits and for contacts solved as impulses by projected Gauss-Seidel.
Joints have several forces that change abruptly: a motor that saturates, dry friction that holds a joint
still, and the end of its range. Computed from the velocity at the start of the step, friction shakes the
joint instead of holding it, and a strong position loop explodes unless the step is tiny.

## Decision

1. **Each joint has one law**: the effort that acts on it as a function of its velocity at the end of the
   step. It adds the motor, dry friction and the stops, and it never grows with velocity. So, with
   everything else fixed, exactly one velocity satisfies it, and it is written in closed form.
2. **A motor gives what is asked, within its line of torque against speed**: all its stall effort at rest,
   none at its free speed, and it brakes beyond it. When braking it gives the stall effort at most. When it
   is off, it does nothing.
3. **The position loop runs inside the motor**, at every step: `stiffness * (target - position) - damping *
   velocity`. What is delayed is the command, which takes a fixed number of steps to arrive.
4. **Stops do not bounce.** A joint reaches the end of its range and stays. A joint placed by hand out of
   its range goes back to the end of it without gaining speed.
5. **Viscous damping and reflected inertia go into the mass matrix of the step**, at its diagonal. The
   matrix of ADR 0006 is that of the links alone. The rotor is only seen by its own joint: its gyroscopic
   effect on the rest of the robot is left out.
6. **Joints pull on each other, so the laws are solved together** by Gauss-Seidel over impulses, starting
   from those of the previous step. It stops when nothing changes by more than a tolerance, or after a
   fixed number of sweeps. What is left is reported.
7. **A step factors the mass matrix** (`H = L^T L`, which keeps the zeros of the tree) instead of using the
   articulated-body algorithm, because every impulse needs its effect on the whole robot. Contacts will go
   through the same solver.

## Consequences

- The articulated-body algorithm remains as an independent check of the step.
- Being implicit, the laws are stable with any gain, at the price of some extra damping of first order in
  the step.
- The impulses always agree with the motion, even if the solver stops early: what an unfinished solve
  leaves wrong is how well each law is met.
