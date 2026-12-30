# ADR 0006: What the dynamics take and give back

- Status: accepted
- Date: 2026-12-31

## Context

The three algorithms of ADR 0001 answer different questions about the same robot: forward dynamics
gives accelerations from forces, inverse dynamics gives forces from accelerations, and the mass matrix
relates the two. They can only check each other if they agree on what the base, gravity and outside
forces mean. They also run thousands of times per simulated second.

## Decision

1. **The state is the joints plus, if the base floats, its orientation, position and velocity.** The
   velocity of the base is written in its own frame, like every other one (ADR 0004). A fixed base has
   no state.
2. **Gravity is an acceleration of the base.** A robot held still in a field `g` is the same as one
   pushed upwards with `-g`, so gravity enters once, at the base. What comes out is the true
   acceleration, with that push removed.
3. **An outside force is given per link, in that link's frame**, with its moment about the link's
   origin.
4. **Inverse dynamics also returns the force on the base**: what something else has to apply to it for
   the motion to happen. On a fixed base it is the load on its bolts. On a floating base nothing holds
   it, so a motion is only possible if this force is zero.
5. **The mass matrix puts the six coordinates of a floating base first**, angular then linear, and then
   the joints in the order of the model.
6. **Memory is reserved when the robot is loaded.** Results are written into buffers of the caller.
7. **Every input and result is checked to be finite.** An error names the link. If a pivot is not
   positive the result would be rounding noise, and that is an error too: the model rules it out
   (ADR 0005) except for masses so far apart that `f64` cannot hold both.

## Consequences

- Rounding noise can also come out positive, and then it is not noticed. It takes masses some fifteen
  orders of magnitude apart, which no robot has.
- After an error, the output buffers hold no useful result.
- The three share the pose of each joint and little else, so an error in a joint could pass unnoticed
  between them. They are also checked against point masses moved with ordinary vectors, which use no
  spatial algebra, and against formulas written by hand.
