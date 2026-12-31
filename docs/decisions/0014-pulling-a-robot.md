# ADR 0014: How a robot is pulled by hand

- Status: accepted
- Date: 2026-12-31

## Context

A visitor grabs a robot by any part and drags it. The usual way is a spring from the cursor, applied as an
external force. A spring strong enough to lift a three kilogram robot, acting on a foot of twenty grams, needs a
step far shorter than a millisecond, or it explodes. Making it weaker for light links would be tuning around the
cause.

## Decision

1. **The pull is one more law of the step**, solved together with joints and contacts: its force is the one that
   the spring and its damper give with the velocity at the *end* of the step. It is stable for any stiffness and any
   mass, and it is exact when something resists, a motor or the floor.
2. **It has a limit**: beyond some distance the spring stops growing. A cursor that jumps to the other side of the
   screen does not launch the robot.
3. **It lives in `mn-physics`**, because only there is it possible to solve it. It is not only for the mouse:
   disturbing a robot while it learns needs the same thing.
4. **A shove is a plain force** during a few hundredths of a second. It does not depend on how the robot answers,
   so it needs nothing new.
5. **Strength is measured in robots**: the spring and the shove scale with the mass of the whole robot, so that the
   three feel alike.

## Consequences

- One pull per robot. Two fingers move the camera, not two legs.
