# ADR 0022: Picking something up and leaving it in its place

- Status: accepted
- Date: 2026-12-31

## Context

This is the hardest task: the arm has to find a cube, close the fingers on it, carry it and let go of it. Until the
cube leaves the table for the first time, nothing tells a policy that moving at random it is on the right path.

## Decision

1. **The place of the cube is on top of a pedestal.** On the table, pushing would be enough, and pushing is easier to
   learn than holding.
2. **The cube is held by friction alone.** Nothing is glued to the hand: if the fingers do not press enough, it falls.
   Its mass changes from 50 to 150 g, on top of the variety of the arm (ADR 0019).
3. **Part of the training starts half-way**: with the hand over the cube, or with the cube already between the fingers.
   This is how a policy finds out that carrying pays before it knows how to pick up. **Exams always start from the
   beginning**, with the arm anywhere and the cube on the table.
4. **It goes well** if, during the last half second, the cube rests on the pedestal, near its centre, and no finger
   touches it. Throwing it there counts if it stays; holding it there does not.
5. **A hand-written sequence solves it first**, as in ADR 0019: over the cube, down, close, up, over the pedestal,
   down, open, away.
6. The auditor adds up the energy of the arm and of the cube.
