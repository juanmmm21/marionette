# ADR 0009: What a collision between two shapes gives

- Status: accepted
- Date: 2026-12-31

## Context

ADR 0001 limits shapes to spheres, capsules and boxes against a plane and against each other. The contact
solver needs, for each pair, where they touch, in what direction they push and how much room is left. A
single point is not enough: a box resting on one point falls over.

## Decision

1. **A contact is a point, a normal and a gap.** The normal goes from the second shape towards the first.
   The gap is negative when they overlap. The point is halfway between the two surfaces.
2. **Contacts exist before touching.** Pairs closer than a margin give contacts with a positive gap, so the
   solver can stop a motion exactly at the surface instead of correcting it afterwards.
3. **Round shapes are a core with a radius.** The closest point of a segment is found exactly, not by
   iterating. A capsule also gives contacts at the ends of the stretch where it runs along the other shape,
   each one as if there was a sphere there, so it can lie down without rocking.
4. **Two boxes use the separating axis test and clipping.** A face wins over a pair of edges unless the
   edges are clearly better, so that a resting box does not alternate between the two.
5. **A pair gives eight contacts at most**, in memory that the caller owns.

## Consequences

- Only the deepest contact is the distance between the shapes. The others are extra support.
- When two boxes are apart and closest at a corner, the gap is not exactly the distance, and there may be no
  contact at all until something of one is in front of a face of the other or two edges cross. It never says
  that they touch when they do not. The error shrinks with the distance, so the margin should be small.
- Deep overlaps have more than one way out, and the one chosen may be another in the next step. The solver has
  to keep them shallow.
