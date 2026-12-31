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

## Results

`trainings/pick.toml`, 13 million steps, three seeds. Each policy was examined with 500 arms and cubes it had not seen.

| Seed | Usual variety | 1.5 times as varied | 1.9 times as varied |
| --- | --- | --- | --- |
| 0 | 497 | 496 | 494 |
| 1 | 488 | 488 | 487 |
| 2 | 486 | 488 | 488 |

In the exams with the usual variety, at most 0.014 J appeared from nowhere, with some 3 J of work per episode.

The auditor saw two things that the walking robots do not do. Pieces went into each other by up to a millimetre, and a
finger pressed with up to 0.4 N more than the 8 N it can give. In the worst exam of the most varied arms the overlap
was 8.6 mm. A policy could be living on that, so the usual exams were repeated, 200 per seed, with a finer simulator:

| Simulator | Solved, by seed | Worst excess | Worst overlap | Median overlap |
| --- | --- | --- | --- | --- |
| As trained: 2 ms, 100 sweeps | 199, 193, 198 | 0.21 N | 0.97 mm | 0.14 mm |
| 2 ms, 2,000 sweeps | 197, 193, 197 | 0.04 N | 2.08 mm | 0.14 mm |
| 0.5 ms, 400 sweeps | 200, 195, 196 | 0.08 N | 0.24 mm | 0.03 mm |

The excess is a solver that runs out of sweeps with a light cube pinched between two fingers. The overlap is a cube
that turns between the fingers: contacts are found at the start of each step, and a corner moves along an arc. Both
shrink when the simulator is finer, and the arm does just as well without them, so it does not depend on them.
