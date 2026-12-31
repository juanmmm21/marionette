# ADR 0015: Many worlds at once, and the same result every time

- Status: accepted
- Date: 2026-12-31

## Context

Learning needs millions of steps, which come from many copies of the same task running side by side. A run has
to be repeatable (ADR 0002), and that must not depend on how many threads the machine has.

## Decision

1. **An `Environment` is one copy of a task**: it starts an episode, takes an action, and gives an observation, a
   reward and, sometimes, an end. Inside there is a `World` of `mn-physics`.
2. **How an episode ends matters.** `Failed` means that nothing good comes after. `TimeUp` means that the episode
   was cut and life would go on. Mixing them up teaches the robot that time running out is its fault.
3. **A `Fleet` runs the copies in parallel.** Each has its own random generator, made from the seed and its number,
   and writes only to its own part of the results. No thread can change what another one sees.
4. **An episode that ends starts again in the same step.** The observation of the end is kept apart, because the
   trainer needs it when time was up.
5. **The random generator is written here** (xoshiro256++, seeded with SplitMix64), so that updating a dependency
   does not change old runs.
6. **Two tasks prove the trainer**: a pendulum whose motor is too weak to lift it directly, and a pole balanced on a
   cart. Both run on the real engine, not on their textbook equations.
7. **Physics stays in `f64`; what the network sees and does is `f32`.**

## Consequences

- An error in one copy stops the fleet and names the copy. It is a fault of the physics or of the task, and
  hiding it behind a new episode would teach the robot to look for it.
- Results are the same for any number of threads, on the same build and machine architecture.
