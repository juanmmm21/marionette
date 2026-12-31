# ADR 0018: Stopping a training and going on

- Status: accepted
- Date: 2026-12-31

## Context

Teaching a robot can take hours, on a computer that is also used for other things. A training has to survive being
stopped at any moment, and going on has to give exactly what would have come out without stopping. Otherwise a
result could not be repeated, and a bug could hide in the difference.

Saving everything means the networks, the optimiser, the random numbers and also the state of every simulated
world, down to the impulses that the contact solver remembers.

## Decision

1. **Worlds are not saved.** Each time a training is saved, all copies start a new episode, both in the training that
   goes on and in the one that is picked up later. From there they are the same, so nothing about the worlds has to
   be written down. The price is one episode cut per copy each time, which the trainer treats like any other cut.
2. **How often it is saved is part of the experiment**, because saving restarts the copies. It is a setting, and a
   time limit only stops a training right after saving.
3. **`reset` leaves nothing from earlier episodes.** Every task has to pass a test that stops and goes on.
4. **A file is replaced, never rewritten**: it is written next to the old one, sent to the disk and renamed. If the
   program dies half-way, the old one is still there.
5. **A run is a folder** with its settings (TOML), the curve (CSV), the state of the training (JSON) and the policy
   (JSON). The policy goes in its own file because it is the only one needed to use the robot.
6. The curve may be ahead of the saved state. When going on, what comes after that state is dropped and done again.
7. Only one process at a time may write in a run.

## Consequences

- There is no code to save a world, and none to keep in step with the engine.
- Numbers are written in decimal with every digit they need, and come back exactly the same.
- Runs with different saving intervals are different runs.
