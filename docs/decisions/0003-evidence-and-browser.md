# ADR 0003: What counts as correct, and how it is shown

- Status: accepted
- Date: 2026-12-30

## Context

A simulation can look convincing and be wrong, and a learner is very good at exploiting whatever is
wrong. The project also has to be something that anyone can open and play with.

## Decision

1. **Three kinds of evidence**, from strongest to weakest:
   - closed-form results: free fall, the period of a pendulum, the angle at which a block slides;
   - conserved quantities and agreement between independent algorithms, on random robots;
   - comparison with MuJoCo on the same robots. It is a development tool, run on demand from Python;
     it is never a dependency of the engine.
2. **Differences are published with their size.** Contact models differ, so contact scenes are
   compared by where things end up, not step by step.
3. **Learned behaviour is checked for cheating**: energy that appears from nowhere, penetration and
   motors beyond their limits are measured during evaluation, and a policy that needs them fails.
4. **The browser runs the real engine**, compiled to WebAssembly, not a recording. Three.js draws.
   Visitors can push the robot, change gravity and friction, and see forces and contacts.
5. **The page is static.** It has no server, accounts or tracking.
6. **Nothing is claimed about real robots** until one has been measured.

## Consequences

- The numbers in the README come from scripts in the repository that anyone can run.
- The repository is public from the first commit: examples and robots contain no personal data.
