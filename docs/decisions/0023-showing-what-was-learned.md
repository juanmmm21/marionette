# ADR 0023: Showing what the robots have learned

- Status: accepted
- Date: 2026-12-31

## Context

The page showed robots that hold a pose (ADR 0013). Now they know how to do things, and what is worth seeing is a
robot that walks while a visitor pushes it, and what the same robot did before it had practised.

## Decision

1. **The page runs the task it was trained in**, not a copy of it. A second version of what the policy sees and
   does would drift from the first one, and the robot would look clumsy for no visible reason. Tasks implement
   `Exhibit`: the control step comes apart in three (ask, move, look), so that the page can stop, or go in slow
   motion, between two steps of the physics.
2. **Episodes do not end on the page.** The clock of the task is wound back after each action. A robot that falls
   lies there for a second and starts again; one that finishes gets something else to do. Nobody is judged while a
   visitor holds the robot or has cut the power.
3. **The visitor gives the orders**: a speed and a turn for the ones that go somewhere, the place of the target for
   the arm. They are kept inside what was practised.
4. **Before and after are levels of the same training**, one seed followed from the beginning. Each level carries
   how long it had practised and how many exams it passed, counted by the same program that makes the file.
5. **Level zero is chance.** An untrained network asks for almost nothing and the robot would stand still, which
   looks like knowing. What a training really starts with is random actions, so that is what is shown.
6. **Levels travel in one small binary file per task**, read with bounds checks and downloaded when it is needed.
   The rest of the page still works if the file does not arrive.

## Consequences

- The physics of the page now takes steps of two milliseconds, like the training, instead of one.
- Every robot on the page is the one in its file: the variety of the training (ADR 0019) is for learning.
