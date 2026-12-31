# ADR 0019: Reaching a point with a robot that is never the same

- Status: accepted
- Date: 2026-12-31

## Context

The first real robot to teach is the arm: bring the tool to a point and keep it there. A policy that has only seen
one arm learns its exact masses and motors, and fails with any other. A real arm is never exactly the one in its
file.

## Decision

1. **Each episode has its own arm.** The mass of every link changes by up to 20 %, the hand carries up to 150 g more,
   motors are up to 20 % stronger or weaker and 15 % stiffer or softer, and dry friction goes from half to one and a
   half times what the file says. The policy is not told: it has to notice.
2. **The policy moves the set point of the motors**, it does not choose it from scratch. Each action shifts it a
   little. A motor with a spring-like loop always sags under a load, and with shifts the policy can keep correcting
   until nothing is left, without knowing the load. It sees how far the joints are from where they were told to be,
   which is what gives the load away.
3. **Points come from postures**: a random posture is chosen, and the point is where its tool is. So every point can
   be reached. Postures that touch the table or the base are thrown away.
4. **An episode goes well if the tool stays within one centimetre of the point during its whole last second.** The
   reward is not that: it says how near the tool is, coarsely from afar and finely from close by, minus a little for
   abrupt moves and for touching anything.
5. **Before training, a hand-written controller has to solve the task.** If geometry and slow corrections are
   enough, a policy that fails is a problem of the training and not of the task.

## Consequences

- `Robot::set_inertia` changes a link without building the world again, with the same checks as when it was created.
- The policy is examined with arms it has not seen, and also outside the range it was trained with, which is
  reported apart.

## Results

`trainings/reach.toml`, 6.5 million steps, three seeds. Each policy was examined with 500 arms it had not seen.

| Seed | Usual variety | 1.5 times as varied | 1.9 times as varied |
| --- | --- | --- | --- |
| 0 | 494 | 492 | 484 |
| 1 | 493 | 491 | 479 |
| 2 | 483 | 483 | 472 |

The hand-written controller of the tests solves about 85 in 100 arms of the usual variety.
