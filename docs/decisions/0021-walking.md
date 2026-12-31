# ADR 0021: Walking on four legs

- Status: accepted
- Date: 2026-12-31

## Context

The quadruped has twelve motors and falls easily. It has to walk where it is told and stay up when it is pushed.
The rules of ADR 0019 (no two robots are the same) and ADR 0020 (an auditor) apply to it too.

## Decision

1. **It is told a velocity**: forward, sideways and turning. The order changes once in the middle of each episode,
   and one order in ten is to stand still.
2. **It is pushed twice per episode**, at random moments and in random directions, with a force on the trunk that
   lasts a tenth of a second and would change its speed by up to 1 m/s: as much as the robot weighs. The policy is not told.
3. **The auditor counts the work of the push** like that of a motor: that energy does have an owner.
4. **What is paid**: matching the order. What is charged: bouncing, rocking, leaning, effort, abrupt orders and feet
   that slide while they carry weight. Feet are paid for the time they spend in the air, because shuffling is easier
   to find than walking and does not work on a real floor. The total never goes below zero, or falling at once would
   pay more than trying.
5. **Falling** is touching the ground with anything but a foot or a shin, or leaning more than sixty degrees.
6. **An episode goes well** if the robot is up at the end and, over the last three seconds, its average velocity is
   within 0.1 m/s and 0.2 rad/s of the order.

## Consequences

- Actions are shifts around a standing posture, as in the hopper, and not of the set point, as in the arm: a gait is
  a rhythm, and what has to be found is where each joint goes at each moment.
- The reward has several terms, and their weights are a matter of taste. The exam has none of them.

## Results

`trainings/walk.toml`, 39 million steps, three seeds. Each policy was examined with 500 quadrupeds it had not seen.

| Seed | Usual variety | 1.5 times as varied | 1.9 times as varied |
| --- | --- | --- | --- |
| 0 | 483 | 465 | 443 |
| 1 | 485 | 467 | 446 |
| 2 | 496 | 472 | 442 |

In the exams with the usual variety, motors did between 58 and 70 J of work per episode. At most 0.009 J appeared from
nowhere, no shape went into another by a hundredth of a millimetre, and no motor went over its limit by more than
0.0002 N m.
