# ADR 0020: Moving forward without cheating

- Status: accepted
- Date: 2026-12-31

## Context

A policy looks for reward, not for walking. If the simulator gives away energy when a foot sinks into the floor, or
if a motor can push harder than it should, training finds it and uses it. The result looks like a gait and is a bug.
The usual answer is to watch videos and notice. That does not scale and is not a proof.

## Decision

1. **An auditor watches exams**, step by step of the physics, and reports the worst it saw:
   - *Created energy.* The energy of the robot minus the work of its motors can only go down: friction and impacts
     take energy, and nothing else gives any. The auditor keeps the largest rise of that difference between any two
     moments, so losses do not hide gains. Time stepping makes it wobble a little: gravity is charged with the
     velocity at the end of the step, which is off by `m g Δv dt / 2`. For the hopper that is a few hundredths of a
     joule.
   - *Overlap.* How deep a shape got into another.
   - *Excess effort.* How far a motor went over what it can give at the speed it turns.
2. **Only the foot may touch the ground.** Anything else ends the episode as a failure.
3. **The robot is told a speed**, different in each episode, and is paid for matching it. Being fast is not the aim,
   so throwing itself forward does not pay.
4. **An episode goes well** if the robot is still up after ten seconds and its average speed over the last five was
   within 20 % of what it was told.
5. The auditor is off while training: it costs time, and a robot that cheats would be found in the exam.

## What it found

The first trained hoppers went up to 3.9 N m over what their motors could give. The solver was not converging in some
hard landings: a foot that slides is also lifted or pressed by its friction, and correcting the normal impulse without
counting that overshoots, back and forth, for ever. The fix is in ADR 0010, and a sliding rod is enough to reproduce it.
More sweeps had hidden most of it, which is why the auditor stays. With the fix, the worst is about 0.01 N m.

## Consequences

- Every walking robot is examined with the same auditor, and its numbers are published next to the result.
- Limits for the auditor are checked in tests with a robot that moves a lot, and with one that is made to cheat.
