# ADR 0024: Where the time of a training goes, and why there is no GPU engine

- Status: accepted
- Date: 2026-12-31

## Context

ADR 0002 left the GPU for later: only if a measurement said that it pays. Now there are whole trainings to measure.
The trainer keeps three clocks: moving the worlds, deciding what to do, and learning from it. It prints them when it
ends, so anybody can repeat this.

Seconds per iteration on an eight-core desktop processor (sixteen threads), with the settings in `trainings/`:

| Task | Threads | Before | Physics, before | After | Physics, after |
| --- | --- | --- | --- | --- | --- |
| walk | 1 | 20.59 | 68 % | 16.28 | 85 % |
| walk | 16 | 2.23 | 57 % | 1.68 | 72 % |
| hop | 1 | 5.30 | 25 % | 2.69 | 51 % |
| hop | 16 | 0.80 | 19 % | 0.46 | 35 % |
| reach | 1 | 2.58 | 23 % | 1.28 | 47 % |
| reach | 16 | 0.48 | 14 % | 0.26 | 28 % |

## Decision

1. **No GPU engine.** Before touching anything, a physics that took no time at all would have made the quadruped train
   2.3 times faster and the arm 1.2 times. That is the ceiling, and it costs a second engine in single precision, with
   its own solver, that would have to be checked against this one forever. The longest training takes about twenty
   minutes.
2. **The networks were the cheap win.** Two loops did one number at a time: the hyperbolic tangent, which was a call to
   the system library, and the dot product on the way back, where each sum waited for the previous one. The tangent is
   now a quotient of polynomials, off by less than 5e-7, and the dot product keeps eight sums at once.
3. **The build asks for a processor from 2013 or later** (`x86-64-v3`, in `.cargo/config.toml`). The networks go almost
   twice as fast, and what comes out is the same bit by bit with and without it: Rust never merges a product and a sum
   on its own.
4. **Compiling all crates as one is not worth it**: 4 %, within the noise, for much longer builds.

## Consequences

- The tangent no longer depends on the system library, so a training depends a little less on the machine.
- Sixteen threads are ten times faster than one with the quadruped and five times with the arm. One thread still
  does the shuffling, the adding of gradients and the statistics of what is seen. It shows in the small tasks, which
  take two or three minutes anyway.
