# ADR 0002: Learning is written here too, on the CPU first

- Status: accepted
- Date: 2026-12-30

## Context

Robots learn to move by trial and error in many simulations at once. The usual route is Python,
PyTorch and an existing trainer. The networks that control a robot of this size are small: a couple
of layers with a few hundred units at most.

## Decision

1. **PPO in Rust, without a machine learning framework.** Networks are small multilayer perceptrons
   with their own backpropagation, checked against finite differences.
2. **The trainer is proven before the robots are.** It has to solve a pendulum swing-up and a
   cart-pole, where the right answer is known, before it is used on an arm or on legs. Otherwise a
   robot that does not learn could be a fault of the physics, the reward or the trainer.
3. **CPU first, GPU when measured.** Environments run in parallel over CPU threads. A `wgpu` compute
   version is written once the CPU one is correct, and it stays only if a benchmark of the whole
   training run, not of a single kernel, shows that it is faster.
4. **The GPU engine is a second implementation, in `f32`**, compared with the reference step by step
   within a stated tolerance. It is never the one that defines what is right.
5. **Every run can be repeated.** A run stores its configuration, its seed, the commit and its
   curves. Results are reported over several seeds, never only the best one.
6. **Training varies the world**: masses, friction, motor strength, delay and sensor noise. A policy
   that only works with exact numbers is of no use outside the simulator.

## Consequences

- Policies are small files that the browser runs with the same Rust code, compiled to WebAssembly.
- No paid service and no cloud GPU is needed.
