# ADR 0016: The networks

- Status: accepted
- Date: 2026-12-31

## Context

ADR 0002 decided to write the networks here. They are small and always of the same kind, so a general
differentiation engine would be more code than the networks themselves. But a wrong derivative does not crash: the
robot just learns worse, and nobody knows why.

## Decision

1. **One kind of network**: fully connected layers with `tanh` between them and nothing after the last. `tanh` is
   bounded, so a strange observation cannot produce a huge action.
2. **The backward pass is written by hand** for that shape, over a whole batch at a time.
3. **The code is generic over `f32` and `f64`.** Training uses `f32`. The derivatives are checked in `f64`, against
   central differences, where they agree to seven digits; in `f32` the check would hide errors of a few per cent.
4. **All the parameters are one flat list**, and so are the gradients. The optimiser, the clipping and the file on
   disk need to know nothing about layers.
5. **Weights start orthogonal**, with a gain per layer. The last layer of a policy starts almost at zero, so that a
   new robot does nothing in particular instead of something at random.
6. **The optimiser is Adam**, with its usual correction for the first steps.

## Consequences

- Another kind of layer means writing another backward pass, and checking it in the same way.
- `tanh` comes from the platform. Results are the same for the same build, but not between native and WebAssembly.
