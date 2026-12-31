# ADR 0013: How the browser shows the engine

- Status: accepted
- Date: 2026-12-31

## Context

The browser runs the real engine and Three.js only draws (ADR 0003). The boundary between both has to be
narrow, or physics ends up leaking into TypeScript.

## Decision

1. **`mn-wasm` is a stage**: one robot with its motors, a floor and a starting pose. It lives in `stage.rs`, which
   knows nothing about browsers and is tested like any other crate. `lib.rs` only translates.
2. **What crosses is a list of shapes, once, and their poses in the world, once per frame.** Poses are 3x4 matrices
   that go straight into Three.js. TypeScript knows nothing about links or joints.
3. **What is drawn is what collides**, not the `visual` of the file. Nothing seems to touch without touching. Joints
   with a motor are added as discs, for the eye only.
4. **Physics always advances in steps of one millisecond.** The page counts how many are due. If the device cannot
   keep up, time runs slower; steps never get longer.
5. **The robots are inside the WebAssembly file**, so there is nothing else to download or to fail.
6. **No framework.** One screen with a handful of buttons does not need one.

## Consequences

- Everything a visitor can do has to be a method of the stage, and so can be tested without a browser.
- Meshes, if some day there are any, will need their own path.
