# ADR 0012: How the comparison with MuJoCo is made

- Status: accepted
- Date: 2026-12-31

## Context

ADR 0003 asks for a comparison with MuJoCo on the same robots, with the differences published. A comparison is
worth little if both sides share the data that could be wrong, or if its settings are chosen to look good.

## Decision

1. **Each engine reads the URDF files by itself.** That puts the reader of ADR 0011 to the test as well. What
   MuJoCo skips, motors and friction with the ground, is read again in Python and not taken from the Rust side.
2. **The Rust side is an example of `mn-physics`** that prints, as JSON, each scene with its starting data and its
   result. No starting data is written twice.
3. **Without contacts the two must agree to rounding**, and the script fails if they do not.
4. **With contacts only the end is compared**, and nothing fails: the models differ. When there is a closed form,
   it is published next to both.
5. **MuJoCo is made as rigid as it can be without misbehaving**, with the same settings in every scene. They are
   in the report, along with the setting that was discarded and why.
6. **It is run by hand**, not in CI. The report is generated and committed.

## Consequences

- Closed forms remain the strongest evidence. MuJoCo is only one more opinion.
- A new version of MuJoCo can change the report. The version is pinned and written in it.
