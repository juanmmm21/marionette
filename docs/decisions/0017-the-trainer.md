# ADR 0017: The trainer

- Status: accepted
- Date: 2026-12-31

## Context

ADR 0002 chose PPO. The algorithm fits in a page, but its results depend on a dozen details that papers mention in
passing. They are written down here, so that when a robot does not learn there is a list to go through.

## Decision

1. **Two separate networks**: the policy and the one that guesses how much is still to be earned. They share
   nothing, so neither can spoil the other.
2. **The policy is a bell curve around what the network says**, with a width per action that is learned and does not
   depend on what is seen. Tasks clip the action. Once trained, the robot uses the centre and not the draw.
3. **What is seen is normalised** with the running mean and deviation of everything seen so far, and clipped at ten
   deviations. The policy carries those numbers with it. Rewards are divided by the running deviation of the
   discounted sum, and never shifted: that would change what is worth doing.
4. **Advantages use GAE.** Nothing is added after a failure. When time runs out, what was still to be earned is
   guessed from the last thing seen, which `Fleet` keeps.
5. **The learning rate follows the KL divergence** between the policy that collected the data and the current one: it
   goes down when the policy moves twice as far as wanted, and up when it moves less than half.
6. **Gradients are summed in fixed pieces and in a fixed order.** Threads share the pieces, so the result is the same
   with any number of them.
7. **Copies are never in step with each other.** The first episode of each one is cut at a different moment. Without
   this, episodes of the same length start together, each iteration shows a single stretch of them (all swinging up,
   or all standing still), and what is learned in one is forgotten in the next. It was found by measuring: two
   pendulums out of five learned to stand and later forgot it, and with this change they no longer did.
8. **A gradient that is not finite stops the training**, with the iteration in which it happened.
9. **The slopes of the loss are checked against finite differences** in `f64`, like those of the network.

## Consequences

- A trained policy is one network, one width per action and the numbers that normalise what it sees.
- The trainer is judged by tasks with a known solution, over several seeds, and all of them are reported.
