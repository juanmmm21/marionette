# ADR 0010: A world of robots, and how contacts push

- Status: accepted
- Date: 2026-12-31

## Context

A block on a ramp and a stack of boxes are several free bodies, and each of them is a model of its own
(ADR 0005). Contacts tie them together, so a step can no longer be taken robot by robot. ADR 0001 asks for
velocity impulses with Coulomb friction solved by projected Gauss-Seidel.

## Decision

1. **A `World` owns the robots, the fixed scenery and gravity**, and it is what advances. A loose object is
   a robot with one link. Forces, efforts and commands are set on each robot and last until changed.
2. **Shapes belong to links**, with their pose and their friction coefficient. The coefficient of a pair is
   the geometric mean of the two, so two equal surfaces keep their value.
3. **A contact only stops the approach.** At the end of the step, the speed at which the two points come
   together is at most the gap divided by the step. Impacts do not bounce.
4. **Friction is a cone, not a pyramid**: the tangential impulse is at most `mu` times the normal one in any
   direction. It acts at points, so a ball rolls and spins without resistance.
5. **Overlap is removed by moving, not by pushing.** Velocities are solved first. Then a second pass finds
   the smallest displacement that leaves no overlap and no joint beyond its stop, and it is applied to the
   positions only. The usual shortcut, a velocity proportional to the overlap, gives energy to the robot,
   and a learner would find it.
6. **Joints and contacts are swept together**, the contacts once in each direction, starting from the
   impulses of the previous step. A contact
   recognises its previous self by being the nearest one of the same pair. A wrong match costs sweeps, not
   correctness.
   *Added later:* while a contact slides, its friction grows with the normal impulse and may push the two sides
   apart too. The normal impulse is corrected counting that drag. Without it, with enough friction the two
   corrections undo each other and never settle. The solution is the same, and now it is reached (ADR 0020).
7. **Links joined by a joint do not collide with each other**, nor do fixed things among themselves.
8. **What is searched grows with speed**: shapes closer than a small margin plus what they can approach in
   the step.
9. **Memory for the worst case is reserved when something is added to the world.**

## Consequences

- What is left unsolved is reported in two numbers: the last change of velocity, and the deepest overlap.
- A step that fails names the robot, the link and the step, and no robot moves.
- Memory grows with the square of the number of shapes. That suits a few dozen, not thousands.
- Objects placed overlapping come apart in one step without speed, however large the jump.
- A tall stack does not finish solving. Ten boxes, at 100 sweeps and steps of a millisecond, tremble and shift by up
  to 0.3 mm. At 400 sweeps they settle within a hundredth or two of a millimetre, and at 1600 within half a
  thousandth. A perfectly aligned stack looks better than it is: its symmetry hides the error, and a different version
  of the floating point functions is enough to lose it.
- Results repeat exactly on the same machine. On another one, sines and square roots of sums may differ in the last
  digit, and long simulations with contacts drift apart.
