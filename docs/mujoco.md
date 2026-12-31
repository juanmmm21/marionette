# Compared with MuJoCo

Written by `tools/oracle/compare.py` with MuJoCo 4.2.0. Do not edit by hand.

```bash
python3 -m venv tools/oracle/.venv
tools/oracle/.venv/bin/pip install -r tools/oracle/requirements.txt
tools/oracle/.venv/bin/python tools/oracle/compare.py
```

## Dynamics

Both engines read the same URDF files. Largest relative difference over 100 random poses, velocities and
efforts per robot, with nothing touching or braking it. The script fails above 1e-09.

| Robot | Mass matrix | Accelerations |
| --- | --- | --- |
| arm | 2e-15 | 1e-13 |
| hopper | 2e-16 | 4e-14 |
| quadruped | 1e-15 | 1e-14 |

## Contacts with a known answer

| Scene | Exact | marionette | MuJoCo |
| --- | --- | --- | --- |
| A box slides down a slope of 35 degrees, friction 0.5 | 0.8044 m | 0.8052 m | 0.8040 m |
| A box at 2 m/s brakes on level ground, friction 0.4 | 0.5097 m | 0.5087 m | 0.5087 m |
| A ball rolls down a slope of 20 degrees | 1.1983 m | 1.1995 m | 1.1995 m |
| A ball at 2 m/s skids until it rolls, friction 0.3 | 1.4840 m | 1.4838 m | 1.4836 m |
| Five boxes stay stacked: height of the last one | 0.9000 m | 0.9000 m | 0.9000 m |

The millimetre that a box is off comes from the step: a body whose speed changes steadily is off by half a step at the
speed it gained or lost.

## Where things end up

How far apart the two engines leave the same scene. For robots, position and tilt are those of the trunk; if the
base is bolted, the position is that of the sliding joint that differs most.

| Scene | Position | Tilt | Worst joint |
| --- | --- | --- | --- |
| A box slides down a slope of 35 degrees, friction 0.5 | 2.72 mm | 0.05° | – |
| A box at 2 m/s brakes on level ground, friction 0.4 | 0.01 mm | 0.00° | – |
| A ball rolls down a slope of 20 degrees | 0.00 mm | 0.00° | – |
| A ball at 2 m/s skids until it rolls, friction 0.3 | 0.12 mm | 0.12° | – |
| Five boxes stay stacked: height of the last one | 0.01 mm | 0.00° | – |
| A tilted box falls and comes to rest | 1.80 mm | 0.00° | – |
| A leaning capsule topples | 1.20 mm | 0.00° | – |
| The arm holds a pose for 2 s | 0.00 mm | – | 0.07° |
| The quadruped drops 2 cm and stands for 2 s | 0.33 mm | 0.01° | 0.04° |
| The same, on the ground and pushed sideways at 0.6 m/s | 1.99 mm | 0.05° | 0.13° |
| The quadruped collapses without its motors, after 2 s | 1.93 mm | 0.07° | 1.40° |
| The hopper drops 5 cm and lands, after 0.4 s | 0.02 mm | – | 0.06° |

## What is different on purpose

- Contacts here do not give way. In MuJoCo they are springs. They are set to respond in 4 ms, `solref` = `0.004 1`
  and `solimp` = `0.99 0.999 0.0001 0.5 2`, far stiffer than its defaults. At 2 ms, the least it allows with this step, the box
  on the slope starts to jump, so that setting was discarded.
- Both use steps of 1 ms. MuJoCo runs with elliptic cones, `impratio` 100 and the geometric mean of
  the two friction coefficients, which is the rule here.
- Motors have no delay in these scenes. Here their effort also falls with speed; in MuJoCo it only has a maximum.
- Joint friction and stops are exact here and slightly soft in MuJoCo.
