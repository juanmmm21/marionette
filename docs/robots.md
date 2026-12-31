# What the robots can do

Written by `tools/exams.sh`. Do not edit by hand.

Each robot in `policies/` takes 500 exams it has never seen, in simulators as varied as those of its
training, and then 1.5 and 1.9 times as varied. Masses, motor strength, stiffness, friction and load change
from one exam to the next.

| Task | Usual variety | 1.5 times | 1.9 times | Energy out of nowhere | Work per exam | Overlap | Over the motor limit |
| --- | --- | --- | --- | --- | --- | --- | --- |
| walk | 96.6 % | 93.0 % | 88.6 % | 0.007 J | 69.7 J | 0.00 mm | 2.0e-4 N m |
| hop | 99.2 % | 96.2 % | 89.8 % | 0.004 J | 110.6 J | 0.00 mm | 6.4e-3 N m |
| reach | 98.4 % | 98.0 % | 95.2 % | 0.000 J | 1.6 J | 0.00 mm | 4.5e-5 N m |
| pick | 99.4 % | 99.2 % | 98.8 % | 0.001 J | 2.7 J | 0.96 mm | 2.0e-1 N m |

The last four columns are the worst that the auditor of ADR 0020 saw in the exams of usual variety. For the
arm that picks a cube, the last one is a force of its fingers, in newtons, out of the 8 N they can give. ADR 0022
measures where that and the overlap come from, and that the arm does as well without them.
