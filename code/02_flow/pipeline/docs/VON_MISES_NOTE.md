# Von Mises in AneuraFlow: why it was left out before, and what changed

## What the earlier reports said
The Module 1/2 reports did not use the label "von Mises". The reason was the referenced
project: its exported quantity named "VonMises" is sqrt(3) x |WSS|. Von Mises stress is a
solid-mechanics invariant of a full 3x3 stress tensor. sqrt(3) x |WSS| is only that
invariant for a pure-shear state, and wall shear stress is a force per area on a fluid
surface, not a tensor in the wall. Applying the name to it was a mislabel, so AneuraFlow
reported WSS as the wall shear traction and did not produce a "von Mises" output.
That position was recorded in the earlier report text and stands for that quantity.

## What changed
Fares's 4 Dec 2026 spec asked for von Mises computed from a real stress tensor, and said
it must not be estimated when the tensor is unavailable. That is a different quantity from
sqrt(3) x |WSS|, so the earlier objection does not apply to it. AneuraFlow now defines it
from the tensor, and the sqrt(3) x |WSS| shortcut is still not used anywhere.

## Definition (one definition, both arms, units Pa)
  sigma = -p I + 2 mu S,  S = sym(grad u)
  s = sigma - tr(sigma)/3 I
  von Mises = sqrt(1.5 s:s)
This is the stress inside the FLUID. Pressure drops out of s, so the full-stress and
viscous-only values agree (measured: 2.5e-13 relative on the synthetic reference).

## The two arms, kept separate
- Exact arm (AneuG-Flow synthetic volume only): reference from the CFD's stored pressure,
  nine velocity gradients and viscosity. The reconstruction is scored against it
  (held-out phases, 3 seeds: RMSE 2.45 Pa, R2 0.847, r 0.927 vs reference mean 4.6 Pa).
- Real-data arm (carotid, MRI, PIV): velocity gradients only, constant assumed viscosity.
  No reference exists. Values are resolution dependent (about 20-25% lower when the
  stencil doubles on PIV). Treat as an experimental map, not a validated output.

## What it is not
It is not wall structural stress. The rupture-relevant von Mises lives in the vessel wall
and needs wall thickness, material properties and a solid mechanics solve. None of those
exist in this project, so that quantity is NOT computed and is never to be inferred from
the fluid value.
