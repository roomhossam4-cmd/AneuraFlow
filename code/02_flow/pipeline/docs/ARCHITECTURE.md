# AneuraFlow flow-reconstruction networks: architecture (as built, 4 Dec 2026)

Both networks are multilayer perceptrons (MLPs) on Fourier-lifted coordinates that map a
point (x, y, z) to velocity (u, v, w). They are NOT the same network. This file says exactly
how they differ, because they were never compared.

## A. Research network ("arch"): `pinn/arch/phaseA_fourier.py`, class `Net`
- Input: coordinates normalised by (x - centre)/S. Arm "fourier": 32 fixed random frequencies
  B ~ N(0, sigma^2), sigma = 4, numpy seed 12345; features [sin(2 pi X B), cos(2 pi X B)] = 64
  channels. Arm "plain": 3 raw coordinates (the control, kept in every comparison).
- Extra channels in both arms: tanh(d/0.003), tanh(d/0.015) and d, where d = distance to the
  nearest wall node.
- Body: 5 hidden layers, width 192, **tanh** activation, Xavier-normal init, zero bias.
  (Correction: an earlier inventory message called these sinusoidal/SIREN. They are tanh.
  No SIREN arm has been built.)
- Output: 3 velocity components times tanh(d/0.0015), a soft no-slip factor that forces
  velocity to zero at the wall.
- Training: Adam lr 1e-3 with cosine decay, 3000 steps (2500 on the ten-artery block),
  batches 2048 data + 1024 collocation, then 100 LBFGS iterations. Loss = velocity MSE at
  probe nodes + 1e-4 x squared divergence at collocation nodes (the only physics term).
  Wall shear stress labels are never used in training.
- Loss history is now written to `pinn/arch/loss_history/<case>_<arm>_<seed>.jsonl`
  (step, data, div, div_weight). Logging was added after all published runs and is not yet
  exercised by a run, so no carotid convergence curve exists yet.

## B. Shipped pipeline network: `aneuraflow-pipeline/afpipe/flow.py`, class `FourierMLP`
- Input: coordinates only, normalised the same way. 24 fixed Fourier frequencies (config
  `nfreq`), sigma 4, torch generator seeded with the run seed; features sin/cos = 48 channels.
- Body: 4 hidden layers, width 128, **SiLU**, default PyTorch init.
- Output: 3 velocity components, no wall factor.
- Training: Adam lr 1e-3, 800 steps by default (1500 in the demo config), loss = velocity MSE
  on the measured samples only. **No divergence term, no wall-distance channels, no no-slip
  factor, no LBFGS.**

## What is and is not established
- Established (ten carotid geometries, same protocol, `results_fourier.jsonl`): Fourier
  features beat the plain-coordinate control on the research network (WSS r 0.923 vs 0.522,
  10 of 10). That justifies keeping the Fourier lift. Nothing was replaced.
- NOT established: whether the pipeline network (4x128 SiLU, data loss only) matches the
  research network (5x192 tanh, with distance channels, no-slip factor, divergence term,
  LBFGS). They have never been scored against each other. It is an open question, not an
  equivalence. The pipeline's demo number (velocity error 20.4%, WSS corr 0.723 on one carotid
  case, one seed) must not be quoted as the research network's performance.
- The Fourier gain did not transfer to the two measurement lines (PURR MRI, PIV) in the v6
  report; GP-RBF is the reference there.
- A proper comparison would score both on the same masks and seeds. It has not been run.
