
# Density Matrix Renormalization Group (DMRG)
This repository contains a clean and educational implementation of the Density Matrix Renormalization Group (DMRG) method for one-dimensional quantum spin systems. The code was developed as part of my MSc thesis and is intended to demonstrate how DMRG can be used to compute ground state properties and study quantum phase transitions in simple lattice models.The focus is on clarity, transparency, and physical understanding rather than performance optimizations.

## Overview
Many quantum systems become impossible to solve directly as their size grows, because the number of quantum states increases very rapidly. DMRG is a numerical method that avoids this problem by keeping only the most relevant states needed to describe the system accurately.

This repository implements:
- Infinite DMRG (to grow the system size),
- Finite DMRG (to improve accuracy at fixed size),
- Measurement of physical quantities such as energy, gaps, magnetization, correlations, and entanglement.
- All calculations are done for one-dimensional spin-1/2 systems with open boundaries.
### Models Studied
The code currently supports the following lattice models:

  Transverse Ising Model:
A spin chain with nearest-neighbor interactions and a transverse magnetic field.
This model exhibits a quantum phase transition, which can be detected using:
- Ground state energy,
- Energy gap,
- Order parameter,
- Entanglement entropy.
  
 XXZ Heisenberg Model:
An interacting spin chain with tunable anisotropy.
This model is used to study:
- Gapless and gapped phases,
- Scaling of entanglement,
- Behavior of correlation functions.
### What the Code Does

- The repository demonstrates the full DMRG workflow:
- Build the system step by step
- The chain is grown by adding sites while controlling the size of the Hilbert space.
- Find the ground state
- At each step, the Hamiltonian of the full system is diagonalized using iterative methods.
- Reduce the state space
- Only the most important states are kept, based on the reduced density matrix.
- Improve accuracy
- Finite DMRG sweeps are used to refine the ground state after the target system size is reached.
- Measure observables

The code computes energies, gaps, local observables, correlation functions, and entanglement entropy.

###Intended Audience
This repository is useful for:
- Students learning numerical methods in quantum many-body physics
- Researchers who want a minimal and transparent DMRG implementation
- Anyone interested in how entanglement-based truncation works in practice
- No prior knowledge of DMRG is assumed beyond basic linear algebra and quantum mechanics.
### Limitations
- Designed for one-dimensional systems only
- Not optimized for very large bond dimensions
- Intended as a research/learning code rather than a production-level library
### Background and Reference
This implementation is based on my MSc thesis:
-Nishant Gupta,

Density Matrix Renormalization Group and Its Applications,

Department of Physics, IIT Madras (2017). 

MSc__Thesis

The thesis provides detailed explanations of the algorithms, physical motivation, and numerical results.

License

This repository is provided for academic and educational use.

