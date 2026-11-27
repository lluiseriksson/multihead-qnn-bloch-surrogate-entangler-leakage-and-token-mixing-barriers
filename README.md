# Exact Bloch-Sphere Surrogates, Heisenberg $R_{zz}$ Entangler Leakage, and Token-Mixing Barriers for Multi-Head Quantum Neural Networks inside Large Language Models

**Author:** Lluis Eriksson (Independent Researcher; formal verification, exact $\mathbb{Q}[i]$ statevector/Heisenberg certificate verification, adversarial testing, and manuscript typesetting conducted with transparent assistance from Google Antigravity)  
**License:** Code under MIT; manuscript and figures under CC-BY-4.0  
**Release:** `v1.0.0` (November 27, 2026)

## Overview

Resolving the three central theoretical anomalies left open by Amoussou, Aizpurua, Singh, Orús, and Jacobsen (arXiv:2611.15250, Nov 2026 — multi-head QNN replacement of Qwen3-30B-A3B transformer blocks on a 156-qubit IBM Heron processor):

1. **Exact $O(n_q L)$ Classical Bloch Surrogate (Theorem 1):** Proves that entangler-off ($\gamma = 0$) dense-angle-encoded heads factorize into $n_q$ decoupled $\mathrm{SO}(3)$ Bloch trajectories reproducing every 1- and 2-qubit Pauli expectation identically with $64/3\times$ state compression at $n_q = 8$ and zero $2^{n_q}$ statevector cost.
2. **Odd-Parity Mixer Collapse & Exact Heisenberg $R_{zz}$ Leakage Laws (Theorem 2):** Proves strict odd-even $L^2$ orthogonality of the no-circuit control $M_2\tanh(M_1 x)$ (explaining $\alpha = 0.0042\text{--}0.0056$ collapse on Layer 1) and derives closed-form single-layer weight-$\ge 3$ leakage formulas for every operator in the open-chain local readout pool ($1 - \cos^2\gamma_{q-1}\cos^2\gamma_{q+1}$ for interior transverse 2-qubit $\{X,Y\}_q\{X,Y\}_{q+1}$, $75\%$ single-layer loss at $\gamma = \pi/4$, $100\%$ extinction at $\gamma = \pi/2$, $28/87 = 32.2\%$ mean single-layer loss across all 87 open-chain pool observables at $n_q = 8$).
3. **Position-Wise Token-Mixing Barrier & Readout Dominance (Theorem 3):** Proves the exact conditional-variance floor $\mathbb{E}[\operatorname{Var}(F_t(X) \mid x_t)]$ for any position-wise replacement and proves that the classical readout accounts for $\ge 2/3$ of all parameters for $d_h \ge 14$ ($131{,}072 / 145{,}281 = 90.22\%$ in Qwen3-30B).

## Verification Quickstart

```bash
lean -DwarningAsError=true lean/MultiHeadQnnTheory.lean
python verification/verify_multihead_qnn.py
pytest -q
python scripts/generate_figures.py
tectonic paper/main.tex
```
