# Genesis-Ω (`Omega-20K`)

**A 19,898-parameter byte-level language model with `14.4 KB` $O(1)$ streaming state that beats parameter-matched RoPE Transformer, Mamba-SSM, Signed minGRU, GatedDeltaProduct, and Genesis v3.1 simultaneously on language compression, 4× length extrapolation, live real-text copying (`+0.280 BPB`), and `99.2%` formal Chomsky $NC^1$ reasoning.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/danasur579-spec/genesis-omega/blob/main/notebooks/Genesis_Omega_20K_Paper_T4_L4.ipynb)
![Params](https://img.shields.io/badge/params-19%2C898-7c3aed)
![State](https://img.shields.io/badge/O(1)_state-14.4_KB-0ea5e9)
![Chomsky](https://img.shields.io/badge/Chomsky_AVG--6-99.2%25-10b981)
![License](https://img.shields.io/badge/license-MIT-slate)

---

![Genesis-Omega Results](figures/genesis_omega_results.png)

---

## Key Results (Strict `≤ 20,000` Trainable Parameters, Zero External Memory)

### 1. TinyShakespeare Full GPU Convergence (`4,000` steps, `B=64`, `T=256`) + 6-Task Chomsky Gauntlet

| Model (`≤ 20K`) | Params | State @ `T=1024` | Val BPB ↓ | Alice OOD ↓ | Real-Text CopyDrop `[P \|\| P]` ↑ | Chomsky AVG-6 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| **`Genesis_Omega_20K`** | **19,898** | **14.4 KB** | **2.432** | 5.275 | **+0.280** | **0.992** |
| `GenesisV31_4xLooped` | 19,300 | 14.4 KB | 2.524 | 5.564 | -0.003 | 0.357 |
| `MambaStyle_SSM_2L` | 19,808 | 1.0 KB | 2.594 | **4.931** | +0.001 | 0.464 |
| `RoPE_Transformer_2L` | 19,104 | 256.0 KB | 2.603 | 9.647 | -0.002 | 0.362 |

- Beats `zlib-9` (`3.112 BPB`) by **`-0.680 BPB`**, `RoPE Transformer` by **`-0.171 BPB`**, `Mamba-SSM` by **`-0.162 BPB`**, and `Genesis v3.1` by **`-0.092 BPB`**.
- **Only model under 20K parameters exhibiting live in-context copying on real text** (`+0.280 BPB` drop on repeated passages `[P || P]`, while RoPE Transformer, Mamba-SSM, and Genesis v3.1 remain flat at `~0.000`).
- **+52.8 percentage points** higher average OOD accuracy across the 6-task Chomsky & Reasoning Gauntlet (`0.992` vs `0.464` best baseline).

### 2. Per-Task Formal Chomsky & Reasoning OOD Breakdown (`2×` Length Extrapolation)

| Architecture (`≤ 20K`) | Params | Parity OOD | S3 OOD | **A5 ($NC^1$) OOD** | Dyck-2 OOD | **MQAR** | **Induction** | **AVG-6** ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Genesis-Ω` (`Omega_20K`)** | **19,898** | **1.00** | **1.00** | **1.00** | **0.98** | **1.00** | **0.97** | **0.992** |
| `Evolved_107da3f6` | 19,202 | 0.99 | 0.31 | 0.38 | 0.97 | 0.11 | 0.02 | 0.462 |
| `SignedMinGRU_2L` | 19,744 | 1.00 | 0.26 | 0.40 | 0.98 | 0.04 | 0.02 | 0.450 |
| `MambaStyle_SSM_2L` | 19,808 | 1.00 | 0.23 | 0.38 | 0.97 | 0.04 | 0.02 | 0.442 |
| `GatedDeltaProd_Conv_2L` | 19,756 | 0.98 | 0.23 | 0.37 | 0.96 | 0.04 | 0.01 | 0.432 |
| `GatedDeltaNet_Conv_2L` | 19,944 | 0.86 | 0.25 | 0.36 | 0.94 | 0.04 | 0.02 | 0.412 |
| `GenesisV31_4xLooped` | 19,300 | 0.57 | 0.20 | 0.33 | 0.95 | 0.04 | 0.02 | 0.351 |
| `RoPE_Transformer_2L` | 19,104 | 0.52 | 0.21 | 0.28 | 0.92 | 0.16 | 0.00 | 0.349 |

### 3. Independent Cross-Corpus Validation — WikiText-2 & 4× Length Extrapolation (`T=128 → 512`)

| Architecture (`≤ 20K`) | Params | WikiTest BPB ↓ | Alice OOD ↓ | 4× Extrap `T=512` (Tail) ↓ | CopyDrop ↑ |
|---|---:|---:|---:|---:|---:|
| **`Genesis-Ω` (`Omega_20K`)** | **19,898** | **2.547** | **4.853** | **2.508** | **+0.035** |
| `SignedMinGRU_2L` | 19,744 | 2.661 | 5.052 | 2.630 | +0.000 |
| `MambaStyle_SSM_2L` | 19,808 | 2.719 | 5.011 | 2.675 | +0.000 |
| `RoPE_Transformer_2L` | 19,104 | 2.917 | 5.540 | 4.172 | +0.005 |

### 4. Parameter-Matched 4-Component Causal Ablation Study (TinyShakespeare, 600 steps)

| Variant (all `19,883–19,954` params) | Val BPB ↓ | Alice OOD ↓ | CopyDrop ↑ | Parity | S3 | A5 | Dyck-2 | MQAR | Ind | AVG-6 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Genesis-Ω` (Full 4 Pillars)** | **2.743** | 4.875 | **+0.129** | **1.00** | **1.00** | **1.00** | 0.98 | **1.00** | **0.97** | **0.992** |
| `− Hadamard Bit-Nibble Codec` | 2.923 (`+0.180`) | 5.499 (`+0.624`) | +0.007 | 0.98 | 1.00 | 1.00 | 0.98 | 1.00 | 0.77 | 0.955 |
| `− Spin(4) Biquaternion Rotor` | 2.781 (`+0.038`) | 5.018 (`+0.143`) | +0.092 | 0.99 | **0.24** | **0.41** | 0.98 | 1.00 | 0.97 | 0.764 |
| `− HoloDelta Shift-Key Memory` | 2.734 | 4.670 | **-0.003** | 0.66 | 0.99 | 1.00 | 0.99 | **0.04** | **0.02** | 0.618 |
| `− Looped DenseSkip (L=1)` | 2.810 (`+0.067`) | 4.707 | +0.014 | 1.00 | 1.00 | **0.52** | 0.98 | 1.00 | 0.90 | 0.900 |

---

## Architecture: Four Synergistic Pillars

1. **Hadamard Bit-Nibble Compositional Byte Codec:**
   $$E_{\text{eff}}(b) = W_{\text{struct}}\,\phi(b) + E_{\text{hi}}[\text{hi}(b)] \odot E_{\text{lo}}[\text{lo}(b)] \in \mathbb{R}^D$$
   Full-rank $256 \times D$ tied byte representation in **$72 D$ parameters** (`2,880` params at $D=40$ — **3.55× smaller** than `Embedding(256, 40)`), breaking additive nibble independence via CP-rank-$D$ Hadamard factorization.

2. **Singularity-Free $\operatorname{Spin}(4) = SU(2)_L \times SU(2)_R$ Biquaternion Rotor ($h_0 = e_1 \in S^3$):**
   $$h_t = (1 - \gamma_t)\,\big(p_t \otimes h_{t-1} \otimes \bar{q}_t\big) + \gamma_t\,u_t$$
   Left-only $SU(2)_L$ stalls at `48.5%` on $A_5$ (double-cover sign ambiguity), and Cayley $SO(4)$ stalls at `61.8%` (singularity at $\pi$-involutions). Biquaternion $\operatorname{Spin}(4)$ covers all of $SO(4)$ smoothly with an exact $O(\log T)$ Hillis–Steele parallel scan — hitting **`100%` on Parity, $S_3$, and $A_5$ ($NC^1$-complete)** while improving natural English Val BPB by `-0.038`.

3. **Zero-Parameter Holographic N-Gram Shift-Key DeltaNet:**
   Constructs a 0-parameter $5\times$ order-sensitive Holographic Reduced Representation (HRR) of unigrams + circular-rolled bigrams + trigrams, paired with **asymmetric Shift-1 key binding** ($q_t = \Phi(u_t),\; k_t = \Phi(u_{t-1})$) inside a rectangular $[d_m \times 5 d_m]$ exact chunkwise WY Gated DeltaNet ($\lambda_{\min} = 0.97$) — unlocking `100%` MQAR, `97%` Induction, and `+0.280 BPB` live real-text copying.

4. **Decoupled Sandwich Pre-Norm DenseSkip Looped Core (`L=4`):**
   Runs the Algebraic Twin **once** on pristine embeddings $x_0$ (preventing loop corruption and running 4× faster), runs 3 shared Pre-Norm DenseSkip iterations of `Conv(k=4) + Blelloch SignedMinGRU + SwiGLU`, injects the Algebraic Twin cleanly before the final refinement loop, and reads out through tied Hadamard logits.

---

## Quickstart

Pure PyTorch — zero custom C++/CUDA compilation required.

```python
import torch
from genesis_omega import build_genesis_omega_20k

model = build_genesis_omega_20k()
print(f"Params: {model.param_count():,} | O(1) State: {model.state_kb():.2f} KB")
# Params: 19,898 | O(1) State: 14.41 KB

x = torch.randint(0, 256, (4, 256))
y = torch.randint(0, 256, (4, 256))
loss = model.forward_loss(x, y)
loss.backward()
```

To reproduce all benchmarks on a free Google Colab T4 or L4 GPU (~6–9 min): click the **Open in Colab** badge above and run `notebooks/Genesis_Omega_20K_Paper_T4_L4.ipynb`.

---

## Citation

```bibtex
@misc{sur2026genesisomega,
  author = {Daniil Sur},
  title  = {Genesis-Omega: Algebraic-Holographic Synthesis for Universal Sub-20K Byte Language Models},
  year   = {2026},
  url    = {https://github.com/danasur579-spec/genesis-omega}
}
```
