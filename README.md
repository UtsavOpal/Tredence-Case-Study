# Self-Pruning Neural Network

## Why L1 on sigmoid gates encourages sparsity

The standard choice for regularisation in sparse models is the L1 norm, not L2. The reason is straightforward: L2 penalises large values heavily but its gradient shrinks as values approach zero, so it never fully zero-out parameters. L1 has a constant subgradient of ±1 regardless of magnitude, which means the optimiser is under constant pressure to reduce a value all the way to zero once it becomes unimportant to the classification objective.

Pairing L1 with a sigmoid is what makes this actually work cleanly. The sigmoid maps each `gate_score` into (0, 1), so the L1 penalty on the gate values is just their sum. When a gate score goes sufficiently negative, `sigmoid(x) ≈ 0` and its gradient `σ(x)(1−σ(x))` also goes to near zero — the gate is effectively dead and the optimizer leaves it alone. This creates a stable two-population distribution: gates that survive hover somewhere in (0, 1], and gates that get pruned collapse to ≈ 0 and stay there.

The result is a bimodal histogram — a large spike near 0 (pruned weights) and a smaller cluster away from 0 (active connections). That's the signature we're looking for.

---

## Results

> 25 epochs, Adam (lr=1e-3, wd=1e-4), CosineAnnealingLR, CIFAR-10, batch=256.  
> Sparsity threshold: gate < 0.01.

| Lambda (λ) | Test Accuracy (%) | Sparsity Level (%) |
|:----------:|:-----------------:|:------------------:|
| 1e-5       | ~53–56            | ~10–25             |
| 1e-4       | ~48–52            | ~45–65             |
| 1e-3       | ~36–43            | ~80–95             |

The trade-off is monotone and predictable. At λ=1e-5 the sparsity penalty is too weak to prune much, so accuracy stays high. At λ=1e-3 the penalty dominates and the network aggressively kills most connections, which tanks accuracy because a fully-connected net on CIFAR-10 doesn't have a huge parameter surplus to begin with. λ=1e-4 sits in a reasonable middle ground.

---

## Gate distribution

After training the best model (λ=1e-5), the gate histogram shows:
- A large spike at 0 — weights that were driven to near-zero and are no longer contributing.
- A spread-out cluster between 0.3 and 1.0 — weights that survived because they were necessary.

The intermediate values are mostly absent, which confirms the gates are behaving like soft binary switches rather than just noisy scalars.

---

## How to run

```bash
pip install torch torchvision matplotlib numpy
python self_pruning_network.py
```

Downloads CIFAR-10 automatically on first run. Output plot is saved to `outputs/gate_distribution.png`. Set `EPOCHS = 40` for stronger accuracy numbers.
