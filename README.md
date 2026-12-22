# MNIST optimizer comparison

A fully connected network (784 → 128 → 128 → 128 → 10) trained on MNIST using five different optimization methods: full-batch GD, mini-batch SGD, SGD with Polyak momentum, AdamW, and Muon for the weights with AdamW for the biases.

Shared forward propagation, cross-entropy loss and backpropagation are implemented once. The optimizer-specific parameters and update rules are implemented separately.

## Full-batch and mini-batch GD

| Full-batch GD | Mini-batch SGD |
| --- | --- |
| ![Full-batch GD](figures/full-batch-gd.png) | ![Mini-batch SGD](figures/mini-batch-sgd.png) |

Learning rate = 0.1; mini-batch size = 128.

Mini-batch GD achieved roughly the same result as full-batch GD under the same number of training steps (test loss around 1.8–1.9), while requiring a fraction of the computation for each parameter update.

## SGD with momentum and Muon

| Polyak momentum | Muon + AdamW |
| --- | --- |
| ![SGD with momentum](figures/polyak-momentum.png) | ![Muon with AdamW](figures/muon-adamw.png) |

Batch size = 128, learning rate = 0.1, momentum = 0.9. Muon biases: β₁ = β₂ = 0.9, λ = 0.1.

In the settings tried, the optimizers with momentum performed better than vanilla GD.

## AdamW

![AdamW training and test loss](figures/adamw.png)

Of the optimization methods and hyperparameters I tried, AdamW with batch size = 128, learning rate = 0.01, β₁ = β₂ = 0.9 and λ = 0.1 gave the best result, pushing the training and test losses close to 10⁻¹.

Losses are compared over 1,000 updates, not by training time. The AdamW implementation omits moment bias correction, and the Muon bias update does not include an epsilon safeguard.

## Code

[optimizers.ipynb](optimizers.ipynb) includes the other runs and hyperparameter settings. Figures are from previous local runs.

~~~sh
pip install -r requirements.txt
python src/optimizer_comparisons/hw2_run_SGD.py
python src/optimizer_comparisons/run_AdamW.py
~~~

The scripts expect [mnist.pkl.gz](https://raw.githubusercontent.com/mnielsen/neural-networks-and-deep-learning/master/data/mnist.pkl.gz) in `data/`. The notebook can download it.

PHY359, University of Toronto. Shared network and data loader adapted from [Michael Nielsen's sample code](https://github.com/mnielsen/neural-networks-and-deep-learning).
