# MNIST optimizer comparison

I compared full-batch gradient descent, mini-batch SGD, SGD with Polyak momentum, AdamW, and Muon with AdamW on the biases. They all train the same fully connected MNIST classifier with three hidden layers of width 128.

## What I found

| Full-batch GD | Mini-batch SGD |
| --- | --- |
| ![Training and test cross-entropy for full-batch gradient descent](figures/full-batch-gd.png) | ![Training and test cross-entropy for SGD with batches of 128](figures/mini-batch-sgd.png) |

At learning rate 0.1, both runs ended near 1.8–1.9 test cross-entropy after roughly 1,000 updates. The mini-batch curve is noisier, but each update uses 128 examples instead of all 50,000. This is a comparison by update count, not by wall-clock time.

![Training and test cross-entropy for the lowest-loss AdamW setting](figures/adamw.png)

AdamW gave the lowest loss of the settings I tried: test cross-entropy was on the order of 0.1 near the end with batch size 128, learning rate 0.01, both moment coefficients set to 0.9, and weight decay 0.1. This implementation omits moment bias correction. The Muon bias update also lacks an epsilon safeguard.

## Run it

Open [optimizers.ipynb](optimizers.ipynb) for the other runs and their settings. The figures are saved local runs, not a fresh notebook execution.

~~~sh
pip install -r requirements.txt
python src/optimizer_comparisons/hw2_run_SGD.py
python src/optimizer_comparisons/run_AdamW.py
~~~

The scripts expect [mnist.pkl.gz](https://raw.githubusercontent.com/mnielsen/neural-networks-and-deep-learning/master/data/mnist.pkl.gz) in data/. The notebook can download it.

Based on PHY359 coursework at U of T. The shared network and loader draw on [Michael Nielsen's code](https://github.com/mnielsen/neural-networks-and-deep-learning).
