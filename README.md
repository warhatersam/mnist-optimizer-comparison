# MNIST optimizer comparison

I compared full-batch GD, mini-batch SGD, SGD with Polyak momentum, AdamW, and Muon (with AdamW on biases) on the same width-128 fully connected classifier. The plots track training and test cross-entropy over 1,000 updates.

AdamW gave the lowest loss among the settings I tried. This implementation omits AdamW's moment bias correction; the Muon bias update also lacks an epsilon safeguard.

Open `optimizers.ipynb` for the experiments, saved plots and hyperparameters. Individual runners are in `src/optimizer_comparisons/`.

```sh
pip install -r requirements.txt
python src/optimizer_comparisons/hw2_run_SGD.py
python src/optimizer_comparisons/run_AdamW.py
```

The scripts expect [mnist.pkl.gz](https://raw.githubusercontent.com/mnielsen/neural-networks-and-deep-learning/master/data/mnist.pkl.gz) in `data/`. The notebook downloads it if needed.

Based on PHY359 coursework at U of T; shared network and loader adapted from [Michael Nielsen's code](https://github.com/mnielsen/neural-networks-and-deep-learning).
