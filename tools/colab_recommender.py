"""Embed the standalone PyTorch cells for the MovieLens and ranking lessons."""

import re
from pathlib import Path


# Each entry pairs an original code cell's first line with its replacement cells.
_PAGES = {
    "movielens": {
        "from d2l import mxnet": ["libraries"],
        "d2l.DATA_HUB": ["read_data"],
        "data, num_users": ["movielens_stats"],
        "d2l.plt.hist": ["movielens_hist"],
        "def split_data_ml100k": ["split_data"],
        "def load_data_ml100k": ["load_data"],
        "def split_and_load_ml100k": ["movielens_loaders"],
    },
    "autorec": {
        "from d2l import mxnet": ["libraries device"],
        "class AutoRec(": ["autorec"],
        "def evaluator(": ["autorec_evaluator"],
        "devices =": ["read_data split_data load_data", "fit_autorec"],
    },
    "ranking": {
        "from mxnet import": ["ranking_imports"],
        "class BPRLoss(": ["bpr"],
        "class HingeLossbRec(": ["hinge"],
    },
    "neumf": {
        "from d2l import mxnet": ["libraries rank_libraries device"],
        "class NeuMF(": ["neumf"],
        "class PRDataset(": ["negative_items pr_dataset"],
        "def hit_and_auc(": ["metrics"],
        "def evaluate_ranking(": ["eval_rank"],
        "def train_ranking(": ["bpr train_rank"],
        "batch_size =": ["read_data split_data load_data", "ranking_data pr_loader"],
        "devices =": ["init_neumf"],
        "lr, num_epochs": ["fit_neumf"],
    },
    "seqrec": {
        "from d2l import mxnet": ["libraries rank_libraries device"],
        "class Caser(": ["caser"],
        "class SeqDataset(": ["negative_items seq_dataset"],
        "TARGET_NUM": ["read_data split_data load_data", "ranking_data seq_loader"],
        "devices =": ["metrics eval_rank", "bpr train_rank", "fit_caser"],
    },
}

_PROSE = {
    "movielens": [
        ("http://files.grouplens.org", "https://files.grouplens.org"),
        ("Note that the `last_batch` of `DataLoader` for training data is set to "
         "the `rollover` mode (The remaining samples are rolled over to the next "
         "epoch.) and orders are shuffled.",
         "The training loader shuffles the ratings each epoch and includes the "
         "final partial batch."),
    ],
    "autorec": [
        ("We can clearly see that the test RMSE is lower than the matrix "
         "factorization model, confirming the effectiveness of neural networks "
         "in the rating prediction task.",
         "This example uses a random 90/10 split, as in the source lesson. "
         "To compare its RMSE with matrix factorization, evaluate both models "
         "on the same split."),
        ("Experiments on the MovieLens 100K dataset show that AutoRec achieves "
         "superior performance than matrix factorization.",
         "Held-out ratings provide a way to evaluate the reconstructions "
         "on MovieLens 100K."),
    ],
    "ranking": [
        ("We will implement the base class  `mxnet.gluon.loss.Loss` and override "
         "the `forward` method to construct the Bayesian personalized ranking "
         "loss. We begin by importing the Loss class and the np module.",
         "We implement the Bayesian personalized ranking loss as a PyTorch "
         "module and define its computation in `forward`."),
        ("The Hinge loss for ranking has different form to the "
         "[hinge loss](https://mxnet.incubator.apache.org/api/python/gluon/loss.html"
         "#mxnet.gluon.loss.HingeLoss) provided within the gluon library that is "
         "often used in classifiers such as SVMs.",
         "The ranking hinge loss uses pairs of scores to enforce a margin."),
    ],
    "seqrec": [
        ("the last element is the item this user liked after the five items.",
         "the third element is the next observed item, and the fourth is a "
         "sampled unobserved item."),
        ("We use the same setting as NeuMF, including learning rate, optimizer, "
         "and $k$, in the last section so that the results are comparable.",
         "We use Adam, ten latent factors, and the same ranking metrics as NeuMF."),
    ],
}


def port_recommender(source: str, stem: str) -> str:
    """Replace the MXNet inputs, keeping the original equations, figures and exercises."""
    template = Path(__file__).with_name("colab_recsys_cells.py").read_text()
    sections = re.split(r"^# %% (\w+)\n", template, flags=re.MULTILINE)
    snippets = dict(zip(sections[1::2], sections[2::2]))
    missing = _PAGES[stem].copy()

    def replace_cell(match):
        first_line = next(line for line in match[1].splitlines()
                          if line.strip() and not line.startswith("#"))
        for original, replacements in list(missing.items()):
            if first_line.startswith(original):
                del missing[original]
                blocks = []
                for names in replacements:
                    content = "\n\n\n".join(snippets[name].strip() for name in names.split())
                    blocks.append("```{.python .input}\n" + content + "\n```")
                return "\n\n".join(blocks)
        raise ValueError(f"Unrecognized {stem} code cell: {first_line}")

    pattern = r"^```\{\.python \.input[^\n]*\}\n(.*?)\n```$"
    source = re.sub(pattern, replace_cell, source, flags=re.MULTILINE | re.DOTALL)
    if missing:
        raise ValueError(f"Missing {stem} code cells: {', '.join(missing)}")
    for old, new in _PROSE.get(stem, []):
        source = source.replace(old, new)
    return source.replace(":begin_tab:`mxnet`", ":begin_tab:`pytorch`")
