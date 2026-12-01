"""Prepare converted D2L lessons for a fresh Colab runtime."""

import re
from pathlib import Path
from textwrap import indent


# The image files at this revision match the chapter sources.
ASSET_BASE = (
    "https://raw.githubusercontent.com/baixiaokuang/d2l-en/"
    "23d7a5aecceee57d1292c56e90cce307f183bb0a/img/"
)

FASHION_MIRROR = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"
SNLI_ARCHIVE = "https://archive.nyu.edu/bitstream/2451/41728/2/snli_1.0.zip"
WIKI_TRAIN = (
    "https://raw.githubusercontent.com/pytorch/examples/"
    "acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/data/wikitext-2/train.txt"
)

RESOURCE_NOTES = {
    "auto-parallelism": "The concurrent timing experiments require two CUDA GPUs simultaneously.",
    "multiple-gpus": "Run the two-device examples on a runtime with two CUDA GPUs. A single GPU can run the one-device training example.",
    "multiple-gpus-concise": "The second training run uses two CUDA GPUs. Use a multi-GPU runtime to compare it with the single-GPU run.",
    "use-gpu": "Select a GPU runtime for the device examples. The transfer to a second device uses the CPU when only one GPU is available. Check the printed tensor devices.",
    "async-computation": "Select a GPU runtime to measure asynchronous CUDA execution.",
    "kaggle-dog": "The default demo downloads a small dataset. To run the full competition, obtain the Dog Breed Identification data from Kaggle and place it in the directory described below.",
    "kaggle-cifar10": "The default demo downloads a small dataset. To run the full competition, obtain CIFAR-10 competition data from Kaggle and use the directory layout described below.",
}

GYM_SETUP = """\
import gymnasium as gym

env = gym.make('FrozenLake-v1', is_slippery=False)
env.reset(seed=seed)
env.action_space.seed(seed)
env_info = {
    'env': env, 'desc': env.unwrapped.desc,
    'num_states': env.observation_space.n, 'num_actions': env.action_space.n,
    'trans_prob_idx': 0, 'nextstate_idx': 1, 'reward_idx': 2, 'done_idx': 3,
    'mdp': {(s, a): outcomes for s, actions in env.unwrapped.P.items()
            for a, outcomes in actions.items()},
}"""

WIKI_DATA = f"""\
from pathlib import Path
from urllib.request import urlretrieve

# The PyTorch word-language-model example mirrors the tokenized WikiText-2 split.
wiki_dir = Path("../data/wikitext-2")
wiki_dir.mkdir(parents=True, exist_ok=True)
if not (wiki_dir / "wiki.train.tokens").exists():
    urlretrieve("{WIKI_TRAIN}", wiki_dir / "wiki.train.tokens")"""

WIKI_LOADER = """\
paragraphs = d2l._read_wiki(wiki_dir)
train_set = d2l._WikiTextDataset(paragraphs, max_len)
train_iter = torch.utils.data.DataLoader(train_set, batch_size, shuffle=True)
vocab = train_set.vocab"""


def _adapt_lesson(stem, src):
    # d2l 1.0.3 returns an empty list on a CPU runtime. Training helpers
    # index devices[0] even when all batches and parameters live on the CPU.
    src = src.replace("d2l.try_all_gpus()", "(d2l.try_all_gpus() or [d2l.cpu()])")
    if stem in {"random-variables", "distributions"}:
        src = re.sub(r",\s*use_line_collection=(?:True|False)", "", src)
    elif stem == "use-gpu":
        src = src.replace("return [gpu(i) for i in range(num_gpus())]",
                          "return [gpu(i) for i in range(num_gpus())] or [cpu()]")
        src = src.replace(".cuda(1)", ".to(try_gpu(1))")
    elif stem == "async-computation":
        src = src.replace("    torch.cuda.synchronize(device)",
                          "    if device.type == 'cuda':\n        torch.cuda.synchronize(device)")
    elif stem in {"multiple-gpus", "multiple-gpus-concise"}:
        call = re.match(r"train\((?:net, )?num_gpus=(\d+)", src)
        needed = int(call[1]) if call else 2 if "nn.parallel.scatter(data, devices)" in src else 0
        if needed:
            src = _with_gpus(src, needed)
    elif stem == "auto-parallelism":
        if "x_gpu1 = torch.rand" in src:
            src = src.replace("x_gpu1 = torch.rand(size=(4000, 4000), device=devices[0])",
                              "if torch.cuda.device_count() >= 1:\n"
                              "    x_gpu1 = torch.rand(size=(4000, 4000), device=devices[0])")
            src = src.replace("x_gpu2 = torch.rand(size=(4000, 4000), device=devices[1])",
                              "if torch.cuda.device_count() >= 2:\n"
                              "    x_gpu2 = torch.rand(size=(4000, 4000), device=devices[1])")
        elif "x_gpu2" in src:
            src = _with_gpus(src, 2)
        elif "x_gpu1" in src:
            src = _with_gpus(src, 1)
    elif stem in {"qlearning", "value-iter"}:
        src = src.replace("env_info = d2l.make_env('FrozenLake-v1', seed=seed)", GYM_SETUP)
        src = src.replace("state, done = env.reset(), False", "state, _ = env.reset()\n        done = False")
        src = src.replace("next_state, reward, done, _ = env.step(action)",
                          "next_state, reward, terminated, truncated, _ = env.step(action)\n"
                          "            done = terminated or truncated")
    elif stem == "utils" and "def frozen_lake(" in src:
        # The appendix shows the definitions that the two RL lessons use directly.
        src = src.replace("import gym\n", "import gymnasium as gym\n").replace(
            "env.seed(seed)\n    env.action_space.np_random.seed(seed)", "env.reset(seed=seed)"
        ).replace("env.desc", "env.unwrapped.desc").replace(
            "env.nS", "env.observation_space.n"
        ).replace("env.nA", "env.action_space.n").replace("env.P.items()", "env.unwrapped.P.items()")
    elif stem == "bert-dataset":
        src = re.sub(r"^d2l.DATA_HUB\['wikitext-2'\] = \(.*?\)\s*\n", "", src, flags=re.M | re.S)
        src = src.replace("d2l.download_extract('wikitext-2', 'wikitext-2')", "wiki_dir")
        src = src.replace("num_workers = d2l.get_dataloader_workers()",
                          "num_workers = 0  # The in-memory dataset is defined in this notebook.")
    elif stem == "bert-pretraining":
        src = src.replace("train_iter, vocab = d2l.load_data_wiki(batch_size, max_len)", WIKI_LOADER)
    elif stem == "word-embedding-dataset":
        src = src.replace("num_workers = d2l.get_dataloader_workers()",
                          "num_workers = 0  # PTBDataset is local to this function.")
    elif stem == "word2vec-pretraining" and "d2l.load_data_ptb(" in src:
        src = src.replace("data_iter, vocab = d2l.load_data_ptb(",
                          "# The book helper builds a function-local, in-memory dataset.\n"
                          "d2l.get_dataloader_workers = lambda: 0\n"
                          "data_iter, vocab = d2l.load_data_ptb(")
    elif stem == "natural-language-inference-and-dataset":
        src = src.replace("https://nlp.stanford.edu/projects/snli/snli_1.0.zip", SNLI_ARCHIVE)
        src = src.replace("num_workers = d2l.get_dataloader_workers()",
                          "num_workers = 0  # SNLIDataset is defined in this notebook.")
    elif stem == "natural-language-inference-bert":
        src = src.replace("import multiprocessing\n", "")
        src = src.replace("pool = multiprocessing.Pool(4)  # Use 4 worker processes\n"
                          "        out = pool.map(self._mp_worker, all_premise_hypothesis_tokens)",
                          "out = [self._mp_worker(pair) for pair in all_premise_hypothesis_tokens]")
        src = src.replace("512, 128, d2l.get_dataloader_workers()",
                          "512, 128, 0  # SNLIBERTDataset is defined in this notebook.")
    elif stem == "kaggle-house-price":
        src = src.replace("features.dtypes[features.dtypes!='object'].index",
                          'features.select_dtypes(include="number").columns')
        src = src.replace("get_dummies(features, dummy_na=True)", "get_dummies(features, dummy_na=True, dtype=float)")
    elif stem in {"rs-async", "sh-async"}:
        # Each Syne Tune worker imports its own copy of torchvision in a child process.
        src = re.sub(r"^( +)from syne_tune import Reporter", (
            r"\1from torchvision.datasets import FashionMNIST\n"
            rf'\1FashionMNIST.mirrors = ["{FASHION_MIRROR}"]\n\1from syne_tune import Reporter'
        ), src, flags=re.M)
        src = src.replace("n_workers = 2  # Needs to be <= the number of available GPUs",
                          "import torch\nn_workers = max(1, min(2, torch.cuda.device_count()))")
    return src


def _with_gpus(src, count):
    return (f"if torch.cuda.device_count() >= {count}:\n" + indent(src, "    ") +
            f'\nelse:\n    print("This example requires {count} CUDA GPU(s).")')


def prepare_runtime(path: Path, cells: list[dict]) -> list[dict]:
    """Return independent notebook cells with setup inserted before the first code cell."""
    stem = Path(path).stem
    result = []
    for original in cells:
        src = original["source"]
        if isinstance(src, list):
            src = "".join(src)
        if original["cell_type"] == "code":
            src = _adapt_lesson(stem, src)
        if src.strip():
            result.append({**original, "source": src})

    code = "\n".join(cell["source"] for cell in result if cell["cell_type"] == "code")
    if not code:
        return result

    setup = []
    if re.search(r"^\s*(?:from d2l\b|import d2l\b)", code, re.M):
        # The wheel's d2l/torch.py is byte-identical to this checkout. Colab supplies
        # the scientific stack required by d2l, including torch and torchvision.
        setup.append("# Install the book helpers alongside Colab's existing scientific packages.\n"
                     "%pip -q install --no-deps d2l==1.0.3")
        if any(word in code for word in ("d2l.download", "DATA_HUB", "DATA_URL", "d2l.TimeMachine",
                                         "d2l.MTFraEng", "d2l.load_data_", "d2l.TokenEmbedding",
                                         "d2l.PTBDataset", "d2l.get_data_ch11")):
            setup.append("from d2l import torch as d2l\n\n"
                         "d2l.DATA_URL = d2l.DATA_URL.replace('http://', 'https://')\n"
                         "d2l.DATA_HUB.update({name: (url.replace('http://', 'https://'), digest)\n"
                         "                     for name, (url, digest) in d2l.DATA_HUB.items()})")

    if any(word in code for word in ("FashionMNIST", "load_data_fashion_mnist", "hpo_objective_lenet")):
        setup.append("from torchvision.datasets import FashionMNIST\n\n"
                     f'FashionMNIST.mirrors = ["{FASHION_MIRROR}"]')
    if "import gpytorch" in code:
        setup.append("%pip -q install gpytorch")
    if "from syne_tune" in code:
        setup.append('%pip -q install "syne-tune[gpsearchers]==0.3.2"')
    if "import gymnasium" in code:
        setup.append('%pip -q install "gymnasium>=1,<2"')
    if stem in {"bert-dataset", "bert-pretraining"}:
        setup.append(WIKI_DATA)
    if stem in {"natural-language-inference-attention", "natural-language-inference-bert"}:
        setup.append("# The authors' NYU archive has the same checksum as the Stanford ZIP.\n"
                     f"d2l.DATA_HUB['SNLI'] = ('{SNLI_ARCHIVE}', d2l.DATA_HUB['SNLI'][1])")

    images = sorted(set(re.findall(r"""["']\.\./img/([\w.-]+)["']""", code)))
    if images:
        setup.append("from pathlib import Path\nfrom urllib.request import urlretrieve\n\n"
                     "image_dir = Path('../img')\nimage_dir.mkdir(parents=True, exist_ok=True)\n"
                     f"for name in {images!r}:\n"
                     "    if not (image_dir / name).exists():\n"
                     f'        urlretrieve("{ASSET_BASE}" + name, image_dir / name)')

    idx = next(i for i, cell in enumerate(result) if cell["cell_type"] == "code")
    new = []
    if stem in RESOURCE_NOTES:
        new.append({"cell_type": "markdown", "source": "**Colab runtime.** " + RESOURCE_NOTES[stem]})
    if setup:
        new.append({"cell_type": "code", "source": "\n\n".join(setup)})
    return result[:idx] + new + result[idx:]
