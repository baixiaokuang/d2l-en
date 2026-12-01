"""PyTorch implementations of the three advertising-data lessons for Colab."""

import re


IMPORTS = """from collections import Counter
from io import BytesIO, TextIOWrapper
from urllib.request import urlopen
from zipfile import ZipFile

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)"""

DOWNLOAD = """url = "https://d2l-data.s3-accelerate.amazonaws.com/ctr.zip"
with urlopen(url, timeout=60) as response, ZipFile(BytesIO(response.read())) as archive:
    splits = {}
    for split in ("train", "test"):
        with archive.open(f"ctr/{split}.csv") as member:
            splits[split] = [line.rstrip("\\n").split("\\t") for line in TextIOWrapper(member)]
print(f"{len(splits['train']):,} training and {len(splits['test']):,} test examples")"""

DATASET = """class CTRDataset(TensorDataset):
    def __init__(self, rows, mappings=None, min_threshold=4):
        # Column zero is the target. The remaining columns are categorical fields.
        features = [row[1:] for row in rows]
        if mappings is None:
            mappings = []
            for column in zip(*features):
                counts = Counter(column)
                frequent = sorted(value for value, count in counts.items() if count >= min_threshold)
                mappings.append({value: i for i, value in enumerate(frequent)})
        self.mappings = mappings
        # Reserve one unknown value per field, including for unseen test categories.
        self.field_dims = [len(mapping) + 1 for mapping in mappings]
        offsets = torch.tensor([0, *self.field_dims[:-1]]).cumsum(0)
        indices = [[mapping.get(value, len(mapping)) for mapping, value in zip(mappings, row)]
                   for row in features]
        targets = torch.tensor([float(row[0]) for row in rows], dtype=torch.float32)
        super().__init__(torch.tensor(indices, dtype=torch.long) + offsets, targets)"""

LOADERS = """train_data = CTRDataset(splits["train"])
test_data = CTRDataset(splits["test"], mappings=train_data.mappings)
train_iter = DataLoader(train_data, batch_size=2048, shuffle=True)
test_iter = DataLoader(test_data, batch_size=2048)"""

FM = """class FM(nn.Module):
    def __init__(self, field_dims, num_factors):
        super().__init__()
        self.embedding = nn.Embedding(sum(field_dims), num_factors)
        self.linear = nn.Embedding(sum(field_dims), 1)
        self.bias = nn.Parameter(torch.zeros(()))
        nn.init.xavier_uniform_(self.embedding.weight)
        nn.init.zeros_(self.linear.weight)

    def fm_score(self, features, vectors):
        square_of_sum = vectors.sum(dim=1).square()
        sum_of_squares = vectors.square().sum(dim=1)
        interactions = 0.5 * (square_of_sum - sum_of_squares).sum(dim=1)
        return self.bias + self.linear(features).sum(dim=1).squeeze(-1) + interactions

    def forward(self, features):
        return self.fm_score(features, self.embedding(features))"""

DEEP_FM = """class DeepFM(FM):
    def __init__(self, field_dims, num_factors, mlp_dims, drop_rate=0.1):
        super().__init__(field_dims, num_factors)
        layers = []
        inputs = len(field_dims) * num_factors
        for width in mlp_dims:
            layers.extend([nn.Linear(inputs, width), nn.ReLU(), nn.Dropout(drop_rate)])
            inputs = width
        self.mlp = nn.Sequential(*layers, nn.Linear(inputs, 1))

    def forward(self, features):
        vectors = self.embedding(features)
        deep_score = self.mlp(vectors.flatten(start_dim=1)).squeeze(-1)
        return self.fm_score(features, vectors) + deep_score"""

TRAIN = """device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = MODEL.to(device)
optimizer = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)
loss_fn = nn.BCEWithLogitsLoss()
for epoch in range(1, 31):
    net.train()
    total_loss = 0.0
    for features, targets in train_iter:
        optimizer.zero_grad()
        logits = net(features.to(device))
        loss = loss_fn(logits, targets.to(device))
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(targets)
    if epoch == 1 or epoch % 5 == 0:
        net.eval()
        correct = 0
        with torch.no_grad():
            for features, targets in test_iter:
                predicted = net(features.to(device)).sigmoid() >= 0.5
                correct += (predicted.cpu() == targets.bool()).sum().item()
        print(f"Epoch {epoch:2d}: train loss {total_loss / len(train_data):.3f}, "
              f"test accuracy {correct / len(test_data):.3f}")"""


def port_ctr(source, stem):
    model = "FM(train_data.field_dims, 20)" if stem == "fm" else "DeepFM(train_data.field_dims, 10, [30, 20, 10])"
    train = TRAIN.replace("MODEL", model).replace("LEARNING_RATE", "0.02" if stem == "fm" else "0.01")
    load = "\n\n".join([DOWNLOAD, DATASET, LOADERS])
    variants = {
        "ctr": [IMPORTS, DOWNLOAD, DATASET, 'train_data = CTRDataset(splits["train"])\ntrain_data[0]'],
        "fm": [IMPORTS, FM, load, train],
        "deepfm": [IMPORTS, FM + "\n\n\n" + DEEP_FM, load + "\n\n" + train],
    }
    cells = iter(variants[stem])

    def replace_cell(match):
        return "```{.python .input}\n" + next(cells) + "\n```"

    source, n = re.subn(r"^```\{\.python \.input[^\n]*\}\n.*?^```$", replace_cell,
                        source, flags=re.MULTILINE | re.DOTALL)
    if n != len(variants[stem]):
        raise ValueError(f"Unexpected source cell count in {stem}: {n}")
    source = source.replace("It consists of 34 fields", "It consists of 35 fields")
    source = source.replace("and saves it into the local data folder", "and reads its two splits into memory")
    source = source.replace("We apply a sigmoid function over the final score since we treat the CTR prediction as a classification task.",
                            "The model returns a logit. The binary cross-entropy loss applies the sigmoid during training.")
    source = source.replace("SigmoidBinaryCrossEntropyLoss", "BCEWithLogitsLoss")
    return source.replace(":begin_tab:`mxnet`", ":begin_tab:`pytorch`")
