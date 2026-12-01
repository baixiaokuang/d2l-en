"""PyTorch code cells for the otherwise MXNet-only Matrix Factorization lesson."""

import re


_IMPORTS = """\
from io import BytesIO
from urllib.request import urlopen
from zipfile import ZipFile

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training on {device}")
"""

_MODEL = """\
class MF(nn.Module):
    def __init__(self, num_factors, num_users, num_items):
        super().__init__()
        self.P = nn.Embedding(num_users, num_factors)
        self.Q = nn.Embedding(num_items, num_factors)
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)
        for parameter in self.parameters():
            nn.init.normal_(parameter, std=0.01)

    def forward(self, user_id, item_id):
        interaction = (self.P(user_id) * self.Q(item_id)).sum(dim=-1)
        return (interaction + self.user_bias(user_id).squeeze(-1)
                + self.item_bias(item_id).squeeze(-1))
"""

_EVALUATOR = """\
@torch.no_grad()
def evaluator(net, test_iter, device):
    net.eval()
    squared_error = torch.zeros((), device=device)
    count = 0
    for users, items, ratings in test_iter:
        predicted = net(users.to(device), items.to(device))
        squared_error += (predicted - ratings.to(device)).square().sum()
        count += ratings.numel()
    return (squared_error / count).sqrt().item()
"""

_TRAIN = """\
def train_recsys_rating(net, train_iter, test_iter, optimizer, num_epochs, device):
    train_losses, test_rmses = [], []
    for epoch in range(1, num_epochs + 1):
        net.train()
        total_loss = torch.zeros((), device=device)
        for users, items, ratings in train_iter:
            optimizer.zero_grad()
            predicted = net(users.to(device), items.to(device))
            # The source lesson uses half the mean squared error as its L2 loss.
            loss = 0.5 * (predicted - ratings.to(device)).square().mean()
            loss.backward()
            optimizer.step()
            total_loss += loss.detach() * ratings.numel()
        train_losses.append(total_loss.item() / len(train_iter.dataset))
        test_rmses.append(evaluator(net, test_iter, device))
        if epoch == 1 or epoch % 5 == 0 or epoch == num_epochs:
            print(f"Epoch {epoch:2d}: train loss {train_losses[-1]:.3f}, "
                  f"test RMSE {test_rmses[-1]:.3f}")
    return train_losses, test_rmses
"""

_DATA = """\
url = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
columns = ["user_id", "item_id", "rating", "timestamp"]
with urlopen(url, timeout=60) as response, ZipFile(BytesIO(response.read())) as archive:
    with archive.open("ml-100k/u.data") as ratings_file:
        ratings = pd.read_csv(ratings_file, sep="\\t", names=columns)

num_users = int(ratings.user_id.max())
num_items = int(ratings.item_id.max())
# Hold out each user's most recent interaction, as in the preceding lesson.
latest = ratings.groupby("user_id")["timestamp"].idxmax()
test_data = ratings.loc[latest]
train_data = ratings.drop(index=latest)

def rating_loader(frame, batch_size, shuffle=False):
    # MovieLens IDs start at 1. Embedding tables start at 0.
    users = torch.tensor(frame.user_id.to_numpy() - 1, dtype=torch.long)
    items = torch.tensor(frame.item_id.to_numpy() - 1, dtype=torch.long)
    scores = torch.tensor(frame.rating.to_numpy(), dtype=torch.float32)
    return DataLoader(TensorDataset(users, items, scores), batch_size=batch_size,
                      shuffle=shuffle)

train_iter = rating_loader(train_data, batch_size=512, shuffle=True)
test_iter = rating_loader(test_data, batch_size=512)
print(f"{num_users} users, {num_items} items, {len(train_data):,} training "
      f"ratings and {len(test_data):,} held-out ratings")
"""

_FIT = """\
num_factors, num_epochs = 30, 20
net = MF(num_factors, num_users, num_items).to(device)
optimizer = torch.optim.Adam(net.parameters(), lr=0.002, weight_decay=1e-5)
train_losses, test_rmses = train_recsys_rating(
    net, train_iter, test_iter, optimizer, num_epochs, device)

epochs = range(1, num_epochs + 1)
plt.plot(epochs, train_losses, label="Train loss")
plt.plot(epochs, test_rmses, label="Test RMSE")
plt.xlabel("Epoch")
plt.legend()
plt.show()
"""

_PREDICT = """\
user_id, item_id = 20, 30  # Original MovieLens IDs
with torch.no_grad():
    prediction = net(torch.tensor([user_id - 1], device=device),
                     torch.tensor([item_id - 1], device=device))
print(f"User {user_id}, item {item_id}: predicted rating {prediction.item():.2f}")
"""


def port_matrix_factorization(source: str) -> str:
    """Keep the source lesson and substitute its six MXNet implementations."""
    def code_cell(code):
        return "```{.python .input}\n" + code.rstrip() + "\n```"

    cells = {
        "from d2l import mxnet": code_cell(_IMPORTS),
        "class MF(": code_cell(_MODEL),
        "def evaluator(": code_cell(_EVALUATOR),
        "def train_recsys_rating(": code_cell(_TRAIN),
        "devices = d2l.try_all_gpus()": (
            "Download the MovieLens 100K ratings from GroupLens. The sequence-aware "
            "split reserves one rating per user for testing.\n\n"
            + code_cell(_DATA) + "\n\nTrain the model and plot both metrics.\n\n"
            + code_cell(_FIT)
        ),
        "scores = net(": code_cell(_PREDICT),
    }
    pattern = r"^```\{\.python \.input[^\n]*\}\n(.*?)\n```$"

    def replace_cell(match):
        first_line = next(line for line in match[1].splitlines()
                          if line.strip() and not line.startswith("#"))
        for original in tuple(cells):
            if first_line.startswith(original):
                return cells.pop(original)
        raise ValueError(f"Unrecognized Matrix Factorization cell: {first_line}")

    source = re.sub(pattern, replace_cell, source, flags=re.MULTILINE | re.DOTALL)
    if cells:
        raise ValueError(f"Missing Matrix Factorization cells: {', '.join(cells)}")
    source = source.replace("`input_dim`", "`num_embeddings`")
    source = source.replace("`output_dim`", "`embedding_dim`")
    source = source.replace("We can use the RMSE function provided by `mx.metric`.",
                            "We sum the squared errors across the held-out ratings "
                            "and take the square root of their mean.")
    return source.replace(":begin_tab:`mxnet`", ":begin_tab:`pytorch`")
