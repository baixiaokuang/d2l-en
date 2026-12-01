"""Named notebook cells for the PyTorch editions of the MovieLens lessons."""

# %% libraries
from io import BytesIO
from urllib.request import urlopen
from zipfile import ZipFile

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)

# %% device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training on {device}")

# %% read_data
def read_data_ml100k():
    url = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
    columns = ["user_id", "item_id", "rating", "timestamp"]
    with urlopen(url, timeout=60) as response, ZipFile(BytesIO(response.read())) as archive:
        with archive.open("ml-100k/u.data") as file:
            data = pd.read_csv(file, sep="\t", names=columns)
    return data, int(data.user_id.max()), int(data.item_id.max())

# %% split_data
def split_data_ml100k(data, split_mode="random", test_ratio=0.1):
    if split_mode == "seq-aware":
        # Use the first event if multiple events tie for the latest timestamp.
        latest = data.groupby("user_id")["timestamp"].idxmax()
        test = data.loc[latest]
        train = data.drop(index=latest).sort_values(
            ["user_id", "timestamp"], kind="stable")
    elif split_mode == "random":
        test = data.sample(frac=test_ratio, random_state=42)
        train = data.drop(index=test.index)
    else:
        raise ValueError(f"Unknown split mode: {split_mode}")
    return train, test

# %% load_data
def load_data_ml100k(frame, num_users, num_items, feedback="explicit"):
    users = torch.tensor(frame.user_id.to_numpy() - 1, dtype=torch.long)
    items = torch.tensor(frame.item_id.to_numpy() - 1, dtype=torch.long)
    if feedback == "explicit":
        scores = torch.tensor(frame.rating.to_numpy(), dtype=torch.float32)
        interactions = torch.zeros(num_items, num_users)
        interactions[items, users] = scores
    elif feedback == "implicit":
        scores = torch.ones(len(frame))
        interactions = {}
        for user, item in zip(users.tolist(), items.tolist()):
            interactions.setdefault(user, []).append(item)
    else:
        raise ValueError(f"Unknown feedback type: {feedback}")
    return users, items, scores, interactions

# %% movielens_stats
data, num_users, num_items = read_data_ml100k()
sparsity = 1 - len(data) / (num_users * num_items)
print(f"{num_users} users, {num_items} items, matrix sparsity {sparsity:.6f}")
print(data.head())

# %% movielens_hist
plt.hist(data.rating, bins=[0.5, 1.5, 2.5, 3.5, 4.5, 5.5], edgecolor="black")
plt.xticks(range(1, 6))
plt.xlabel("Rating")
plt.ylabel("Count")
plt.title("Distribution of Ratings in MovieLens 100K")
plt.show()

# %% movielens_loaders
def split_and_load_ml100k(data, split_mode="seq-aware", feedback="explicit",
                          test_ratio=0.1, batch_size=256):
    num_users, num_items = int(data.user_id.max()), int(data.item_id.max())
    train, test = split_data_ml100k(data, split_mode, test_ratio)
    loaders = []
    for frame, shuffle in [(train, True), (test, False)]:
        users, items, ratings, _ = load_data_ml100k(frame, num_users, num_items, feedback)
        dataset = TensorDataset(users, items, ratings)
        loaders.append(DataLoader(dataset, batch_size=batch_size, shuffle=shuffle))
    return num_users, num_items, *loaders


num_users, num_items, train_iter, test_iter = split_and_load_ml100k(data)
users, items, scores = next(iter(train_iter))
print(f"{len(train_iter.dataset):,} training and {len(test_iter.dataset):,} test ratings")
print("First training batch:", users.shape, items.shape, scores.shape)

# %% autorec
class AutoRec(nn.Module):
    def __init__(self, num_hidden, num_users, dropout=0.05):
        super().__init__()
        self.encoder = nn.Linear(num_users, num_hidden)
        self.decoder = nn.Linear(num_hidden, num_users)
        self.dropout = nn.Dropout(dropout)
        for layer in (self.encoder, self.decoder):
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)

    def forward(self, ratings):
        hidden = self.dropout(self.encoder(ratings).sigmoid())
        predictions = self.decoder(hidden)
        if self.training:
            predictions = predictions * ratings.ne(0)
        return predictions

# %% autorec_evaluator
@torch.no_grad()
def evaluator(net, train_matrix, test_matrix):
    net.eval()
    mask = test_matrix.ne(0)
    predictions = net(train_matrix)
    return (predictions[mask] - test_matrix[mask]).square().mean().sqrt().item()

# %% fit_autorec
ratings, num_users, num_items = read_data_ml100k()
train, test = split_data_ml100k(ratings, split_mode="random")
train_matrix = load_data_ml100k(train, num_users, num_items)[3].to(device)
test_matrix = load_data_ml100k(test, num_users, num_items)[3].to(device)
train_iter = DataLoader(train_matrix, batch_size=256, shuffle=True)

net = AutoRec(500, num_users).to(device)
optimizer = torch.optim.Adam(net.parameters(), lr=0.002, weight_decay=1e-5)
history = []
for epoch in range(1, 26):
    net.train()
    for batch in train_iter:
        optimizer.zero_grad()
        loss = 0.5 * (net(batch) - batch).square().mean()
        loss.backward()
        optimizer.step()
    history.append(evaluator(net, train_matrix, test_matrix))
    if epoch == 1 or epoch % 5 == 0:
        print(f"Epoch {epoch:2d}: test RMSE {history[-1]:.3f}")
plt.plot(range(1, len(history) + 1), history)
plt.xlabel("Epoch")
plt.ylabel("Test RMSE")
plt.show()

# %% ranking_imports
import torch
from torch import nn
from torch.nn import functional as F

# %% bpr
class BPRLoss(nn.Module):
    def forward(self, positive, negative):
        # -log(sigmoid(positive - negative)), computed stably.
        return F.softplus(negative - positive).sum()

# %% hinge
class HingeLossbRec(nn.Module):
    def forward(self, positive, negative, margin=1):
        return (margin - positive + negative).clamp_min(0).sum()


positive = torch.tensor([2.0, 1.0])
negative = torch.tensor([0.0, 1.5])
print("BPR loss:", BPRLoss()(positive, negative).item())
print("Hinge loss:", HingeLossbRec()(positive, negative).item())

# %% rank_libraries
import random
from torch.nn import functional as F
from torch.utils.data import Dataset

random.seed(42)

# %% neumf
class NeuMF(nn.Module):
    def __init__(self, num_factors, num_users, num_items, nums_hiddens):
        super().__init__()
        self.P = nn.Embedding(num_users, num_factors)
        self.Q = nn.Embedding(num_items, num_factors)
        self.U = nn.Embedding(num_users, num_factors)
        self.V = nn.Embedding(num_items, num_factors)
        layers = []
        width = 2 * num_factors
        for hidden in nums_hiddens:
            layers.extend([nn.Linear(width, hidden), nn.ReLU()])
            width = hidden
        self.mlp = nn.Sequential(*layers)
        self.prediction_layer = nn.Linear(num_factors + width, 1, bias=False)

    def forward(self, users, items):
        gmf = self.P(users) * self.Q(items)
        mlp = self.mlp(torch.cat([self.U(users), self.V(items)], dim=-1))
        return self.prediction_layer(torch.cat([gmf, mlp], dim=-1)).squeeze(-1).sigmoid()

    def all_scores(self, users):
        catalog = torch.arange(self.Q.num_embeddings, device=users.device)
        users, items = torch.broadcast_tensors(users[:, None], catalog[None, :])
        return self(users, items)

# %% negative_items
def negative_items(seen, num_items):
    catalog = set(range(num_items))
    return {u: tuple(sorted(catalog.difference(items))) for u, items in seen.items()}

# %% pr_dataset
class PRDataset(Dataset):
    def __init__(self, users, items, seen, num_items):
        self.users = users.tolist()
        self.items = items.tolist()
        self.negatives = negative_items(seen, num_items)

    def __len__(self):
        return len(self.users)

    def __getitem__(self, index):
        user = self.users[index]
        return user, self.items[index], random.choice(self.negatives[user])

# %% metrics
def hit_and_auc(scores, seen, targets, k=50):
    """Compute one hit and AUC per user after excluding their training items."""
    columns = torch.arange(scores.shape[1], device=scores.device)
    positives = scores.gather(1, targets[:, None])
    negatives = ~seen & (columns != targets[:, None])
    higher = ((scores > positives) & negatives).sum(dim=1)
    tied = (scores == positives) & negatives
    # Break ties by catalog ID for top-k, and give half credit for ties in AUC.
    rank = 1 + higher + (tied & (columns < targets[:, None])).sum(dim=1)
    auc = 1 - (higher + 0.5 * tied.sum(dim=1)) / negatives.sum(dim=1)
    return (rank <= k).float(), auc

# %% eval_rank
@torch.no_grad()
def evaluate_ranking(net, seen, targets, sequences=None):
    net.eval()
    hit_rates, aucs = [], []
    for users in torch.arange(len(targets), device=device).split(32):
        if sequences is None:
            scores = net.all_scores(users)
        else:
            scores = net.all_scores(users, sequences[users])
        hits, auc = hit_and_auc(scores, seen[users], targets[users])
        hit_rates.append(hits)
        aucs.append(auc)
    return torch.cat(hit_rates).mean().item(), torch.cat(aucs).mean().item()

# %% train_rank
def train_ranking(net, train_iter, optimizer, num_epochs, seen, targets, sequences=None):
    loss_fn = BPRLoss()
    history = []
    for epoch in range(1, num_epochs + 1):
        net.train()
        for batch in train_iter:
            *inputs, positive, negative = [value.to(device) for value in batch]
            optimizer.zero_grad()
            loss = loss_fn(net(*inputs, positive), net(*inputs, negative)) / len(positive)
            loss.backward()
            optimizer.step()
        hit, auc = evaluate_ranking(net, seen, targets, sequences)
        history.append((hit, auc))
        print(f"Epoch {epoch:2d}: Hit@50 {hit:.3f}, AUC {auc:.3f}")
    plt.plot(range(1, num_epochs + 1), history, label=["Hit@50", "AUC"])
    plt.xlabel("Epoch")
    plt.legend()
    plt.show()

# %% ranking_data
ratings, num_users, num_items = read_data_ml100k()
train, test = split_data_ml100k(ratings, split_mode="seq-aware")
users, items, _, candidates = load_data_ml100k(train, num_users, num_items, "implicit")
seen = torch.zeros(num_users, num_items, dtype=torch.bool)
seen[users, items] = True
seen = seen.to(device)
targets = torch.tensor(test.sort_values("user_id").item_id.to_numpy() - 1,
                       dtype=torch.long, device=device)

# %% pr_loader
dataset = PRDataset(users, items, candidates, num_items)
train_iter = DataLoader(dataset, batch_size=1024, shuffle=True)

# %% init_neumf
net = NeuMF(10, num_users, num_items, nums_hiddens=[10, 10, 10]).to(device)
# Scale the initial weights to each layer so the pairwise scores can separate.
for module in net.modules():
    if isinstance(module, (nn.Embedding, nn.Linear)):
        nn.init.xavier_uniform_(module.weight)
    if isinstance(module, nn.Linear) and module.bias is not None:
        nn.init.zeros_(module.bias)

# %% fit_neumf
optimizer = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=1e-5)
train_ranking(net, train_iter, optimizer, 10, seen, targets)

# %% caser
class Caser(nn.Module):
    def __init__(self, num_factors, num_users, num_items, L=5, d=16,
                 d_prime=4, drop_ratio=0.05):
        super().__init__()
        if not (d or d_prime):
            raise ValueError("Enable at least one convolutional branch")
        self.P = nn.Embedding(num_users, num_factors)
        self.Q = nn.Embedding(num_items, num_factors)
        self.conv_v = nn.Conv2d(1, d_prime, (L, 1)) if d_prime else None
        self.conv_h = nn.ModuleList(
            nn.Conv2d(1, d, (h, num_factors)) for h in range(1, L + 1) if d)
        self.fc = nn.Linear(d_prime * num_factors + d * L, num_factors)
        self.dropout = nn.Dropout(drop_ratio)
        self.item_weights = nn.Embedding(num_items, 2 * num_factors)
        self.item_bias = nn.Embedding(num_items, 1)

    def encode(self, users, sequences):
        embedded = self.Q(sequences).unsqueeze(1)
        features = []
        if self.conv_v is not None:
            features.append(self.conv_v(embedded).flatten(1))
        for conv in self.conv_h:
            features.append(conv(embedded).relu().amax(dim=(2, 3)))
        short_term = self.fc(self.dropout(torch.cat(features, dim=1))).relu()
        return torch.cat([short_term, self.P(users)], dim=1)

    def forward(self, users, sequences, items):
        features = self.encode(users, sequences)
        return (features * self.item_weights(items)).sum(1) + self.item_bias(items).squeeze(1)

    def all_scores(self, users, sequences):
        return self.encode(users, sequences) @ self.item_weights.weight.T + self.item_bias.weight.T

# %% seq_dataset
class SeqDataset(Dataset):
    def __init__(self, histories, length, num_users, num_items):
        self.examples = []
        self.negatives = negative_items(histories, num_items)
        self.test_sequences = torch.empty(num_users, length, dtype=torch.long)
        for user, items in histories.items():
            if len(items) < length:
                raise ValueError(f"User {user} has fewer than {length} training interactions")
            sequence = torch.tensor(items)
            self.test_sequences[user] = sequence[-length:]
            for target in range(length, len(items)):
                self.examples.append((user, sequence[target-length:target], items[target]))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        user, history, target = self.examples[index]
        return user, history, target, random.choice(self.negatives[user])

# %% seq_loader
L = 5
dataset = SeqDataset(candidates, L, num_users, num_items)
train_iter = DataLoader(dataset, batch_size=4096, shuffle=True)
test_sequences = dataset.test_sequences.to(device)
print("User, history, positive item, negative item:", dataset[0])

# %% fit_caser
net = Caser(10, num_users, num_items, L).to(device)
for parameter in net.parameters():
    nn.init.normal_(parameter, std=0.01)
optimizer = torch.optim.Adam(net.parameters(), lr=0.04, weight_decay=1e-5)
train_ranking(net, train_iter, optimizer, 8, seen, targets, test_sequences)
