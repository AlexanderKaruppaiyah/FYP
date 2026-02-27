import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool
import random
from tqdm import tqdm

# =========================
# CONFIG
# =========================

DATASET_PATH = "gnn_dataset.pt"
MODEL_SAVE_PATH = "gnn_model.pt"

EPOCHS = 50
BATCH_SIZE = 8
LR = 1e-3
HIDDEN_DIM = 128
EMBED_DIM = 64

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================
# Load Dataset
# =========================

print("Loading dataset...")
dataset_raw = torch.load(DATASET_PATH,weights_only=False)

# Convert into PyG format
dataset = []

for sample in dataset_raw:
    graph = sample["graph"]
    y = torch.tensor([sample["y_structural"]], dtype=torch.float)
    graph.y = y
    dataset.append(graph)

print(f"Total samples: {len(dataset)}")

# Shuffle & Split
random.shuffle(dataset)

train_size = int(0.8 * len(dataset))
val_size = int(0.1 * len(dataset))

train_dataset = dataset[:train_size]
val_dataset = dataset[train_size:train_size+val_size]
test_dataset = dataset[train_size+val_size:]

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)


# =========================
# GNN Model
# =========================

class GNNModel(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

        self.conv1 = GCNConv(input_dim, HIDDEN_DIM)
        self.conv2 = GCNConv(HIDDEN_DIM, HIDDEN_DIM)

        self.dropout = nn.Dropout(0.3)

        self.embedding_layer = nn.Linear(HIDDEN_DIM, EMBED_DIM)
        self.output_layer = nn.Linear(EMBED_DIM, 1)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)

        x = self.conv2(x, edge_index)
        x = F.relu(x)

        x = global_mean_pool(x, batch)

        embedding = F.relu(self.embedding_layer(x))
        output = torch.sigmoid(self.output_layer(embedding))

        return output.squeeze(), embedding


# =========================
# Initialize Model
# =========================

input_dim = dataset[0].x.shape[1]

model = GNNModel(input_dim).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
criterion = nn.MSELoss()


# =========================
# Training Loop
# =========================

def train_epoch():
    model.train()
    total_loss = 0

    for batch in train_loader:
        batch = batch.to(DEVICE)
        optimizer.zero_grad()

        pred, _ = model(batch)
        loss = criterion(pred, batch.y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)


def eval_epoch(loader):
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(DEVICE)
            pred, _ = model(batch)
            loss = criterion(pred, batch.y)
            total_loss += loss.item()

    return total_loss / len(loader)


# =========================
# Training
# =========================

print("Starting training...")

best_val_loss = float("inf")

for epoch in range(EPOCHS):

    train_loss = train_epoch()
    val_loss = eval_epoch(val_loader)

    print(f"Epoch {epoch+1}/{EPOCHS}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Val Loss: {val_loss:.4f}")
    print("-"*40)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), MODEL_SAVE_PATH)

print("Training complete.")
print("Best Val Loss:", best_val_loss)


# =========================
# Test Evaluation
# =========================

test_loss = eval_epoch(test_loader)
print("Test Loss:", test_loss)