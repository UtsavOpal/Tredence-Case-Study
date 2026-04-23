import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os
import time


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 25
BATCH_SIZE = 256
LR = 1e-3
SPARSITY_THRESHOLD = 1e-2
LAMBDAS = [1e-5, 1e-4, 1e-3]


class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))

        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        fan_in = in_features
        bound = 1 / np.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        gates = torch.sigmoid(self.gate_scores)
        return F.linear(x, self.weight * gates, self.bias)

    def get_gates(self):
        with torch.no_grad():
            return torch.sigmoid(self.gate_scores)

    def l1_gate_penalty(self):
        return torch.sigmoid(self.gate_scores).sum()


class SelfPruningNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = PrunableLinear(3072, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.fc2 = PrunableLinear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.fc3 = PrunableLinear(256, 10)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.bn1(self.fc1(x))))
        x = self.dropout(F.relu(self.bn2(self.fc2(x))))
        return self.fc3(x)

    def sparsity_penalty(self):
        return sum(
            m.l1_gate_penalty()
            for m in self.modules()
            if isinstance(m, PrunableLinear)
        )

    def compute_sparsity(self):
        all_gates = torch.cat([
            m.get_gates().flatten()
            for m in self.modules()
            if isinstance(m, PrunableLinear)
        ])
        pruned = (all_gates < SPARSITY_THRESHOLD).float().sum()
        return (pruned / all_gates.numel()).item()

    def get_all_gate_values(self):
        return torch.cat([
            m.get_gates().flatten()
            for m in self.modules()
            if isinstance(m, PrunableLinear)
        ]).cpu().numpy()


def get_loaders():
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_set = datasets.CIFAR10("./data", train=True, download=True, transform=train_transform)
    test_set  = datasets.CIFAR10("./data", train=False, download=True, transform=test_transform)

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, test_loader


def train_epoch(model, loader, optimizer, lam):
    model.train()
    running_loss = correct = total = 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()

        logits = model(imgs)
        cls_loss = F.cross_entropy(logits, labels)
        loss = cls_loss + lam * model.sparsity_penalty()

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        total += imgs.size(0)

    return running_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct = total = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        correct += (model(imgs).argmax(1) == labels).sum().item()
        total += imgs.size(0)
    return 100.0 * correct / total


def run(lam, train_loader, test_loader):
    model = SelfPruningNet().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)

    print(f"\n--- lambda = {lam:.0e} ---")
    t0 = time.time()

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, lam)
        scheduler.step()

        if epoch % 5 == 0 or epoch == 1:
            test_acc = evaluate(model, test_loader)
            sparsity = model.compute_sparsity() * 100
            print(f"  ep {epoch:02d}  loss={train_loss:.4f}  train={train_acc:.1f}%  "
                  f"test={test_acc:.1f}%  sparse={sparsity:.1f}%  [{time.time()-t0:.0f}s]")

    final_acc = evaluate(model, test_loader)
    final_sparsity = model.compute_sparsity() * 100
    print(f"  => test_acc={final_acc:.2f}%  sparsity={final_sparsity:.2f}%")

    return {
        "lambda": lam,
        "test_acc": final_acc,
        "sparsity": final_sparsity,
        "gates": model.get_all_gate_values(),
    }


def plot_results(results):
    os.makedirs("outputs", exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.patch.set_facecolor("#0f0f0f")
    colors = ["#00c9a7", "#ff6b6b", "#ffd93d"]

    for ax, res, color in zip(axes, results, colors):
        ax.hist(res["gates"], bins=100, color=color, alpha=0.85, edgecolor="none")
        ax.set_facecolor("#1c1c1e")
        ax.tick_params(colors="#cccccc", labelsize=8)
        ax.set_xlabel("gate value", color="#aaaaaa", fontsize=9)
        ax.set_ylabel("count", color="#aaaaaa", fontsize=9)
        ax.set_title(
            f"λ = {res['lambda']:.0e}\nacc={res['test_acc']:.1f}%  sparse={res['sparsity']:.1f}%",
            color="white", fontsize=10, pad=10
        )
        for spine in ax.spines.values():
            spine.set_edgecolor("#333333")

    fig.suptitle("Gate Value Distributions", color="white", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("outputs/gate_distribution.png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print("\nPlot saved to outputs/gate_distribution.png")


def main():
    print(f"device: {DEVICE}")
    train_loader, test_loader = get_loaders()

    results = [run(lam, train_loader, test_loader) for lam in LAMBDAS]

    print(f"\n{'lambda':<12} {'test_acc':>12} {'sparsity':>12}")
    print("-" * 38)
    for r in results:
        print(f"{r['lambda']:<12.0e} {r['test_acc']:>11.2f}% {r['sparsity']:>11.2f}%")

    plot_results(results)


if __name__ == "__main__":
    main()