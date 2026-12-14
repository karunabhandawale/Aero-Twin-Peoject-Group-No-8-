"""

 AeroTwin - Week 1 | PROFESSIONAL PINN - Heat Equation
 Project: Physics-Informed Neural Networks (PINNs)
 Module: Mathematical Modeling - 2D Transient Heat Conduction
 Author: AeroTwin Team | Infotact Solutions
 Version: 1.0.0 - Week 1 Professional Build

 PDE: ∂T/∂t = α * ( ∂²T/∂x² + ∂²T/∂y² )
 Domain: x ∈ [0,1], y ∈ [0,1], t ∈ [0,1]
 IC: T(x,y,0) = sin(πx) * sin(πy)
 BC: T = 0 on all boundaries (Dirichlet)
 Analytical: T = sin(πx)*sin(πy)*exp(-2π²αt)

"""

import os
import time
import math
import json
from dataclasses import dataclass, asdict
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ===============================================================
# 1. CONFIG - Sagla setting ekach jagi
# ===============================================================
@dataclass
class Config:
    ALPHA: float = 0.1          # Thermal Diffusivity - Steel
    Lx: float = 1.0
    Ly: float = 1.0
    T_MAX: float = 1.0

    INPUT_DIM: int = 3          # x, y, t
    HIDDEN_DIM: int = 128
    NUM_LAYERS: int = 4
    OUTPUT_DIM: int = 1         # Temperature T

    EPOCHS: int = 3000
    BATCH_SIZE: int = 4096
    LR: float = 0.001
    WEIGHT_DECAY: float = 1e-5
    SCHEDULER_PATIENCE: int = 500
    SEED: int = 42

    SAVE_DIR: str = "outputs/week1"
    CHECKPOINT: str = "heat_pinn_week1.pt"
    PLOT_NAME: str = "week1_heatmap.png"

CFG = Config()
os.makedirs(CFG.SAVE_DIR, exist_ok=True)

torch.manual_seed(CFG.SEED)
np.random.seed(CFG.SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===============================================================
# 2. ANALYTICAL SOLUTION - Khara Answer
# ===============================================================
class AnalyticalSolution:
    @staticmethod
    def solve(x, y, t, alpha=CFG.ALPHA):
        return np.sin(np.pi * x) * np.sin(np.pi * y) * np.exp(-2 * np.pi**2 * alpha * t)

# ===============================================================
# 3. DATASET GENERATOR
# ===============================================================
class HeatDataset:
    @staticmethod
    def generate(n_samples, t_max=CFG.T_MAX):
        x = np.random.rand(n_samples, 1).astype(np.float32)
        y = np.random.rand(n_samples, 1).astype(np.float32)
        t = np.random.rand(n_samples, 1).astype(np.float32) * t_max
        T = AnalyticalSolution.solve(x, y, t)
        return x, y, t, T.astype(np.float32)

    @staticmethod
    def generate_grid(nx=50, ny=50, t_fixed=0.5):
        xs = np.linspace(0, 1, nx)
        ys = np.linspace(0, 1, ny)
        X, Y = np.meshgrid(xs, ys)
        T = AnalyticalSolution.solve(X, Y, t_fixed)
        return X, Y, T

# ===============================================================
# 4. NEURAL NETWORK - PROFESSIONAL
# ===============================================================
class HeatPINN(nn.Module):
    def __init__(self, cfg: Config = CFG):
        super().__init__()
        self.cfg = cfg
        layers = []
        in_dim = cfg.INPUT_DIM
        for _ in range(cfg.NUM_LAYERS):
            layers.append(nn.Linear(in_dim, cfg.HIDDEN_DIM))
            layers.append(nn.Tanh())
            in_dim = cfg.HIDDEN_DIM
        layers.append(nn.Linear(in_dim, cfg.OUTPUT_DIM))
        self.network = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, y, t):
        inp = torch.cat([x, y, t], dim=1)
        return self.network(inp)

    def predict(self, x, y, t):
        self.eval()
        with torch.no_grad():
            return self.forward(x, y, t)

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

# ===============================================================
# 5. TRAINER
# ===============================================================
class Trainer:
    def __init__(self, model, cfg: Config = CFG):
        self.model = model.to(DEVICE)
        self.cfg = cfg
        self.optimizer = torch.optim.Adam(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, patience=cfg.SCHEDULER_PATIENCE, factor=0.5)
        self.loss_fn = nn.MSELoss()
        self.history = {"epoch": [], "train_loss": [], "val_loss": [], "lr": []}
        self.best_loss = float("inf")
        self.start_time = time.time()

    def _to_tensor(self, arr):
        return torch.tensor(arr, dtype=torch.float32).to(DEVICE)

    def train(self):
        print(f"\n{'='*65}")
        print(f"🔥 AeroTwin PINN Training Started | Device: {DEVICE}")
        print(f"   Params: {self.model.count_params():,} | Epochs: {self.cfg.EPOCHS}")
        print(f"   PDE: dT/dt = {self.cfg.ALPHA} * (d2T/dx2 + d2T/dy2)")
        print(f"{'='*65}\n")

        vx, vy, vt, vT = HeatDataset.generate(5000)
        vx_t, vy_t, vt_t, vT_t = map(self._to_tensor, [vx, vy, vt, vT])

        for epoch in range(1, self.cfg.EPOCHS + 1):
            self.model.train()
            x, y, t, T_true = HeatDataset.generate(self.cfg.BATCH_SIZE)
            x_t, y_t, t_t, T_t = map(self._to_tensor, [x, y, t, T_true])

            pred = self.model(x_t, y_t, t_t)
            loss = self.loss_fn(pred, T_t)

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            if epoch % 100 == 0:
                self.model.eval()
                with torch.no_grad():
                    val_pred = self.model(vx_t, vy_t, vt_t)
                    val_loss = self.loss_fn(val_pred, vT_t).item()
                self.scheduler.step(val_loss)
                self.history["epoch"].append(epoch)
                self.history["train_loss"].append(loss.item())
                self.history["val_loss"].append(val_loss)
                self.history["lr"].append(self.optimizer.param_groups[0]["lr"])
                if val_loss < self.best_loss:
                    self.best_loss = val_loss
                    self.save_checkpoint(epoch, val_loss)
                elapsed = time.time() - self.start_time
                print(f"Epoch {epoch:4d} | Train: {loss.item():.6f} | Val: {val_loss:.6f} | LR: {self.optimizer.param_groups[0]['lr']:.6f} | Time: {elapsed:.1f}s")

        print(f"\n✅ Training Complete! Best Val Loss: {self.best_loss:.6f}")
        return self.history

    def save_checkpoint(self, epoch, loss):
        path = os.path.join(self.cfg.SAVE_DIR, self.cfg.CHECKPOINT)
        torch.save({
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "val_loss": loss,
            "config": asdict(self.cfg),
            "timestamp": datetime.now().isoformat()
        }, path)

    def evaluate(self):
        print(f"\n{'='*65}")
        print(f"📊 FINAL EVALUATION - Analytical vs PINN")
        print(f"{'='*65}")
        print(f"{'Time t':<10} {'True T (0.5,0.5)':<20} {'PINN T':<20} {'Error':<15}")
        print(f"{'-'*65}")
        for t_val in [0.0, 0.1, 0.25, 0.5, 0.8, 1.0]:
            x_t = torch.tensor([[0.5]], dtype=torch.float32).to(DEVICE)
            y_t = torch.tensor([[0.5]], dtype=torch.float32).to(DEVICE)
            tt = torch.tensor([[t_val]], dtype=torch.float32).to(DEVICE)
            pred = self.model.predict(x_t, y_t, tt).item()
            true = AnalyticalSolution.solve(0.5, 0.5, t_val)
            err = abs(pred - true)
            print(f"{t_val:<10} {true:<20.6f} {pred:<20.6f} {err:<15.6f}")

        X, Y, T_true = HeatDataset.generate_grid(50, 50, t_fixed=0.5)
        x_f = torch.tensor(X.reshape(-1, 1), dtype=torch.float32).to(DEVICE)
        y_f = torch.tensor(Y.reshape(-1, 1), dtype=torch.float32).to(DEVICE)
        t_f = torch.full_like(x_f, 0.5)
        pred_grid = self.model.predict(x_f, y_f, t_f).cpu().numpy().reshape(50, 50)
        mse = np.mean((pred_grid - T_true) ** 2)
        max_err = np.max(np.abs(pred_grid - T_true))
        print(f"\nGrid (50x50) @ t=0.5 | MSE: {mse:.6f} | Max Error: {max_err:.6f}")
        return pred_grid, T_true, X, Y

# ===============================================================
# 6. VISUALIZATION
# ===============================================================
def plot_results(history, pred_grid, true_grid, X, Y, cfg=CFG):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes[0].plot(history["epoch"], history["train_loss"], label="Train", color="#2563eb", linewidth=2)
    axes[0].plot(history["epoch"], history["val_loss"], label="Val", color="#dc2626", linewidth=2)
    axes[0].set_yscale("log")
    axes[0].set_title("Training Loss (Log Scale)", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("MSE Loss")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    im1 = axes[1].contourf(X, Y, true_grid, levels=50, cmap="inferno")
    axes[1].set_title("True Solution @ t=0.5", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("x"); axes[1].set_ylabel("y")
    plt.colorbar(im1, ax=axes[1], label="Temperature T")

    im2 = axes[2].contourf(X, Y, pred_grid, levels=50, cmap="inferno")
    axes[2].set_title("PINN Prediction @ t=0.5", fontsize=13, fontweight="bold")
    axes[2].set_xlabel("x"); axes[2].set_ylabel("y")
    plt.colorbar(im2, ax=axes[2], label="Temperature T")

    plt.tight_layout()
    save_path = os.path.join(cfg.SAVE_DIR, cfg.PLOT_NAME)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"\n🖼️  Plot Saved: {save_path}")
    return save_path

# ===============================================================
# 7. MAIN
# ===============================================================
def main():
    print(f"""
    ╔══════════════════════════════════════════════════╗
    ║  🔥 AeroTwin - Week 1 | PINN Heat Equation       ║
    ║  Physics-Informed Neural Networks                ║
    ║  PDE: dT/dt = α * Laplacian(T)                   ║
    ╚══════════════════════════════════════════════════╝
    """)
    model = HeatPINN(CFG)
    print(f"Model Architecture:\n{model}\n")
    print(f"Total Trainable Params: {model.count_params():,}")
    trainer = Trainer(model, CFG)
    history = trainer.train()
    pred_grid, true_grid, X, Y = trainer.evaluate()
    plot_results(history, pred_grid, true_grid, X, Y)
    report = {
        "project": "AeroTwin - Week 1",
        "pde": "dT/dt = alpha * (d2T/dx2 + d2T/dy2)",
        "best_val_loss": trainer.best_loss,
        "total_params": model.count_params(),
        "config": asdict(CFG),
        "timestamp": datetime.now().isoformat()
    }
    with open(os.path.join(CFG.SAVE_DIR, "week1_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n🎉 WEEK 1 COMPLETE!")
    print(f"📁 Outputs: {CFG.SAVE_DIR}/")
    print(f"   - heat_pinn_week1.pt (Model)")
    print(f"   - week1_heatmap.png (Graph)")
    print(f"   - week1_report.json (Report)")
    print(f"\n👉 Next: Week 2 - Physics Loss + DeepXDE + Collocation Points")

if __name__ == "__main__":
    main()
