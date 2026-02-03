import argparse
import os

import matplotlib
matplotlib.use("Agg")  # headless-safe backend (tmux/ssh/no DISPLAY)
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import torch
import torch.nn as nn
from typing import Optional, Tuple, Dict, Any
from matplotlib.lines import Line2D


def _ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def _savefig(path: str, dpi: int = 150) -> None:
    _ensure_dir(os.path.dirname(path) or ".")
    plt.savefig(path, dpi=dpi)
    print(f"✓ Saved figure to {os.path.abspath(path)}")


def _color_for_model(name: str) -> str:
    """
    Color convention (no legends):
    - Spindle: red
    - Spindle-3Layer: black
    - 1-layer: gray (AdaGrad lighter gray)
    """
    n = name.lower()
    if ("3layer" in n) or ("spindle-3layer" in n) or ("spindle3" in n) or ("full-spindle" in n):
        return "black"
    if "spindle" in n:
        return "#d62728"  # red
    if "adagrad" in name.lower():
        return "#b0b0b0"  # light gray
    return "#7f7f7f"  # medium gray


def _style_ticks(ax: Optional[plt.Axes] = None, *, color: str = "#8f8f8f", labelsize: Optional[int] = None) -> None:
    """Make tick-label text a light gray (and optionally adjust label size)."""
    if ax is None:
        ax = plt.gca()
    ax.tick_params(axis="both", which="both", colors=color, labelcolor=color, labelsize=labelsize)


def _set_four_linear_xticks(ax: plt.Axes, xmax: float) -> None:
    """Set exactly 4 x-ticks at 0, 0.3xmax, 0.6xmax, 0.9xmax (matching our paper style)."""
    xmax = float(xmax)
    ticks = [0.0, 0.3 * xmax, 0.6 * xmax, 0.9 * xmax]
    # Round to clean numbers (nearest 1000) for readability
    ticks = [round(t / 1000.0) * 1000.0 for t in ticks]
    ax.set_xlim(0.0, xmax)
    ax.xaxis.set_major_locator(mticker.FixedLocator(ticks))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):d}"))


def _set_four_linear_yticks(ax: plt.Axes, ymax: float) -> None:
    """Set exactly 4 y-ticks including 0 and ymax."""
    ymax = float(ymax)
    ticks = np.linspace(0.0, ymax, 4)
    ax.set_ylim(0.0, ymax)
    ax.yaxis.set_major_locator(mticker.FixedLocator(ticks.tolist()))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))


def save_legend_figure(*, output_dir: str) -> None:
    """Save a standalone legend figure (so main plots can have no legend)."""
    fig = plt.figure(figsize=(12, 1.8))
    ax = fig.add_subplot(111)
    ax.axis("off")

    single = _color_for_model("1-layer")
    spindle = _color_for_model("spindle")
    spindle_full_spindle = _color_for_model("spindle-full-spindle")

    # Legend ordering trick:
    # Matplotlib fills multi-column legends *column-wise* (top-to-bottom, then left-to-right).
    # So to make each column correspond to one model, we order as:
    #   [single_train, single_val, spindle_train, spindle_val, sfs_train, sfs_val]
    handles = [
        Line2D([0], [0], color=single, linestyle="--", linewidth=2.0, label="Single layer (train)"),
        Line2D([0], [0], color=single, linestyle="-", linewidth=3.0, label="Single layer (validation)"),
        Line2D([0], [0], color=spindle, linestyle="--", linewidth=2.0, label="Spindle (train)"),
        Line2D([0], [0], color=spindle, linestyle="-", linewidth=3.0, label="Spindle (validation)"),
        Line2D([0], [0], color=spindle_full_spindle, linestyle="--", linewidth=2.0, label="Spindle-Full-Spindle (train)"),
        Line2D([0], [0], color=spindle_full_spindle, linestyle="-", linewidth=3.0, label="Spindle-Full-Spindle (validation)"),
    ]

    ax.legend(
        handles=handles,
        loc="center",
        ncol=3,
        frameon=False,
        handlelength=3.0,
        columnspacing=2.5,
        fontsize=14,
    )

    fig.tight_layout(pad=0.2)
    _savefig(os.path.join(output_dir, "legend.png"), dpi=200)
    plt.close(fig)


def save_weight_legend_figure(*, output_dir: str) -> None:
    """Save a standalone legend for weight-growth plots (active vs inactive)."""
    fig = plt.figure(figsize=(8, 1.2))
    ax = fig.add_subplot(111)
    ax.axis("off")

    handles = [
        Line2D([0], [0], color="black", linestyle="-", linewidth=3.5, label="Active coordinates"),
        Line2D([0], [0], color="black", linestyle="--", linewidth=3.5, label="Inactive coordinates"),
    ]

    ax.legend(
        handles=handles,
        loc="center",
        ncol=2,
        frameon=False,
        handlelength=3.0,
        columnspacing=2.5,
        fontsize=16,
    )

    fig.tight_layout(pad=0.2)
    _savefig(os.path.join(output_dir, "legend_weights.png"), dpi=200)
    plt.close(fig)


def save_run_bundle(*, bundle_path: str, meta: dict, histories: dict) -> None:
    """Persist all data needed for plotting to disk (so you can re-plot without re-training)."""
    _ensure_dir(os.path.dirname(bundle_path) or ".")
    payload = {"meta": meta, "histories": histories}
    torch.save(payload, bundle_path)
    print(f"✓ Saved run bundle to {os.path.abspath(bundle_path)}")


def load_run_bundle(*, bundle_path: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load all data needed for plotting from disk."""
    payload = torch.load(bundle_path, map_location="cpu")
    if not isinstance(payload, dict) or "meta" not in payload or "histories" not in payload:
        raise ValueError(f"Invalid bundle file (expected dict with keys meta/histories): {bundle_path}")
    return payload["meta"], payload["histories"]


# --- 1. Data Generation ---
def generate_sparse_data(w_star: torch.Tensor, n_samples: int = 100):
    """Generates synthetic data for a given sparse w_star."""
    n_features = int(w_star.numel())
    X = torch.randn(n_samples, n_features)
    logits = X @ w_star
    probs = torch.sigmoid(logits)
    y = (torch.rand(n_samples) < probs).float() * 2 - 1  # labels in {-1, +1}
    return X, y, w_star


# --- 2. Models ---
class LogisticRegression(nn.Module):
    """Standard 1-Layer Logistic Regression (logit = <w, x>)."""

    def __init__(self, n_features: int):
        super().__init__()
        self.linear = nn.Linear(n_features, 1, bias=False)
        torch.nn.init.zeros_(self.linear.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).squeeze(-1)

    def get_weights(self) -> torch.Tensor:
        return self.linear.weight.data.clone().squeeze(0)


class SpindleNetwork(nn.Module):
    """Spindle network with effective weights w = u ⊙ v."""

    def __init__(self, n_features: int, *, u_scale: float = 0.0, v_scale: float = 1e-2):
        super().__init__()
        self.u = nn.Parameter(torch.randn(n_features) * u_scale)
        self.v = nn.Parameter(torch.randn(n_features) * v_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.u * self.v
        return x @ w

    def get_weights(self) -> torch.Tensor:
        return (self.u * self.v).data.clone()


class Spindle3LayerNetwork(nn.Module):
    r"""
    3-layer *linear* network with spindlified (Hadamard-factorized) first and last layers:

        x1 = (u ⊙ v) ⊙ x
        h  = W x1
        f(x) = <u1 ⊙ v1, h>

    i.e. logits = (u1 ⊙ v1)^T W ((u ⊙ v) ⊙ x).

    This is still a linear classifier in x, but nonconvex in parameters (u,v,W,u1,v1).
    """

    def __init__(
        self,
        n_features: int,
        *,
        hidden_dim: Optional[int] = None,
        u_scale: float = 0.0,
        v_scale: float = 1e-2,
        w_scale: float = 1e-2,
        u1_scale: float = 0.0,
        v1_scale: float = 1e-2,
    ):
        super().__init__()
        d = int(n_features)
        m = int(hidden_dim) if hidden_dim is not None else d

        self.u = nn.Parameter(torch.randn(d) * float(u_scale))
        self.v = nn.Parameter(torch.randn(d) * float(v_scale))
        self.W = nn.Parameter(torch.randn(m, d) * float(w_scale))
        self.u1 = nn.Parameter(torch.randn(m) * float(u1_scale))
        self.v1 = nn.Parameter(torch.randn(m) * float(v1_scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_in = self.u * self.v  # (d,)
        x1 = x * gate_in  # (n, d)
        h = x1 @ self.W.t()  # (n, m)
        gate_out = self.u1 * self.v1  # (m,)
        return (h * gate_out).sum(dim=1)  # (n,)

    def get_weights(self) -> torch.Tensor:
        # Effective linear weight vector w_eff such that f(x) = <w_eff, x>
        # w_eff = (u ⊙ v) ⊙ (W^T (u1 ⊙ v1))
        gate_in = self.u * self.v  # (d,)
        gate_out = self.u1 * self.v1  # (m,)
        return (gate_in * (self.W.t() @ gate_out)).data.clone()

def plot_weight_histogram_snapshot(weights: torch.Tensor, epoch: int, *, save_dir: str) -> None:
    """Saves a snapshot of the weight histogram."""
    _ensure_dir(save_dir)
    plt.figure(figsize=(8, 6))
    bins = np.linspace(-0.5, 0.5, 100)
    plt.hist(weights.detach().cpu().numpy(), bins=bins)
    plt.title(f"Spindle Network: Weight Distribution at Epoch {epoch}")
    plt.xlabel("Weight Value")
    plt.ylabel("Count")
    _savefig(os.path.join(save_dir, f"weights_epoch_{epoch:05d}.png"), dpi=100)
    plt.close()


# --- 3. Training Loop ---
def train_model(
    model,
    X_train,
    y_train,
    X_test,
    y_test,
    track_indices,
    signal_indices,
    device,
    *,
    epochs: int,
    lr: float,
    optimizer_name: str,
    save_snapshots: bool,
    output_dir: str,
):
    """Trains a model and records train/validation loss and error."""
    model.to(device)
    X_train, y_train = X_train.to(device), y_train.to(device)
    X_test, y_test = X_test.to(device), y_test.to(device)

    if optimizer_name.lower() == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    elif optimizer_name.lower() == "adagrad":
        if not isinstance(model, LogisticRegression):
            raise TypeError("AdaGrad is configured to only run on LogisticRegression in this script.")
        optimizer = torch.optim.Adagrad(model.parameters(), lr=lr)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_error": [],
        "val_error": [],
        "tracked_weights": [],
        "snr": [],
        "norm_trajectory": [],
    }

    n_features = int(model.get_weights().detach().cpu().numel())
    signal_set = set(signal_indices)
    all_noise_indices = [i for i in range(n_features) if i not in signal_set]

    # Record initial state at epoch 0 before training
    with torch.no_grad():
        w0 = model.get_weights()
        signal_sq = torch.sum(w0[signal_indices] ** 2)
        noise_sq = torch.sum(w0[all_noise_indices] ** 2)
        history["norm_trajectory"].append((signal_sq.item(), noise_sq.item()))

    for epoch in range(epochs):
        model.train()
        train_logits = model(X_train)
        train_loss = torch.log1p(torch.exp(-y_train * train_logits)).mean()

        optimizer.zero_grad()
        train_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_test)
            val_loss = torch.log1p(torch.exp(-y_test * val_logits)).mean()

            train_preds = (train_logits > 0).float() * 2 - 1
            train_error = (train_preds != y_train).float().mean().item()
            val_preds = (val_logits > 0).float() * 2 - 1
            val_error = (val_preds != y_test).float().mean().item()

            w = model.get_weights()
            history["tracked_weights"].append(torch.abs(w[track_indices]).detach().cpu())

            signal_norm = torch.linalg.norm(w[signal_indices])
            noise_norm = torch.linalg.norm(w[all_noise_indices])
            snr = signal_norm / (noise_norm + 1e-8)
            history["snr"].append(float(snr.item()))
            signal_sq = torch.sum(w[signal_indices] ** 2)
            noise_sq = torch.sum(w[all_noise_indices] ** 2)
            history["norm_trajectory"].append((signal_sq.item(), noise_sq.item()))

        history["train_loss"].append(float(train_loss.item()))
        history["val_loss"].append(float(val_loss.item()))
        history["train_error"].append(float(train_error))
        history["val_error"].append(float(val_error))

        # if save_snapshots and epoch % 1000 == 0 and epoch > 0 and isinstance(model, SpindleNetwork):
        #     plot_weight_histogram_snapshot(
        #         model.get_weights(),
        #         epoch,
        #         save_dir=os.path.join(output_dir, "weight_evolution_plots"),
        #     )

        if epoch % 100 == 0:
            print(
                f"Epoch [{epoch}/{epochs}] "
                f"Train Loss: {train_loss.item():.4f} Val Loss: {val_loss.item():.4f} "
                f"Train Err: {train_error:.4f} Val Err: {val_error:.4f} SNR: {snr:.2f}"
            )

    history["final_weights"] = model.get_weights().detach().cpu()
    return history


# --- 4. Plotting ---
def plot_results(
    histories,
    n_samples: int,
    n_features: int,
    *,
    output_dir: str,
    plot_max_epoch: Optional[int],
    xlog: bool,
) -> None:
    # Loss (one figure)
    plt.figure(figsize=(8, 5))
    for name, hist in histories.items():
        c = _color_for_model(name)
        xs = slice(None, plot_max_epoch)
        y_tr = hist["train_loss"][xs]
        y_va = hist["val_loss"][xs]
        x = np.arange(1, len(y_tr) + 1)
        plt.plot(x, y_tr, color=c, linestyle="--", alpha=0.7)
        plt.plot(x, y_va, color=c, linestyle="-")
    plt.xlabel("Iterations", fontsize=16)
    plt.ylabel("Logistic Risk", fontsize=16)
    plt.yscale("log")
    if xlog:
        plt.xscale("log")
        plt.gca().xaxis.set_major_locator(mticker.LogLocator(base=10, numticks=4))
        plt.gca().xaxis.set_major_formatter(mticker.LogFormatter(base=10))
    else:
        _set_four_linear_xticks(plt.gca(), x[-1])

    # Keep y-ticks uncluttered (4 ticks) and show as plain decimals (no 6×10^{-1}).
    ax = plt.gca()
    ylo, yhi = ax.get_ylim()
    candidates = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 2.0])
    ticks = candidates[(candidates >= min(ylo, yhi)) & (candidates <= max(ylo, yhi))]
    if ticks.size > 4:
        # choose 4 roughly evenly spaced candidates
        idx = np.linspace(0, ticks.size - 1, 4).round().astype(int)
        ticks = ticks[idx]
    if ticks.size >= 2:
        ax.yaxis.set_major_locator(mticker.FixedLocator(ticks.tolist()))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:.2f}".rstrip("0").rstrip(".")))
    # Disable minor tick labels/locators on log-scale (prevents 3×10^{-1} style labels)
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    _style_ticks()
    _savefig(os.path.join(output_dir, f"loss_s{n_samples}_f{n_features}.png"), dpi=150)
    plt.close()

    # Error (one figure)
    plt.figure(figsize=(8, 5))
    for name, hist in histories.items():
        c = _color_for_model(name)
        xs = slice(None, plot_max_epoch)
        y_tr = hist["train_error"][xs]
        y_va = hist["val_error"][xs]
        x = np.arange(1, len(y_tr) + 1)
        plt.plot(x, y_tr, color=c, linestyle="--", alpha=0.7)
        plt.plot(x, y_va, color=c, linestyle="-")
    plt.xlabel("Iterations", fontsize=16)
    plt.ylabel("Classification Error", fontsize=16)
    plt.ylim(0.0, 0.15)
    # Keep y-ticks uncluttered
    plt.gca().yaxis.set_major_locator(mticker.FixedLocator([0.0, 0.05, 0.10, 0.15]))
    plt.gca().yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    if xlog:
        plt.xscale("log")
        plt.gca().xaxis.set_major_locator(mticker.LogLocator(base=10, numticks=4))
        plt.gca().xaxis.set_major_formatter(mticker.LogFormatter(base=10))
    else:
        _set_four_linear_xticks(plt.gca(), x[-1])
    _style_ticks()
    _savefig(os.path.join(output_dir, f"error_s{n_samples}_f{n_features}.png"), dpi=150)
    plt.close()


def plot_norm_trajectory_snapshot(
    histories, current_epoch: int, total_epochs: int, n_samples: int, n_features: int, *, save_dir: str
) -> None:
    """Saves a single frame of the L2 norm trajectory plot."""
    _ensure_dir(save_dir)
    # Match the main paper figure sizing convention.
    plt.figure(figsize=(8, 5))
    max_x_final = 0.0
    max_y_final = 0.0
    for _, hist in histories.items():
        full = np.array(hist["norm_trajectory"])
        max_x_final = max(max_x_final, float(full[:, 0].max()))
        max_y_final = max(max_y_final, float(full[:, 1].max()))

    for name, hist in histories.items():
        traj = np.array(hist["norm_trajectory"][: current_epoch + 1])
        plt.plot(traj[:, 0], traj[:, 1], color=_color_for_model(name))
        plt.plot(traj[0, 0], traj[0, 1], "o", color="black")
        plt.plot(traj[-1, 0], traj[-1, 1], "x", color=_color_for_model(name), markersize=10, mew=2)

    plt.axhline(0, color="grey", linestyle="--", linewidth=0.8)
    plt.axvline(0, color="grey", linestyle="--", linewidth=0.8)
    plt.xlabel(r"$\|w_{S}\|_2^2$ (active subspace)")
    plt.ylabel(r"$\|w_{S^c}\|_2^2$ (inactive subspace)")

    plt.ylim(-0.05, max_y_final * 1.2)
    plt.xlim(-0.5, max_x_final * 1.05)
    _style_ticks()

    _savefig(os.path.join(save_dir, f"trajectory_epoch_{current_epoch:07d}.png"), dpi=120)
    plt.close()


def plot_norm_trajectory(histories, n_samples: int, n_features: int, *, output_dir: str) -> None:
    """Plots the 2D trajectory of active vs. inactive squared norms (all models on one figure)."""
    # Match the loss/error plot sizing convention (see plot_results: figsize=(8, 5)).
    plt.figure(figsize=(8, 5))

    max_x = 0.0
    max_y = 0.0
    for name, hist in histories.items():
        traj = np.array(hist["norm_trajectory"])
        plt.plot(traj[:, 0], traj[:, 1], color=_color_for_model(name), linewidth=8.0)
        plt.plot(traj[0, 0], traj[0, 1], "o", color="black", markersize=7)
        plt.plot(traj[-1, 0], traj[-1, 1], "x", color=_color_for_model(name), markersize=30, mew=3)
        max_x = max(max_x, float(traj[:, 0].max()))
        max_y = max(max_y, float(traj[:, 1].max()))

    plt.axhline(0, color="grey", linestyle="--", linewidth=0.8)
    plt.axvline(0, color="grey", linestyle="--", linewidth=0.8)
    # NOTE: Matplotlib MathText does not support \lVert; use \Vert for double-bar norms.
    plt.xlabel(r"(Active) $\Vert w_{S}\Vert^2$", fontsize=22)
    plt.ylabel(r"(Inactive) $\Vert w_{S^c}\Vert^2$", fontsize=22)

    # Put the origin exactly at the corner for these nonnegative quantities.
    plt.ylim(0.0, max_y * 1.2)
    plt.xlim(0.0, max_x * 1.05)
    _style_ticks(labelsize=14)

    # Avoid cutting off large axis labels when saving.
    plt.tight_layout(pad=0.4)

    _savefig(os.path.join(output_dir, f"norm_trajectory_s{n_samples}_f{n_features}.png"), dpi=150)
    plt.close()


def plot_weight_growth(
    histories,
    signal_indices,
    noise_indices,
    n_samples: int,
    n_features: int,
    *,
    output_dir: str,
    plot_max_epoch: Optional[int],
    xlog: bool,
) -> None:
    """Plots the magnitude growth of signal vs noise weights (one figure per model)."""
    tracked_indices = list(signal_indices) + list(noise_indices)

    # Enforce same y-scale across the two weight-growth figures (1-layer vs spindle)
    global_max = 0.0
    for _, hist in histories.items():
        wh_all = torch.stack(hist["tracked_weights"]).cpu().numpy()
        if plot_max_epoch is not None:
            wh_all = wh_all[:plot_max_epoch]
        if wh_all.size:
            global_max = max(global_max, float(np.max(wh_all)))
    y_max = max(1e-6, 1.05 * global_max)

    for name, hist in histories.items():
        plt.figure(figsize=(8, 5))
        wh = torch.stack(hist["tracked_weights"]).cpu().numpy()
        if plot_max_epoch is not None:
            wh = wh[:plot_max_epoch]
        x = np.arange(1, wh.shape[0] + 1)
        for k, idx in enumerate(tracked_indices):
            is_signal = idx in set(signal_indices)
            linestyle = "-" if is_signal else "--"
            plt.plot(x, wh[:, k], linestyle=linestyle, color="black", alpha=0.85)
        plt.xlabel("Iterations", fontsize=16)
        plt.ylabel("Weights", fontsize=16)
        if xlog:
            plt.xscale("log")
            plt.gca().xaxis.set_major_locator(mticker.LogLocator(base=10, numticks=4))
            plt.gca().xaxis.set_major_formatter(mticker.LogFormatter(base=10))
            plt.xlim(1, max(2, int(x[-1])))
        else:
            _set_four_linear_xticks(plt.gca(), x[-1])

        # Match tick count/spacing with the top figures
        _set_four_linear_yticks(plt.gca(), y_max)

        # Ensure no gridlines on these figures (even if a style enables them)
        plt.grid(False)
        _style_ticks()
        safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        _savefig(os.path.join(output_dir, f"weight_growth_{safe_name}_s{n_samples}_f{n_features}.png"), dpi=150)
        plt.close()


def plot_snr(
    histories,
    n_samples: int,
    n_features: int,
    *,
    output_dir: str,
    plot_max_epoch: Optional[int],
    xlog: bool,
) -> None:
    """Plots the signal-to-noise ratio of weights over training (all models on one figure)."""
    plt.figure(figsize=(8, 5))
    xmax = 0
    for name, hist in histories.items():
        xs = slice(None, plot_max_epoch)
        y = hist["snr"][xs]
        x = np.arange(1, len(y) + 1)
        xmax = max(xmax, int(x[-1]) if len(x) else 0)
        plt.plot(x, y, color=_color_for_model(name))
    plt.xlabel("Iterations", fontsize=16)
    plt.ylabel("L2 Norm Ratio (Signal / Noise)", fontsize=16)
    plt.yscale("log")
    if xlog:
        plt.xscale("log")
        plt.gca().xaxis.set_major_locator(mticker.LogLocator(base=10, numticks=4))
        plt.gca().xaxis.set_major_formatter(mticker.LogFormatter(base=10))
        plt.xlim(1, max(2, int(xmax)))
    else:
        if xmax > 0:
            _set_four_linear_xticks(plt.gca(), float(xmax))
    _style_ticks()
    _savefig(os.path.join(output_dir, f"snr_s{n_samples}_f{n_features}.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run sparse logistic regression experiments.")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help='Device for training (e.g., "cpu", "cuda", "cuda:0", "cuda:1")',
    )
    parser.add_argument(
        "--save_weight_snapshots",
        action="store_true",
        help="If set, save periodic weight histogram snapshots for the Spindle model.",
    )
    default_output_dir = os.path.join(os.path.dirname(__file__), "paper-figures")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=default_output_dir,
        help="Where to save figures (default: script-relative ./paper-figures).",
    )
    parser.add_argument(
        "--plot_max_epoch",
        type=int,
        default=100000,
        help="Max epoch shown for non-trajectory plots (loss/error/SNR/weight-growth).",
    )
    parser.add_argument(
        "--xlog",
        action="store_true",
        help="If set, use log-scale on the epoch axis for loss/error/SNR/weight-growth plots.",
    )
    parser.add_argument(
        "--bundle_path",
        type=str,
        default=None,
        help="Path to save/load a run bundle (.pt). Default: <output_dir>/run_bundle.pt",
    )
    parser.add_argument(
        "--load_bundle",
        action="store_true",
        help="If set, skip training and load histories from --bundle_path, then just plot.",
    )
    parser.add_argument(
        "--no_save_bundle",
        action="store_true",
        help="If set, do not save the run bundle after training.",
    )
    args = parser.parse_args()

    # --- Configuration ---
    N_SAMPLES = 1000
    N_FEATURES = 50
    N_TEST_SAMPLES = 100000
    SPARSITY = 5
    EPOCHS = 1000000
    LEARNING_RATE = 0.01

    device = torch.device(args.device)
    print(f"Using device: {device}")
    output_dir = _ensure_dir(args.output_dir)
    print(f"Saving outputs under: {os.path.abspath(output_dir)}")
    bundle_path = args.bundle_path or os.path.join(output_dir, "run_bundle.pt")

    if args.load_bundle:
        meta, histories = load_run_bundle(bundle_path=bundle_path)
        # Pull plotting-relevant metadata from the saved run.
        N_SAMPLES = int(meta.get("N_SAMPLES", N_SAMPLES))
        N_FEATURES = int(meta.get("N_FEATURES", N_FEATURES))
        signal_indices = list(meta["signal_indices"])
        tracked_noise_indices = list(meta["tracked_noise_indices"])

        print(f"✓ Loaded bundle from {os.path.abspath(bundle_path)}")
        print("\nGenerating final plots (from bundle)...")
        plot_results(
            histories,
            N_SAMPLES,
            N_FEATURES,
            output_dir=output_dir,
            plot_max_epoch=args.plot_max_epoch,
            xlog=bool(args.xlog),
        )
        plot_weight_growth(
            histories,
            signal_indices,
            tracked_noise_indices,
            N_SAMPLES,
            N_FEATURES,
            output_dir=output_dir,
            plot_max_epoch=args.plot_max_epoch,
            xlog=bool(args.xlog),
        )
        plot_snr(
            histories,
            N_SAMPLES,
            N_FEATURES,
            output_dir=output_dir,
            plot_max_epoch=args.plot_max_epoch,
            xlog=bool(args.xlog),
        )
        plot_norm_trajectory(histories, N_SAMPLES, N_FEATURES, output_dir=output_dir)
        save_legend_figure(output_dir=output_dir)
        save_weight_legend_figure(output_dir=output_dir)
        raise SystemExit(0)

    torch.manual_seed(42)
    np.random.seed(42)

    # Ground-truth w*: first coordinates are [10, 7, 3, 2, 1], rest are 0.
    if SPARSITY < 1 or SPARSITY > N_FEATURES:
        raise ValueError(f"SPARSITY must be in [1, N_FEATURES]; got SPARSITY={SPARSITY}, N_FEATURES={N_FEATURES}")
    w_star = torch.zeros(N_FEATURES)
    signal_indices = list(range(SPARSITY))
    base = torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0], dtype=w_star.dtype)
    if SPARSITY <= base.numel():
        w_star[:SPARSITY] = base[:SPARSITY]
    else:
        # If SPARSITY > 5, keep the first 5 as requested and set remaining active coords to 0.
        w_star[: base.numel()] = base
        w_star[base.numel() : SPARSITY] = 0.0

    # Noise indices to track (sample 5 from the remaining coords)
    all_indices = set(range(N_FEATURES))
    noise_indices = list(all_indices - set(signal_indices))
    tracked_noise_indices = np.random.choice(noise_indices, 5, replace=False).tolist()
    tracked_indices = signal_indices + tracked_noise_indices

    X_train, y_train, _ = generate_sparse_data(w_star, n_samples=N_SAMPLES)
    X_test, y_test, _ = generate_sparse_data(w_star, n_samples=N_TEST_SAMPLES)

    histories = {}

    print("--- Running 1-Layer (SGD) Experiment ---")
    model1_sgd = LogisticRegression(N_FEATURES)
    histories["1-Layer (SGD)"] = train_model(
        model1_sgd,
        X_train,
        y_train,
        X_test,
        y_test,
        tracked_indices,
        signal_indices,
        device,
        epochs=80000,
        lr=LEARNING_RATE,
        optimizer_name="sgd",
        save_snapshots=False,
        output_dir=output_dir,
    )

    print("\n--- Running Spindle (SGD) Experiment ---")
    spindle_model_sgd = SpindleNetwork(N_FEATURES, u_scale=0.0, v_scale=1e-4)
    histories["Spindle (SGD)"] = train_model(
        spindle_model_sgd,
        X_train,
        y_train,
        X_test,
        y_test,
        tracked_indices,
        signal_indices,
        device,
        epochs=80000,
        lr=LEARNING_RATE,
        optimizer_name="sgd",
        save_snapshots=bool(args.save_weight_snapshots),
        output_dir=output_dir,
    )

    print("\n--- Running Spindle-Full-Spindle (SGD) Experiment ---")
    spindle3_model_sgd = Spindle3LayerNetwork(
        N_FEATURES,
        hidden_dim=N_FEATURES,
        u_scale=1e-1,
        v_scale=1e-1,
        w_scale=1.0,
        u1_scale=1e-1,
        v1_scale=1e-1,
    )
    histories["Spindle-Full-Spindle (SGD)"] = train_model(
        spindle3_model_sgd,
        X_train,
        y_train,
        X_test,
        y_test,
        tracked_indices,
        signal_indices,
        device,
        epochs=80000,
        lr=LEARNING_RATE,
        optimizer_name="sgd",
        save_snapshots=False,
        output_dir=output_dir,
    )

    # print("\n--- Running 1-Layer (AdaGrad) Experiment ---")
    # model1_adagrad = LogisticRegression(N_FEATURES)
    # histories["1-Layer (AdaGrad)"] = train_model(
    #     model1_adagrad,
    #     X_train,
    #     y_train,
    #     X_test,
    #     y_test,
    #     tracked_indices,
    #     signal_indices,
    #     device,
    #     epochs=EPOCHS,
    #     lr=LEARNING_RATE,
    #     optimizer_name="adagrad",
    #     save_snapshots=False,
    #     output_dir=output_dir,
    # )

    print("\nGenerating final plots...")
    plot_results(
        histories,
        N_SAMPLES,
        N_FEATURES,
        output_dir=output_dir,
        plot_max_epoch=args.plot_max_epoch,
        xlog=bool(args.xlog),
    )
    plot_weight_growth(
        histories,
        signal_indices,
        tracked_noise_indices,
        N_SAMPLES,
        N_FEATURES,
        output_dir=output_dir,
        plot_max_epoch=args.plot_max_epoch,
        xlog=bool(args.xlog),
    )
    plot_snr(
        histories,
        N_SAMPLES,
        N_FEATURES,
        output_dir=output_dir,
        plot_max_epoch=args.plot_max_epoch,
        xlog=bool(args.xlog),
    )
    plot_norm_trajectory(histories, N_SAMPLES, N_FEATURES, output_dir=output_dir)
    save_legend_figure(output_dir=output_dir)
    save_weight_legend_figure(output_dir=output_dir)

    # Save plot-ready data so we can re-plot without re-running training.
    if not args.no_save_bundle:
        meta = {
            "N_SAMPLES": N_SAMPLES,
            "N_FEATURES": N_FEATURES,
            "N_TEST_SAMPLES": N_TEST_SAMPLES,
            "SPARSITY": SPARSITY,
            "EPOCHS": EPOCHS,
            "LEARNING_RATE": LEARNING_RATE,
            "seed_torch": 42,
            "seed_numpy": 42,
            "w_star": w_star.detach().cpu(),
            "signal_indices": signal_indices,
            "tracked_noise_indices": tracked_noise_indices,
            "tracked_indices": tracked_indices,
        }
        save_run_bundle(bundle_path=bundle_path, meta=meta, histories=histories)

    # # --- Generate Trajectory Snapshots for GIF ---
    # print("\nGenerating trajectory snapshots for GIF...")
    # num_snapshots = 100
    # snapshot_epochs = np.linspace(0, EPOCHS, num=num_snapshots, dtype=int)
    # frames_dir = os.path.join(output_dir, "norm_trajectory_plots")
    # for ep in snapshot_epochs:
    #     if ep > 0:
    #         plot_norm_trajectory_snapshot(histories, ep, EPOCHS, N_SAMPLES, N_FEATURES, save_dir=frames_dir)
    # print(f"✓ Saved {num_snapshots-1} trajectory snapshots under {os.path.abspath(frames_dir)}")

    print("\n--- Final Metrics ---")
    for name, hist in histories.items():
        print(f"{name} -> Final Validation Loss: {hist['val_loss'][-1]:.4f}, Final Validation Error: {hist['val_error'][-1]:.4f}")

    for name, hist in histories.items():
        print(f"\n--- Weight Analysis ({name}) ---")
        final_weights = hist["final_weights"]
        inactive_indices = [i for i in range(N_FEATURES) if i not in set(signal_indices)]
        signal_energy = torch.linalg.norm(final_weights[signal_indices])
        noise_energy = torch.linalg.norm(final_weights[inactive_indices])
        print(f"  - L2 norm in signal coordinates: {signal_energy.item():.4f}")
        print(f"  - L2 norm in noise coordinates:  {noise_energy.item():.4f}")
        print("  - Top 10 learned weights by magnitude:")
        top_indices = torch.argsort(torch.abs(final_weights), descending=True)
        for i in range(10):
            idx = int(top_indices[i].item())
            val = float(final_weights[idx].item())
            print(f"    - Index: {idx:<4} | Value: {val:.4f}")


