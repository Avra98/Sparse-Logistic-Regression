import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import argparse
import glob
import os
from typing import Dict, Optional

# --- Shared defaults (importable by other scripts) ---
DEFAULT_N_TRAIN = 2000
DEFAULT_N_TEST = 20000
DEFAULT_DS = [10, 50, 100, 500, 1000]
DEFAULT_RUNS = 5
DEFAULT_EPOCHS = 15000
DEFAULT_LEARNING_RATE = 0.05
DEFAULT_SPARSITY = 5  # first 5 indices are the sparse ones, fixed across all d
DEFAULT_EVAL_EVERY = 25

# Canonical model order used to set deterministic per-model init seeds (mi in main loop).
# Keeping this stable ensures reproducible init even if we selectively run models elsewhere.
DEFAULT_MODEL_ORDER = [
    "FC",
    "Spindle",
    "Spindle-Full",
    "Full-Spindle",
    "Spindle-Full-Spindle",
    "Parallel-FC+Spindle",
    "Parallel-ScalarGated",
]

# --- Link functions (for visualization / diagnostics) ---
def _sigmoid_np(x):
    return 1.0 / (1.0 + np.exp(-x))


def link_sigmoid_np(z, alpha=1.0, beta=0.0):
    t = alpha * (z - beta)
    return _sigmoid_np(t)


def link_sigmoid_prime_np(z, alpha=1.0, beta=0.0):
    t = alpha * (z - beta)
    s = _sigmoid_np(t)
    return alpha * s * (1.0 - s)


def link_exponential_np(z, alpha=1.0, beta=0.0):
    return np.exp(alpha * (z - beta))


def link_exponential_prime_np(z, alpha=1.0, beta=0.0):
    return alpha * np.exp(alpha * (z - beta))


def link_sinh_np(z, alpha=1.0, beta=0.0):
    return np.sinh(alpha * (z - beta))


def link_sinh_prime_np(z, alpha=1.0, beta=0.0):
    return alpha * np.cosh(alpha * (z - beta))


def plot_link_functions_and_derivatives(
    out_path: str,
    z_min: float = -6.0,
    z_max: float = 6.0,
    num: int = 1500,
    alphas=(0.5, 1.0, 2.0),
    beta: float = 0.0,
):
    """
    Save a compact plot of link functions and their derivatives vs z for a few alpha values.
    Links: sigmoid, exponential, sinh (and their derivatives).
    """
    z = np.linspace(z_min, z_max, num)

    fig, axs = plt.subplots(3, 2, figsize=(12, 12), sharex=True)
    fig.suptitle(f"Link functions and derivatives (beta={beta})", fontsize=14)

    # Row 1: sigmoid
    ax_f, ax_g = axs[0, 0], axs[0, 1]
    for a in alphas:
        ax_f.plot(z, link_sigmoid_np(z, alpha=a, beta=beta), label=f"alpha={a}")
        ax_g.plot(z, link_sigmoid_prime_np(z, alpha=a, beta=beta), label=f"alpha={a}")
    ax_f.set_title("sigmoid link  σ(α(z-β))")
    ax_g.set_title("sigmoid derivative  α σ(·)(1-σ(·))")
    ax_f.set_ylabel("value")
    ax_g.set_ylabel("value")
    ax_f.grid(True, alpha=0.4)
    ax_g.grid(True, alpha=0.4)
    ax_f.legend(fontsize=9)
    ax_g.legend(fontsize=9)

    # Row 2: exponential
    ax_f, ax_g = axs[1, 0], axs[1, 1]
    for a in alphas:
        ax_f.plot(z, link_exponential_np(z, alpha=a, beta=beta), label=f"alpha={a}")
        ax_g.plot(z, link_exponential_prime_np(z, alpha=a, beta=beta), label=f"alpha={a}")
    ax_f.set_title("exponential link  exp(α(z-β))")
    ax_g.set_title("exponential derivative  α exp(α(z-β))")
    ax_f.set_ylabel("value")
    ax_g.set_ylabel("value")
    ax_f.set_yscale("log")
    ax_g.set_yscale("log")
    ax_f.grid(True, which="both", alpha=0.35)
    ax_g.grid(True, which="both", alpha=0.35)
    ax_f.legend(fontsize=9)
    ax_g.legend(fontsize=9)

    # Row 3: sinh
    ax_f, ax_g = axs[2, 0], axs[2, 1]
    for a in alphas:
        ax_f.plot(z, link_sinh_np(z, alpha=a, beta=beta), label=f"alpha={a}")
        ax_g.plot(z, link_sinh_prime_np(z, alpha=a, beta=beta), label=f"alpha={a}")
    ax_f.set_title("sinh link  sinh(α(z-β))")
    ax_g.set_title("sinh derivative  α cosh(α(z-β))")
    ax_f.set_xlabel("z")
    ax_g.set_xlabel("z")
    ax_f.set_ylabel("value")
    ax_g.set_ylabel("value")
    ax_f.set_yscale("symlog", linthresh=1e-2)
    ax_g.set_yscale("log")
    ax_f.grid(True, which="both", alpha=0.35)
    ax_g.grid(True, which="both", alpha=0.35)
    ax_f.legend(fontsize=9)
    ax_g.legend(fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"✓ Saved link/derivative plot to {os.path.abspath(out_path)}")


# --- 1. Data Generation ---
def generate_sparse_data(n_samples=100, n_features=50, sparsity=5):
    """Generates synthetic data for sparse logistic regression with fixed sparse oracle w*."""
    # Create a sparse ground-truth weight vector w* (first 5 indices fixed, rest 0).
    w_star = torch.zeros(n_features)
    fixed_vals = torch.tensor([10.0, 7.0, 3.0, 2.0, 1.0], dtype=w_star.dtype)
    k = min(sparsity, n_features, fixed_vals.numel())
    if k > 0:
        w_star[:k] = fixed_vals[:k]

    # Generate Gaussian data
    X = torch.randn(n_samples, n_features)

    # Generate labels using the logistic model
    logits = X @ w_star
    probs = torch.sigmoid(logits)
    y = (torch.rand(n_samples) < probs).float() * 2 - 1  # Labels are {-1, 1}

    return X, y, w_star


# --- 2. Models ---
class LogisticRegression(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.linear = nn.Linear(n_features, 1, bias=False)

    def forward(self, x):
        # Return logits (not probabilities). Logistic loss will apply softplus.
        return self.linear(x).squeeze()

    def get_weights(self):
        return self.linear.weight.data.clone().squeeze()


class SpindleNetwork(nn.Module):
    """Spindle network with effective weights w = u ⊙ v."""

    def __init__(self, n_features: int, *, u_scale: float = 0.0, v_scale: float = 1e-2):
        super().__init__()
        self.u = nn.Parameter(torch.randn(n_features) * float(u_scale))
        self.v = nn.Parameter(torch.randn(n_features) * float(v_scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.u * self.v
        return x @ w

    def get_weights(self) -> torch.Tensor:
        return (self.u * self.v).data.clone()


class SpindleFullNetwork(nn.Module):
    r"""
    2-layer *linear* network:

        h = W x                    (fully-connected linear layer; W is d×d)
        logits = <u ⊙ v, h>        (spindle diagonal gate on h, then sum)
              = (u ⊙ v)^T (W x)
              = sum_i (u_i v_i) (W x)_i

    The output probability would be σ(logits), but we train using the logistic loss on logits.
    """

    def __init__(
        self,
        n_features: int,
        *,
        u_scale: float = 1e-1,
        v_scale: float = 1e-1,
        W_scale: float = 1e-1,
    ):
        super().__init__()
        d = int(n_features)
        self.u = nn.Parameter(torch.randn(d) * float(u_scale))
        self.v = nn.Parameter(torch.randn(d) * float(v_scale))
        # Full matrix W ∈ R^{d×d}. We use a small init by default.
        self.W = nn.Parameter(torch.randn(d, d) * float(W_scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.u * self.v  # (d,)
        h = x @ self.W.t()  # (n, d)  = W x (up to transpose convention)
        # logits = <gate, h> = sum_i gate_i * h_i
        return (h * gate).sum(dim=-1)  # (n,)

    def get_weights(self) -> torch.Tensor:
        # Effective linear weight vector w_eff such that logits = <w_eff, x>
        # logits = (u⊙v)^T (W x) = (W^T (u⊙v))^T x
        gate = (self.u * self.v).detach()
        w_eff = self.W.detach().t() @ gate
        return w_eff.clone()


class FullSpindleNetwork(nn.Module):
    r"""
    2-layer *linear* network (spindle then full):

        h = (u ⊙ v) ⊙ x            (spindle diagonal gate on input features)
        logits = <w, h>            (fully-connected linear readout)
              = w^T ((u ⊙ v) ⊙ x)
              = sum_i w_i (u_i v_i) x_i

    The output probability would be σ(logits), but we train using the logistic loss on logits.
    """

    def __init__(
        self,
        n_features: int,
        *,
        u_scale: float = 1e-1,
        v_scale: float = 1e-1,
        w_scale: float = 1e-1,
    ):
        super().__init__()
        d = int(n_features)
        self.u = nn.Parameter(torch.randn(d) * float(u_scale))
        self.v = nn.Parameter(torch.randn(d) * float(v_scale))
        self.w = nn.Parameter(torch.randn(d) * float(w_scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.u * self.v  # (d,)
        h = x * gate  # (n, d)
        return h @ self.w  # (n,)

    def get_weights(self) -> torch.Tensor:
        # Effective linear weight vector w_eff such that logits = <w_eff, x>
        # logits = w^T ((u⊙v) ⊙ x) = < (w ⊙ u ⊙ v), x >
        return (self.w.detach() * self.u.detach() * self.v.detach()).clone()


class SpindleFullSpindleNetwork(nn.Module):
    r"""
    3-layer *linear* network (spindle → full → spindle):

        h0 = (u ⊙ v) ⊙ x
        h1 = W h0                    (fully-connected linear layer; W is d×d)
        logits = <u1 ⊙ v1, h1>       (spindle diagonal gate on h1, then sum)
              = (u1 ⊙ v1)^T W ((u ⊙ v) ⊙ x)

    The output probability would be σ(logits), but we train using the logistic loss on logits.
    """

    def __init__(
        self,
        n_features: int,
        *,
        u_scale: float = 1e-1,
        v_scale: float = 1e-1,
        u1_scale: float = 1e-1,
        v1_scale: float = 1e-1,
        W_scale: float = 1.0,
    ):
        super().__init__()
        d = int(n_features)
        self.u = nn.Parameter(torch.randn(d) * float(u_scale))
        self.v = nn.Parameter(torch.randn(d) * float(v_scale))
        self.u1 = nn.Parameter(torch.randn(d) * float(u1_scale))
        self.v1 = nn.Parameter(torch.randn(d) * float(v1_scale))
        # Full matrix W ∈ R^{d×d}. We use a small init by default.
        self.W = nn.Parameter(torch.randn(d, d) * float(W_scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate0 = self.u * self.v  # (d,)
        h0 = x * gate0  # (n, d)
        h1 = h0 @ self.W.t()  # (n, d) = W h0 (up to transpose convention)
        gate1 = self.u1 * self.v1  # (d,)
        return (h1 * gate1).sum(dim=-1)  # (n,)

    def get_weights(self) -> torch.Tensor:
        # Effective linear weight vector w_eff such that logits = <w_eff, x>
        # logits = (u1⊙v1)^T W ( (u⊙v) ⊙ x )
        #       = < (u⊙v) ⊙ (W^T (u1⊙v1)), x >
        gate0 = (self.u * self.v).detach()  # (d,)
        gate1 = (self.u1 * self.v1).detach()  # (d,)
        w_tmp = self.W.detach().t() @ gate1  # (d,)
        return (gate0 * w_tmp).clone()


class ParallelFCSpindleNetwork(nn.Module):
    r"""
    "Parallel" linear model: fully-connected linear weights in parallel with a spindle gate.

        logits = <w, x> + <u ⊙ v, x>
               = <w + (u ⊙ v), x>

    Matches the diagram: x_i (w_i + u_i v_i).
    """

    def __init__(
        self,
        n_features: int,
        *,
        w_scale: float = 1e-1,
        u_scale: float = 1e-1,
        v_scale: float = 1e-1,
    ):
        super().__init__()
        d = int(n_features)
        self.w = nn.Parameter(torch.randn(d) * float(w_scale))
        self.u = nn.Parameter(torch.randn(d) * float(u_scale))
        self.v = nn.Parameter(torch.randn(d) * float(v_scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_eff = self.w + (self.u * self.v)
        return x @ w_eff

    def get_weights(self) -> torch.Tensor:
        return (self.w.detach() + (self.u.detach() * self.v.detach())).clone()



# --- Parallel mixture with scalar gates ---
class ParallelScalarGatedFCSpindleNetwork(nn.Module):
    r"""
    Parallel mixture of FC and spindle with scalar nonnegative gates:

        logits = u1^2 (w^T x) + u2^2 ( (u ⊙ v)^T x )

    where u1, u2 are learnable scalars. Squaring keeps the gates nonnegative.
    """

    def __init__(
        self,
        n_features: int,
        *,
        w_scale: float = 1e-1,
        u_scale: float = 1e-1,
        v_scale: float = 1e-1,
        gate1_scale: float = 1.0,
        gate2_scale: float = 1.0,
    ):
        super().__init__()
        d = int(n_features)
        self.w = nn.Parameter(torch.randn(d) * float(w_scale))
        self.u = nn.Parameter(torch.randn(d) * float(u_scale))
        self.v = nn.Parameter(torch.randn(d) * float(v_scale))
        self.gate1 = nn.Parameter(torch.randn(()) * float(gate1_scale))  # scalar
        self.gate2 = nn.Parameter(torch.randn(()) * float(gate2_scale))  # scalar

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g1 = self.gate1**2
        g2 = self.gate2**2
        logits_fc = x @ self.w
        logits_sp = x @ (self.u * self.v)
        return g1 * logits_fc + g2 * logits_sp

    def get_weights(self) -> torch.Tensor:
        g1 = (self.gate1.detach() ** 2)
        g2 = (self.gate2.detach() ** 2)
        return (g1 * self.w.detach() + g2 * (self.u.detach() * self.v.detach())).clone()


# --- 3. Training Loop ---
def train_model(
    model,
    X,
    y_true_pm1,
    epochs=5000,
    lr=0.01,
    X_test=None,
    y_test_pm1=None,
    eval_every: int = 1,
):
    """Trains a model and records logistic loss and error. Optionally records test loss periodically."""
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    history = {"loss": [], "error": [], "test_loss": [], "test_epochs": []}

    for epoch in range(epochs):
        model.train()

        # Forward pass (train)
        logits = model(X)
        loss = F.softplus(-y_true_pm1 * logits).mean()

        # Backward and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Record metrics
        history["loss"].append(loss.item())

        # Calculate classification error (train)
        preds = (logits > 0.0).float() * 2 - 1  # Predictions in {-1, 1}
        error = (preds != y_true_pm1).float().mean().item()
        history["error"].append(error)

        # Test loss
        if X_test is not None and y_test_pm1 is not None:
            do_eval = (eval_every <= 1) or (epoch % int(eval_every) == 0) or (epoch == epochs - 1)
            if do_eval:
                model.eval()
                with torch.no_grad():
                    logits_test = model(X_test)
                    test_loss = F.softplus(-y_test_pm1 * logits_test).mean().item()
                history["test_loss"].append(test_loss)
                history["test_epochs"].append(int(epoch))

    return history


# --- 4. Plotting ---
def plot_results(ds, excess_mean_by_model: Dict[str, np.ndarray], excess_sem_by_model: Dict[str, np.ndarray], out_path):
    colors = {
        "FC": "tab:blue",
        "Spindle": "gray",
        "Spindle-Full": "black",
        "Full-Spindle": "tab:green",
        "Spindle-Full-Spindle": "tab:orange",
        "Parallel-FC+Spindle": "tab:purple",
        "Parallel-ScalarGated": "tab:red",
    }
    display_names = {
        "FC": r"$w$ (logistic regression)",
        "Spindle": r"$u \odot v$",
        "Spindle-Full": r"$W$ then $(u \odot v)$",
        "Full-Spindle": r"$(u \odot v)$ then $w$",
        "Spindle-Full-Spindle": r"$(u \odot v)$ then $W$ then $(u_1 \odot v_1)$",
        "Parallel-FC+Spindle": r"$w + (u \odot v)$",
        "Parallel-ScalarGated": r"$u_1^2\langle w,x\rangle + u_2^2\langle u\odot v, x\rangle$",
    }
    plt.figure(figsize=(7.2, 4.6))
    # Stable legend ordering when multiple models are present
    for name in (
        "FC",
        "Spindle",
        "Spindle-Full",
        "Full-Spindle",
        "Spindle-Full-Spindle",
        "Parallel-FC+Spindle",
        "Parallel-ScalarGated",
    ):
        if name not in excess_mean_by_model:
            continue
        mean = excess_mean_by_model[name]
        sem = excess_sem_by_model[name]
        plt.errorbar(
            ds,
            mean,
            yerr=sem,
            fmt="-o",
            lw=2.2,
            ms=5.5,
            capsize=4,
            color=colors.get(name, None),
            label=display_names.get(name, name),
        )
    plt.xlabel("dimension d", fontsize=13)
    plt.ylabel("excess risk", fontsize=13)
    plt.xticks(fontsize=11)
    plt.yticks(fontsize=11)
    plt.grid(True, alpha=0.35)
    plt.legend(frameon=False, fontsize=11, loc="best")
    plt.tight_layout()

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=170)
    plt.close()
    print(f"✓ Saved excess-risk plot to {os.path.abspath(out_path)}")

def plot_train_val_curves_multi(
    train_losses_by_model: Dict[str, np.ndarray],
    val_losses_by_model: Dict[str, np.ndarray],
    out_path: str,
    *,
    d: Optional[int] = None,
    run_idx: Optional[int] = None,
    bayes: Optional[float] = None,
):
    colors = {
        "FC": "tab:blue",
        "Spindle": "gray",
        "Spindle-Full": "black",
        "Full-Spindle": "tab:green",
        "Spindle-Full-Spindle": "tab:orange",
        "Parallel-FC+Spindle": "tab:purple",
        "Parallel-ScalarGated": "tab:red",
    }
    display_names = {
        "FC": r"$w$ (logistic regression)",
        "Spindle": r"$u \odot v$",
        "Spindle-Full": r"$W$ then $(u \odot v)$",
        "Full-Spindle": r"$(u \odot v)$ then $w$",
        "Spindle-Full-Spindle": r"$(u \odot v)$ then $W$ then $(u_1 \odot v_1)$",
        "Parallel-FC+Spindle": r"$w + (u \odot v)$",
        "Parallel-ScalarGated": r"$u_1^2\langle w,x\rangle + u_2^2\langle u\odot v, x\rangle$",
    }
    fig, axs = plt.subplots(2, 1, figsize=(7.2, 6.2), sharex=True)

    # Train
    ax = axs[0]
    for name, curve in train_losses_by_model.items():
        ax.plot(curve, lw=2.0, color=colors.get(name, None), label=display_names.get(name, name))
    ax.set_yscale("log")
    ax.set_ylabel("train logistic loss", fontsize=12)
    ax.grid(True, which="both", ls="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=10, ncol=1)

    # Test/val
    ax = axs[1]
    for name, curve in val_losses_by_model.items():
        ax.plot(curve, lw=2.0, color=colors.get(name, None), label=display_names.get(name, name))
    if bayes is not None:
        ax.axhline(float(bayes), color="k", ls="--", lw=1.8, alpha=0.8, label="Bayes (oracle)")
    ax.set_yscale("log")
    ax.set_xlabel("epoch", fontsize=12)
    ax.set_ylabel("test logistic loss", fontsize=12)
    ax.grid(True, which="both", ls="--", alpha=0.35)

    if d is not None and run_idx is not None:
        fig.suptitle(f"d={d}, run={run_idx}", fontsize=13)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=170)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Excess risk vs dimension d for sparse logistic regression variants.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        choices=[
            "FC",
            "Spindle",
            "Spindle-Full",
            "Full-Spindle",
            "Spindle-Full-Spindle",
            "Parallel-FC+Spindle",
            "Parallel-ScalarGated",
        ],
        help=(
            "Which architectures to run (default: run all). Choices: "
            '"FC", "Spindle", "Spindle-Full", "Full-Spindle", "Spindle-Full-Spindle", '
            '"Parallel-FC+Spindle", "Parallel-ScalarGated".'
        ),
    )
    parser.add_argument(
        "--plot_only",
        action="store_true",
        help="Only re-plot from a saved .npz file (no training will run).",
    )
    parser.add_argument(
        "--npz",
        type=str,
        default="",
        help="Path to the saved .npz file. If omitted with --plot_only, uses the most recent misc/excess_risk_vs_d_*.npz.",
    )
    parser.add_argument(
        "--out_fig",
        type=str,
        default="",
        help="Output path for the figure. If omitted, uses the .npz path with .png extension.",
    )
    args = parser.parse_args()

    # --- Configuration ---
    N_TRAIN = DEFAULT_N_TRAIN
    N_TEST = DEFAULT_N_TEST
    DS = list(DEFAULT_DS)
    RUNS = DEFAULT_RUNS
    EPOCHS = DEFAULT_EPOCHS
    LEARNING_RATE = DEFAULT_LEARNING_RATE
    SPARSITY = DEFAULT_SPARSITY
    # Compute device (CPU is extremely slow for d=500/1000 with dense W).
    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # Evaluate test loss every K epochs (huge speedup when N_TEST is large).
    EVAL_EVERY = DEFAULT_EVAL_EVERY
    # Choose which architectures to run.
    # Default is all available models unless --models is provided.
    MODELS_TO_RUN = (
        args.models
        if (args.models is not None and len(args.models) > 0)
        else [
            "FC",
            "Spindle",
            "Spindle-Full",
            "Full-Spindle",
            "Spindle-Full-Spindle",
            "Parallel-FC+Spindle",
            "Parallel-ScalarGated",
        ]
    )

    OUT_DIR = os.path.join(os.path.dirname(__file__), "misc")
    tag = "_".join([m.replace("-", "").replace(" ", "") for m in MODELS_TO_RUN]).lower()
    OUT_FIG = os.path.join(OUT_DIR, f"excess_risk_vs_d_{tag}.png")
    OUT_NPZ = os.path.join(OUT_DIR, f"excess_risk_vs_d_{tag}.npz")
    CURVES_DIR = os.path.join(OUT_DIR, f"excess_risk_vs_d_{tag}_curves")

    # --- Plot-only (from saved .npz) ---
    if args.plot_only:
        npz_path = args.npz.strip()
        if not npz_path:
            candidates = sorted(
                glob.glob(os.path.join(OUT_DIR, "excess_risk_vs_d_*.npz")),
                key=lambda p: os.path.getmtime(p),
            )
            if not candidates:
                raise FileNotFoundError(f"No .npz files found under {OUT_DIR}")
            npz_path = candidates[-1]

        out_fig = args.out_fig.strip()
        if not out_fig:
            out_fig = os.path.splitext(npz_path)[0] + ".png"

        data = np.load(npz_path, allow_pickle=True)
        ds_arr = data["DS"]
        excess_mean_by_model = data["excess_mean_by_model"].item()
        excess_sem_by_model = data["excess_sem_by_model"].item()
        plot_results(ds_arr, excess_mean_by_model, excess_sem_by_model, out_fig)
        raise SystemExit(0)

    # Match naming in sparse_logistic_regression.py
    MODEL_FACTORIES_ALL = {
        "FC": lambda d: LogisticRegression(d),
        "Spindle": lambda d: SpindleNetwork(d, u_scale=0.0, v_scale=1e-4),
        # Use the class defaults for init scales.
        "Spindle-Full": lambda d: SpindleFullNetwork(d),
        "Full-Spindle": lambda d: FullSpindleNetwork(d),
        "Spindle-Full-Spindle": lambda d: SpindleFullSpindleNetwork(d),
        "Parallel-FC+Spindle": lambda d: ParallelFCSpindleNetwork(d),
        "Parallel-ScalarGated": lambda d: ParallelScalarGatedFCSpindleNetwork(d),
    }
    MODEL_FACTORIES = {k: MODEL_FACTORIES_ALL[k] for k in MODELS_TO_RUN}

    # --- Run Experiment ---
    # Randomness should come from the draw of the data. For non-convex parameterizations
    # we use a fixed initialization seed so init does not vary across runs.
    best_by_model_by_d = {name: {d: [] for d in DS} for name in MODEL_FACTORIES}
    best_epoch_by_model_by_d = {name: {d: [] for d in DS} for name in MODEL_FACTORIES}
    excess_by_model_by_d = {name: {d: [] for d in DS} for name in MODEL_FACTORIES}
    bayes_by_d = {d: [] for d in DS}

    for d in DS:
        for r in range(RUNS):
            seed = 12345 + 10_000 * r + d
            torch.manual_seed(seed)
            np.random.seed(seed)

            # Train and test sets (independent draws)
            Xtr, ytr_pm1, w_star = generate_sparse_data(N_TRAIN, d, SPARSITY)
            Xte, yte_pm1, w_star_te = generate_sparse_data(N_TEST, d, SPARSITY)
            Xtr, ytr_pm1, w_star = Xtr.to(DEVICE), ytr_pm1.to(DEVICE), w_star.to(DEVICE)
            Xte, yte_pm1 = Xte.to(DEVICE), yte_pm1.to(DEVICE)

            # Bayes risk estimate: population risk at the true oracle w*
            # (estimated on a large test set)
            with torch.no_grad():
                logits_star = Xte @ w_star
                bayes = F.softplus(-yte_pm1 * logits_star).mean().item()
            bayes_by_d[d].append(float(bayes))

            train_curves = {}
            val_curves = {}

            for mi, (model_name, make_model) in enumerate(MODEL_FACTORIES.items()):
                # Fixed init seed so init doesn't vary across runs (but can differ per-model deterministically).
                torch.manual_seed(999 + mi)
                model = make_model(d)
                # Convex baseline: force deterministic zero init.
                if isinstance(model, LogisticRegression):
                    with torch.no_grad():
                        model.linear.weight.zero_()
                model = model.to(DEVICE)

                hist = train_model(
                    model,
                    Xtr,
                    ytr_pm1,
                    epochs=EPOCHS,
                    lr=LEARNING_RATE,
                    X_test=Xte,
                    y_test_pm1=yte_pm1,
                    eval_every=EVAL_EVERY,
                )

                test_losses = np.array(hist["test_loss"], dtype=np.float64)
                best_idx = int(test_losses.argmin())
                best = float(test_losses[best_idx])
                best_epoch = int(np.array(hist["test_epochs"], dtype=np.int64)[best_idx])
                excess = float(best - bayes)

                best_by_model_by_d[model_name][d].append(best)
                best_epoch_by_model_by_d[model_name][d].append(best_epoch)
                excess_by_model_by_d[model_name][d].append(excess)
                train_curves[model_name] = np.array(hist["loss"], dtype=np.float64)
                # Plot test curve at the evaluation epochs (sparser if EVAL_EVERY>1)
                val_curves[model_name] = test_losses

                print(
                    f"[d={d:4d} run={r} {model_name}] bayes={bayes:.6f}  best={best:.6f} "
                    f"(epoch {best_epoch})  excess={excess:.6f}"
                )

            # Per-run curve plot overlay (train + test/val for all models)
            curve_path = os.path.join(CURVES_DIR, f"loss_curves_d{d}_run{r}.png")
            plot_train_val_curves_multi(train_curves, val_curves, curve_path, d=d, run_idx=r, bayes=bayes)

        # Per-d summary (after RUNS independent data draws)
        by_arr = np.array(bayes_by_d[d], dtype=np.float64)
        by_mean_d = float(by_arr.mean()) if by_arr.size else float("nan")
        msg = f"[d={d:4d} summary] bayes_mean={by_mean_d:.6f}"
        for model_name in MODEL_FACTORIES:
            ex_arr = np.array(excess_by_model_by_d[model_name][d], dtype=np.float64)
            ex_mean_d = float(ex_arr.mean()) if ex_arr.size else float("nan")
            ex_sem_d = float(ex_arr.std(ddof=1) / np.sqrt(ex_arr.size)) if ex_arr.size > 1 else 0.0
            msg += f"  {model_name}: excess_mean={ex_mean_d:.6f}±{ex_sem_d:.6f}"
        print(msg)

    # Aggregate
    ds_arr = np.array(DS, dtype=np.int64)
    excess_mean_by_model = {
        model_name: np.array([np.mean(excess_by_model_by_d[model_name][d]) for d in DS], dtype=np.float64)
        for model_name in MODEL_FACTORIES
    }
    excess_std_by_model = {
        model_name: np.array(
            [np.std(excess_by_model_by_d[model_name][d], ddof=1) if RUNS > 1 else 0.0 for d in DS],
            dtype=np.float64,
        )
        for model_name in MODEL_FACTORIES
    }
    excess_sem_by_model = {
        model_name: (excess_std_by_model[model_name] / np.sqrt(RUNS) if RUNS > 1 else excess_std_by_model[model_name])
        for model_name in MODEL_FACTORIES
    }

    os.makedirs(OUT_DIR, exist_ok=True)
    np.savez(
        OUT_NPZ,
        DS=ds_arr,
        bayes_by_d=bayes_by_d,
        best_by_model_by_d=best_by_model_by_d,
        best_epoch_by_model_by_d=best_epoch_by_model_by_d,
        excess_mean_by_model=excess_mean_by_model,
        excess_sem_by_model=excess_sem_by_model,
        excess_by_model_by_d=excess_by_model_by_d,
        N_TRAIN=N_TRAIN,
        N_TEST=N_TEST,
        RUNS=RUNS,
        EPOCHS=EPOCHS,
        LEARNING_RATE=LEARNING_RATE,
        SPARSITY=SPARSITY,
    )
    print(f"✓ Saved results to {os.path.abspath(OUT_NPZ)}")

    plot_results(ds_arr, excess_mean_by_model, excess_sem_by_model, OUT_FIG)

    # Plot link families (diagnostic)
    plot_link_functions_and_derivatives(
        out_path=os.path.join(os.path.dirname(__file__), "figures", "link_functions_and_derivatives.png"),
        alphas=(0.5, 1.0, 2.0),
        beta=0.0,
    )


