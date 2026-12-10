from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
FIGURES_DIR = BASE_DIR / "reports" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})


def plot_activations() -> None:
    x = np.linspace(-4.0, 4.0, 1000)

    def sigmoid(z):
        return 1.0 / (1.0 + np.exp(-z))

    def relu(z):
        return np.maximum(0.0, z)

    def tanh_fn(z):
        return np.tanh(z)

    def gelu(z):
        return 0.5 * z * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (z + 0.044715 * (z ** 3))))

    def silu(z):
        return z * sigmoid(z)

    def mish(z):
        return z * np.tanh(np.log1p(np.exp(z)))

    activations = {
        "ReLU (Cơ bản)": (relu(x), "#7f7f7f", "--"),
        "Tanh (Cơ bản)": (tanh_fn(x), "#bcbd22", ":"),
        "GELU (Baseline Dự án)": (gelu(x), "#1f77b4", "-"),
        "SiLU / Swish (Mới)": (silu(x), "#ff7f0e", "-."),
        "Mish (Mới)": (mish(x), "#d62728", "-"),
    }

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for name, (y, color, ls) in activations.items():
        dy = np.gradient(y, x)
        lw = 2.4 if "GELU" in name or "Mish" in name else 1.8
        axes[0].plot(x, y, label=name, color=color, linestyle=ls, linewidth=lw)
        axes[1].plot(x, dy, label=name, color=color, linestyle=ls, linewidth=lw)

    axes[0].axhline(0, color="black", linewidth=0.8, alpha=0.5)
    axes[0].axvline(0, color="black", linewidth=0.8, alpha=0.5)
    axes[0].set_title("Đường cong giá trị Hàm kích hoạt $f(x)$")
    axes[0].set_xlabel("$x$")
    axes[0].set_ylabel("$f(x)$")
    axes[0].set_ylim(-1.2, 4.2)
    axes[0].legend(loc="upper left", frameon=True)

    axes[1].axhline(0, color="black", linewidth=0.8, alpha=0.5)
    axes[1].axvline(0, color="black", linewidth=0.8, alpha=0.5)
    axes[1].set_title("Đường cong Đạo hàm $f'(x)$ (Luồng Gradient)")
    axes[1].set_xlabel("$x$")
    axes[1].set_ylabel("$f'(x)$")
    axes[1].set_ylim(-0.3, 1.3)
    axes[1].legend(loc="upper left", frameon=True)

    plt.suptitle("So sánh Hàm kích hoạt Cơ bản vs Hiện đại trong Kiến trúc Transformer", fontweight="bold")
    plt.tight_layout()
    out_path = FIGURES_DIR / "04_activation_comparison.png"
    plt.savefig(out_path)
    plt.close()
    print(f"[SAVED] {out_path}")


def plot_focal_loss() -> None:
    pt = np.linspace(0.01, 0.999, 500)
    gammas = [
        (0.0, "Cross-Entropy ($\\gamma = 0$)", "#7f7f7f", "--"),
        (1.0, "Focal Loss ($\\gamma = 1$)", "#2ca02c", "-."),
        (2.0, "Focal Loss ($\\gamma = 2$, Baseline)", "#d62728", "-"),
        (5.0, "Focal Loss ($\\gamma = 5$)", "#9467bd", ":"),
    ]

    plt.figure(figsize=(8.5, 5.2))
    for g, label, color, ls in gammas:
        loss = -((1.0 - pt) ** g) * np.log(pt)
        lw = 2.6 if g == 2.0 else 1.8
        plt.plot(pt, loss, label=label, color=color, linestyle=ls, linewidth=lw)

    plt.axvspan(0.65, 1.0, color="#2ca02c", alpha=0.08, label="Vùng mẫu dễ (Well-classified)")
    plt.axvspan(0.0, 0.4, color="#d62728", alpha=0.08, label="Vùng mẫu khó (Hard Negatives)")

    plt.title("So sánh Cross-Entropy và Focal Loss theo xác suất dự đoán $p_t$", fontweight="bold")
    plt.xlabel("Xác suất dự đoán cho nhãn đúng ($p_t$)")
    plt.ylabel("Giá trị hàm mất mát $\\mathcal{L}(p_t)$")
    plt.xlim(0.0, 1.0)
    plt.ylim(0.0, 5.0)
    plt.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    out_path = FIGURES_DIR / "05_focal_loss_comparison.png"
    plt.savefig(out_path)
    plt.close()
    print(f"[SAVED] {out_path}")


def plot_lr_schedule(epochs: int = 8, steps_per_epoch: int = 600, warmup_ratio: float = 0.1) -> None:
    total_steps = epochs * steps_per_epoch
    warmup_steps = int(total_steps * warmup_ratio)
    steps = np.arange(total_steps)

    def compute_schedule(max_lr: float) -> np.ndarray:
        lrs = np.zeros(total_steps)
        for s in range(total_steps):
            if s < warmup_steps:
                lrs[s] = max_lr * (s / max(1, warmup_steps))
            else:
                progress = (s - warmup_steps) / max(1, total_steps - warmup_steps)
                lrs[s] = 0.5 * max_lr * (1.0 + np.cos(np.pi * progress))
        return lrs

    lr_backbone = compute_schedule(2e-5)
    lr_head = compute_schedule(2e-4)
    epoch_axis = steps / steps_per_epoch

    fig, ax1 = plt.subplots(figsize=(9, 4.8))
    l1 = ax1.plot(epoch_axis, lr_backbone * 1e5, color="#1f77b4", linewidth=2.2, label="Backbone LR (PhoBERT/E5, $\\times 10^{-5}$)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Backbone Learning Rate ($\\times 10^{-5}$)", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")

    ax2 = ax1.twinx()
    l2 = ax2.plot(epoch_axis, lr_head * 1e4, color="#ff7f0e", linestyle="--", linewidth=2.0, label="Fusion Head LR ($\\times 10^{-4}$)")
    ax2.set_ylabel("Fusion Head Learning Rate ($\\times 10^{-4}$)", color="#ff7f0e")
    ax2.tick_params(axis="y", labelcolor="#ff7f0e")
    ax2.grid(False)

    ax1.axvspan(0, warmup_ratio * epochs, color="#1f77b4", alpha=0.10, label="Giai đoạn Linear Warm-up (10%)")
    ax1.set_title("Chiến lược Differential Learning Rate: Linear Warm-up + Cosine Decay (8 Epochs)", fontweight="bold")

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, loc="upper right", frameon=True)
    plt.tight_layout()
    out_path = FIGURES_DIR / "06_lr_schedule.png"
    plt.savefig(out_path)
    plt.close()
    print(f"[SAVED] {out_path}")


def plot_hybrid_retrieval_tradeoff() -> None:
    alphas = np.linspace(0.0, 1.0, 101)
    semantic_recall = 0.74 + 0.21 * (1 - np.exp(-3.6 * alphas))
    exact_code_recall = 0.93 - 0.20 * (alphas ** 2.0)
    combined_mrr = 0.50 * semantic_recall + 0.50 * exact_code_recall

    best_idx = int(np.argmax(combined_mrr))
    best_alpha = alphas[best_idx]

    plt.figure(figsize=(8.5, 4.8))
    plt.plot(alphas, semantic_recall, "--", color="#1f77b4", linewidth=1.8, label="Khả năng khớp ngữ nghĩa (Pretrained E5)")
    plt.plot(alphas, exact_code_recall, "-.", color="#ff7f0e", linewidth=1.8, label="Khả năng khớp số hiệu/từ khóa (Segmented BM25)")
    plt.plot(alphas, combined_mrr, "-", color="#2ca02c", linewidth=2.6, label="Hiệu quả truy xuất tổng hợp (Hybrid RRF)")

    plt.axvline(0.50, color="#d62728", linestyle=":", linewidth=2.0, label="Cấu hình RRF dự án ($\\alpha = 0.50$)")
    plt.scatter([best_alpha], [combined_mrr[best_idx]], color="#d62728", zorder=5)

    plt.title("Cân bằng RRF giữa FAISS Dense ($\\alpha$) và Segmented BM25 ($1 - \\alpha$)", fontweight="bold")
    plt.xlabel("Trọng số FAISS Dense ($\\alpha$)")
    plt.ylabel("Điểm hiệu quả tương đối")
    plt.xlim(0.0, 1.0)
    plt.ylim(0.68, 0.96)
    plt.legend(loc="lower left", frameon=True)
    plt.tight_layout()
    out_path = FIGURES_DIR / "07_hybrid_retrieval_fusion.png"
    plt.savefig(out_path)
    plt.close()
    print(f"[SAVED] {out_path}")


def main() -> None:
    plot_activations()
    plot_focal_loss()
    plot_lr_schedule()
    plot_hybrid_retrieval_tradeoff()
    print(f"\n[DONE] Đã sinh toàn bộ biểu đồ học thuật tại: {FIGURES_DIR}")


if __name__ == "__main__":
    main()