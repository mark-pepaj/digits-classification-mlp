import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay


def plot_history(history, save_path=None):
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(history["train_loss"], color="tab:blue", label="Train loss")
    ax.plot(history["train_acc"], color="tab:orange", label="Train accuracy")

    if history["val_loss"]:
        ax.plot(history["val_loss"], color="tab:blue",   linestyle="--", label="Validation loss")
        ax.plot(history["val_acc"],  color="tab:orange", linestyle="--", label="Validation accuracy")

    ax.set(title="Training history", xlabel="Epoch", ylabel="Loss / accuracy")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    if save_path:
        print(f"training history saved to {save_path}")
        fig.savefig(save_path)
    else:
        plt.show()

def plot_confusion_matrix(cm, save_path=None):
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay(cm).plot(ax=ax, cmap="Blues")
    ax.set_title("Test confusion matrix")
    fig.tight_layout()

    if save_path:
        print(f"confusion matrix saved to {save_path}")
        fig.savefig(save_path)
    else:
        plt.show()
