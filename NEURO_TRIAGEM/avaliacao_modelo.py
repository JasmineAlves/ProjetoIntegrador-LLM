from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tiktoken
import torch
from torch.utils.data import Dataset, DataLoader
from SPRINT_5.Notebooks.inicializacao_modelo import GPTModel

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dados_neurologia_8classes"
CHECKPOINT_PATH = BASE_DIR / "neurologia_8classes.pth"
FIG_DIR = BASE_DIR / "figuras_neurologia"
FIG_DIR.mkdir(exist_ok=True)

PAD_TOKEN_ID = 50256
BATCH_SIZE = 8

# Cores alinhadas 
HEADER_PURPLE = "#4A148C"
ACCENT_PURPLE = "#8E24AA"


class NeurologyDataset(Dataset):
    def __init__(self, csv_file, tokenizer, max_length=192, pad_token_id=PAD_TOKEN_ID):
        self.data = pd.read_csv(csv_file)
        self.encoded_texts = []
        for text in self.data["Text"]:
            tokens = tokenizer.encode(str(text))[:max_length]
            tokens += [pad_token_id] * (max_length - len(tokens))
            self.encoded_texts.append(tokens)

    def __getitem__(self, index):
        return (
            torch.tensor(self.encoded_texts[index], dtype=torch.long),
            torch.tensor(int(self.data.iloc[index]["Label"]), dtype=torch.long),
        )

    def __len__(self):
        return len(self.data)


def plot_loss(train_losses, val_losses, num_epochs, save_path):
    epochs_axis = np.linspace(0, num_epochs, len(train_losses))

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.plot(epochs_axis, train_losses, label="Treinamento", color=HEADER_PURPLE, linewidth=2)
    ax.plot(epochs_axis, val_losses, label="Validação", color=ACCENT_PURPLE, linestyle="--", linewidth=2)
    ax.axhline(np.log(8), color="gray", linestyle=":", linewidth=1.2, label="Baseline aleatório ln(8) ≈ 2,08")

    ax.set_xlabel("Épocas")
    ax.set_ylabel("Perda (Cross-Entropy Loss)")
    ax.set_title("Evolução da Perda — Classificador de Neurologia (8 Classes)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_accuracy(train_accs, val_accs, num_epochs, save_path):
    epochs_axis = np.arange(1, len(train_accs) + 1)

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.plot(epochs_axis, [a * 100 for a in train_accs], marker="o", label="Treinamento (amostra)", color=HEADER_PURPLE, linewidth=2)
    ax.plot(epochs_axis, [a * 100 for a in val_accs], marker="s", label="Validação (amostra)", color=ACCENT_PURPLE, linestyle="--", linewidth=2)
    ax.axhline(12.5, color="gray", linestyle=":", linewidth=1.2, label="Chute aleatório (12,5%)")

    ax.set_xticks(epochs_axis)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Épocas")
    ax.set_ylabel("Acurácia (%)")
    ax.set_title("Evolução da Acurácia por Época (8 Classes)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_confusion_matrix(cm, class_names, save_path):
    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Purples")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="Classe Real",
        xlabel="Classe Prevista",
        title="Matriz de Confusão no Conjunto de Teste (560 resumos)",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, f"{cm[i, j]}",
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=10,
                fontweight="bold" if i == j else "normal",
            )

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def main():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint não encontrado: {CHECKPOINT_PATH}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)

    base_config = checkpoint["base_config"]
    num_classes = checkpoint["num_classes"]
    max_length = checkpoint["max_length"]
    id_to_label = {int(k): v for k, v in checkpoint["id_to_label"].items()}
    class_names = [id_to_label[i] for i in range(num_classes)]

    # Exibe resumo salvo no checkpoint (pronto para as tabelas do Overleaf)
    init_m = checkpoint["initial_metrics"]
    final_m = checkpoint["final_metrics"]
    print("=" * 72)
    print("RESUMO DO TREINAMENTO (SALVO NO CHECKPOINT)")
    print("=" * 72)
    print(f"Tempo total de treinamento: {checkpoint['training_time_min']:.2f} minutos")
    print(f"Acurácia INICIAL -> Treino: {init_m['train_acc']*100:.2f}% | Val: {init_m['val_acc']*100:.2f}% | Teste: {init_m['test_acc']*100:.2f}%")
    print(f"Loss INICIAL     -> Treino: {init_m['train_loss']:.3f} | Val: {init_m['val_loss']:.3f} | Teste: {init_m['test_loss']:.3f}")
    print(f"Loss FINAL       -> Treino: {checkpoint['train_losses'][-1]:.3f} | Val: {checkpoint['val_losses'][-1]:.3f}")
    print(f"Acurácia FINAL   -> Treino: {final_m['train_acc']*100:.2f}% | Val: {final_m['val_acc']*100:.2f}% | Teste: {final_m['test_acc']*100:.2f}%")

    # Gera gráficos de Perda e Acurácia
    plot_loss(checkpoint["train_losses"], checkpoint["val_losses"], checkpoint["num_epochs"], FIG_DIR / "loss-neurologia.pdf")
    plot_accuracy(checkpoint["train_accs"], checkpoint["val_accs"], checkpoint["num_epochs"], FIG_DIR / "accuracy-neurologia.pdf")

    # Avalia predições no conjunto de teste completo para Matriz de Confusão e F1
    model = GPTModel(base_config)
    model.out_head = torch.nn.Linear(base_config["emb_dim"], num_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    tokenizer = tiktoken.get_encoding("gpt2")
    test_dataset = NeurologyDataset(DATA_DIR / "test.csv", tokenizer, max_length=max_length)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    cm = np.zeros((num_classes, num_classes), dtype=int)
    print("\nCalculando Matriz de Confusão e métricas no conjunto de teste...")

    with torch.no_grad():
        for input_batch, target_batch in test_loader:
            input_batch = input_batch.to(device)
            logits = model(input_batch)[:, -1, :]
            preds = torch.argmax(logits, dim=-1).cpu().numpy()
            targets = target_batch.numpy()
            for t, p in zip(targets, preds):
                cm[t, p] += 1

    plot_confusion_matrix(cm, class_names, FIG_DIR / "matriz-confusao-neurologia.pdf")

    # Relatório por classe (Precisão, Revocação e F1-Score)
    print("\n" + "=" * 72)
    print(f"{'Classe':<22} {'Precisão':>10} {'Revocação':>10} {'F1-Score':>10} {'Suporte':>10}")
    print("-" * 72)

    precisions, recalls, f1s = [], [], []
    for i, name in enumerate(class_names):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        support = cm[i, :].sum()

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        print(f"{name:<22} {prec*100:>9.2f}% {rec*100:>9.2f}% {f1*100:>9.2f}% {support:>10d}")

    total_acc = np.trace(cm) / cm.sum()
    print("-" * 72)
    print(f"{'Macro Média':<22} {np.mean(precisions)*100:>9.2f}% {np.mean(recalls)*100:>9.2f}% {np.mean(f1s)*100:>9.2f}% {cm.sum():>10d}")
    print(f"{'Acurácia Global Teste':<22} {total_acc*100:>9.2f}%")
    print("=" * 72)
    print(f"\nPDFs salvos com sucesso em: {FIG_DIR}")


if __name__ == "__main__":
    main()