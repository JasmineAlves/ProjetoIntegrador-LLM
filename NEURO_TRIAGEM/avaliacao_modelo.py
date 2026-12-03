from pathlib import Path                        
import matplotlib.pyplot as plt                
import numpy as np                              
import pandas as pd                             
import tiktoken                                 
import torch                                   
from torch.utils.data import Dataset, DataLoader 
# Importa a arquitetura GPTModel implementada anteriormente no projeto
from SPRINT_5.Notebooks.inicializacao_modelo import GPTModel

BASE_DIR = Path(__file__).resolve().parent   # Pasta onde este script está salvo
DATA_DIR = BASE_DIR / "dados_neurologia_8classes"  # Pasta onde está o test.csv
CHECKPOINT_PATH = BASE_DIR / "neurologia_8classes_v2.pth" # Modelo V2 já treinado + histórico salvo
FIG_DIR = BASE_DIR / "figuras_neurologia_v2"  # Pasta onde os gráficos em PDF serão salvos
FIG_DIR.mkdir(exist_ok=True)   # Cria a pasta automaticamente se não existir

PAD_TOKEN_ID = 50256 # ID do token <|endoftext|>, usado como preenchimento (padding)
BATCH_SIZE = 8  # Quantidade de resumos avaliados por lote
SHORT_CROP_LEN = 35 # Tamanho usado para testar o desempenho com textos bem curtos (35 tokens)

# Paleta de cores roxa alinhada ao template visual do relatório no Overleaf
HEADER_PURPLE = "#4A148C"
ACCENT_PURPLE = "#8E24AA"

# Prepara o arquivo test.csv para avaliação
class NeurologyDatasetV2Eval(Dataset):

    def __init__(
        self,
        csv_file,
        tokenizer,
        max_length=192,
        pad_token_id=PAD_TOKEN_ID,
        fixed_crop_len=None,
    ):
        self.data = pd.read_csv(csv_file)
        self.max_length = max_length
        self.pad_token_id = pad_token_id
        self.fixed_crop_len = fixed_crop_len
        self.encoded_texts = []

        # Converte todos os textos do CSV em listas de tokens uma única vez
        for text in self.data["Text"]:
            tokens = tokenizer.encode(str(text))[:max_length]
            # Garante que nenhum texto fique completamente vazio
            self.encoded_texts.append(tokens if len(tokens) > 0 else [pad_token_id])

    def __getitem__(self, index):
        tokens = self.encoded_texts[index]

        # Aplica o corte fixo quando estamos avaliando o cenário de textos curtos (35 tokens)
        if self.fixed_crop_len is not None:
            tokens = tokens[: self.fixed_crop_len]

        # Completa o restante com PAD_TOKEN_ID para todos os itens do lote terem o mesmo tamanho
        valid_len = len(tokens)
        padded = tokens + [self.pad_token_id] * (self.max_length - valid_len)

        # Máscara binária: 1.0 para tokens reais do texto e 0.0 para posições de padding
        mask = [1.0] * valid_len + [0.0] * (self.max_length - valid_len)
        label = int(self.data.iloc[index]["Label"])

        return (
            torch.tensor(padded, dtype=torch.long),
            torch.tensor(mask, dtype=torch.float32),
            torch.tensor(label, dtype=torch.long),
        )

    def __len__(self):
        return len(self.data)


def get_pooled_logits(model, input_batch, mask_batch):
    """
    """
    logits = model(input_batch) # Saída bruta por posição: (B, T, 8)
    mask = mask_batch.unsqueeze(-1)  # Expande a máscara para alinhar com as 8 classes: (B, T, 1)
    summed = (logits * mask).sum(dim=1) # Zera o padding e soma os logits reais: (B, 8)
    counts = mask.sum(dim=1).clamp(min=1.0) # Conta quantos tokens reais cada resumo tem: (B, 1)
    return summed / counts # Média final dos logits por classe

# Plota a queda da função de perda (Cross-Entropy) ao longo das epochs
def plot_loss(train_losses, val_losses, num_epochs, save_path):
    
    # Distribui uniformemente os pontos medidos entre a época 0 e a época final
    epochs_axis = np.linspace(0, num_epochs, len(train_losses))

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.plot(epochs_axis, train_losses, label="Treinamento", color=HEADER_PURPLE, linewidth=2)
    ax.plot(epochs_axis, val_losses, label="Validação", color=ACCENT_PURPLE, linestyle="--", linewidth=2)

    # Linha de referência: perda teórica de um classificador aleatório com 8 classes = ln(8) = 2,08
    ax.axhline(np.log(8), color="gray", linestyle=":", linewidth=1.2, label="Baseline aleatório ln(8) ≈ 2,08")

    ax.set_xlabel("Épocas")
    ax.set_ylabel("Perda (Cross-Entropy Loss)")
    ax.set_title("Evolução da Perda — Neurologia V2 (Masked Mean Pooling)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)  # Fecha a figura para liberar memória

# Plota a evolução da acurácia percentual ao final de cada epoch
def plot_accuracy(train_accs, val_accs, num_epochs, save_path):
    
    epochs_axis = np.arange(1, len(train_accs) + 1)

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.plot(
        epochs_axis, [a * 100 for a in train_accs],
        marker="o", label="Treinamento (amostra)", color=HEADER_PURPLE, linewidth=2,
    )
    ax.plot(
        epochs_axis, [a * 100 for a in val_accs],
        marker="s", label="Validação (amostra)", color=ACCENT_PURPLE, linestyle="--", linewidth=2,
    )

    # Linha de referência, chute aleatório em 8 classes balanceadas = 1/8 = 12,5%
    ax.axhline(12.5, color="gray", linestyle=":", linewidth=1.2, label="Chute aleatório (12,5%)")

    ax.set_xticks(epochs_axis)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Épocas")
    ax.set_ylabel("Acurácia (%)")
    ax.set_title("Evolução da Acurácia por Época — Neurologia V2 (8 Classes)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)

#  Desenha a Matriz de Confusão
def plot_confusion_matrix(cm, class_names, title, save_path):
   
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
        title=title,
    )
    # Inclina os nomes no eixo X para não sobrepor um ao outro
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

    # Define um limiar para trocar a cor do número (branco em células escuras, preto nas claras)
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


# Passa todo o conjunto de teste pelo modelo, preenche a Matriz de Confusão 8x8
# salva o gráfico em PDF e imprime Precisão, Revocação e F1-Score de cada doença
def evaluate_and_report(model, data_loader, class_names, device, section_title, cm_title, cm_path):
    
    num_classes = len(class_names)
    cm = np.zeros((num_classes, num_classes), dtype=int)

    # Inferência sem cálculo de gradientes (mais rápida e sem alterar pesos)
    with torch.no_grad():
        for input_batch, mask_batch, target_batch in data_loader:
            input_batch = input_batch.to(device)
            mask_batch = mask_batch.to(device)

            logits = get_pooled_logits(model, input_batch, mask_batch)
            preds = torch.argmax(logits, dim=-1).cpu().numpy() # Classe prevista (maior logit)
            targets = target_batch.numpy() # Classe real do CSV

            # Incrementa a célula (real, previsto) da matriz de confusão
            for t, p in zip(targets, preds):
                cm[t, p] += 1

    # Salva a figura da matriz de confusão em PDF
    plot_confusion_matrix(cm, class_names, cm_title, cm_path)

    # Imprime o cabeçalho da tabela no terminal
    print("\n" + "=" * 72)
    print(section_title)
    print("=" * 72)
    print(f"{'Classe':<22} {'Precisão':>10} {'Revocação':>10} {'F1-Score':>10} {'Suporte':>10}")
    print("-" * 72)

    precisions, recalls, f1s = [], [], []
    for i, name in enumerate(class_names):
        tp = cm[i, i]                # Verdadeiros Positivos (acertos dessa doença)
        fp = cm[:, i].sum() - tp     # Falsos Positivos (outras doenças previstas como esta)
        fn = cm[i, :].sum() - tp     # Falsos Negativos (casos desta doença previstos como outra)
        support = cm[i, :].sum()     # Total real de resumos dessa doença no teste

        # Precisão: de tudo que o modelo disse ser a doença X, quanto realmente era X?
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        # Revocação (Recall): de todos os casos reais de X, quantos o modelo encontrou?
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        # F1-Score: média harmônica entre Precisão e Revocação
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        print(f"{name:<22} {prec*100:>9.2f}% {rec*100:>9.2f}% {f1*100:>9.2f}% {support:>10d}")

    # Acurácia global = soma da diagonal principal (total de acertos) / total de exemplos
    total_acc = np.trace(cm) / cm.sum()
    print("-" * 72)
    print(
        f"{'Macro Média':<22} {np.mean(precisions)*100:>9.2f}% "
        f"{np.mean(recalls)*100:>9.2f}% {np.mean(f1s)*100:>9.2f}% {cm.sum():>10d}"
    )
    print(f"{'Acurácia Global':<22} {total_acc*100:>9.2f}%")
    print("=" * 72)


def main():
    # Verifica se o arquivo .pth treinado existe antes de prosseguir
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint V2 não encontrado: {CHECKPOINT_PATH}\n"
            "Execute primeiro o script treinar_neurologia_v2.py."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Carrega o dicionário salvo no treinamento (pesos, configurações e histórico de métricas)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)

    base_config = checkpoint["base_config"]
    num_classes = checkpoint["num_classes"]
    max_length = checkpoint["max_length"]
    id_to_label = {int(k): v for k, v in checkpoint["id_to_label"].items()}
    class_names = [id_to_label[i] for i in range(num_classes)]

    # Imprime o resumo das métricas registradas durante o treinamento V2
    init_m = checkpoint["initial_metrics"]
    final_m = checkpoint["final_metrics"]
    print("=" * 72)
    print("RESUMO DO TREINAMENTO V2 (MASKED MEAN POOLING + RANDOM CROPPING)")
    print("=" * 72)
    print(f"Tempo total de treinamento: {checkpoint['training_time_min']:.2f} minutos")
    print(
        f"Acurácia INICIAL -> Treino: {init_m['train_acc']*100:.2f}% | "
        f"Val: {init_m['val_acc']*100:.2f}% | Teste: {init_m['test_acc']*100:.2f}%"
    )
    print(
        f"Loss INICIAL     -> Treino: {init_m['train_loss']:.3f} | "
        f"Val: {init_m['val_loss']:.3f} | Teste: {init_m['test_loss']:.3f}"
    )
    print(
        f"Loss FINAL       -> Treino: {checkpoint['train_losses'][-1]:.3f} | "
        f"Val: {checkpoint['val_losses'][-1]:.3f}"
    )
    print(
        f"Acurácia FINAL   -> Treino: {final_m['train_acc']*100:.2f}% | "
        f"Val: {final_m['val_acc']*100:.2f}% | "
        f"Teste (192 tok): {final_m['test_acc']*100:.2f}%"
    )
    if "test_short_acc" in final_m:
        print(f"Acurácia Teste Curto ({SHORT_CROP_LEN} tok): {final_m['test_short_acc']*100:.2f}%")

    # Geera os gráficos de evolução da Perda e da Acurácia a partir do histórico do .pth
    plot_loss(
        checkpoint["train_losses"],
        checkpoint["val_losses"],
        checkpoint["num_epochs"],
        FIG_DIR / "loss-neurologia-v2.pdf",
    )
    plot_accuracy(
        checkpoint["train_accs"],
        checkpoint["val_accs"],
        checkpoint["num_epochs"],
        FIG_DIR / "accuracy-neurologia-v2.pdf",
    )

    # Reconstrói a arquitetura do GPT-2 com cabeça de 8 classes e aplica os pesos treinados
    model = GPTModel(base_config)
    model.out_head = torch.nn.Linear(base_config["emb_dim"], num_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()  # Modo de avaliação 

    tokenizer = tiktoken.get_encoding("gpt2")

    # Cenário A: Avalia o modelo nos resumos completos do teste (até 192 tokens)
    test_full_dataset = NeurologyDatasetV2Eval(
        DATA_DIR / "test.csv", tokenizer, max_length=max_length, fixed_crop_len=None
    )
    test_full_loader = DataLoader(test_full_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print("\nAvaliando conjunto de teste (resumos completos e trechos curtos)...")
    evaluate_and_report(
        model=model,
        data_loader=test_full_loader,
        class_names=class_names,
        device=device,
        section_title="TESTE V2 — RESUMOS COMPLETOS (ATÉ 192 TOKENS)",
        cm_title="Matriz de Confusão V2 — Resumos Completos (568 textos)",
        cm_path=FIG_DIR / "matriz-confusao-neurologia-v2.pdf",
    )

    # Cenário B: Avalia o mesmo conjunto de teste truncado em apenas 35 tokens
    test_short_dataset = NeurologyDatasetV2Eval(
        DATA_DIR / "test.csv", tokenizer, max_length=max_length, fixed_crop_len=SHORT_CROP_LEN
    )
    test_short_loader = DataLoader(test_short_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    evaluate_and_report(
        model=model,
        data_loader=test_short_loader,
        class_names=class_names,
        device=device,
        section_title=f"TESTE V2 — TRECHOS CURTOS ({SHORT_CROP_LEN} TOKENS)",
        cm_title=f"Matriz de Confusão V2 — Trechos Curtos ({SHORT_CROP_LEN} tokens)",
        cm_path=FIG_DIR / "matriz-confusao-curto-neurologia-v2.pdf",
    )

    print(f"\nPDFs da V2 salvos com sucesso em: {FIG_DIR}")


# Executa main() apenas quando este arquivo for rodado diretamente
if __name__ == "__main__":
    main()