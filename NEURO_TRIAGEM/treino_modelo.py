import time
from pathlib import Path
import pandas as pd
import tiktoken
import torch
from torch.utils.data import Dataset, DataLoader


from src.gpt_download import download_and_load_gpt2
from SPRINT_5.Notebooks.inicializacao_modelo import GPTModel
from src.carregador_pesos import load_weights_into_gpt

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dados_neurologia_8classes"
CHECKPOINT_PATH = BASE_DIR / "neurologia_8classes.pth"
GPT2_MODELS_DIR = BASE_DIR / "gpt2"  # a pasta gpt2/124M

NUM_CLASSES = 8
MAX_LENGTH = 192
BATCH_SIZE = 8
NUM_EPOCHS = 5
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 0.1

ID_TO_LABEL = {
    0: "Epilepsy",
    1: "Parkinson's Disease",
    2: "Alzheimer's Disease",
    3: "Migraine",
    4: "Stroke",
    5: "Multiple Sclerosis",
    6: "Glioblastoma",
    7: "Meningitis",
}

BASE_CONFIG = {
    "vocab_size": 50257,
    "context_length": 1024,
    "drop_rate": 0.0,
    "qkv_bias": True,
    "emb_dim": 768,
    "n_layers": 12,
    "n_heads": 12,
}


class NeurologyDataset(Dataset):
    def __init__(self, csv_file, tokenizer, max_length=192, pad_token_id=50256):
        self.data = pd.read_csv(csv_file)
        self.max_length = max_length
        self.encoded_texts = []

        for text in self.data["Text"]:
            tokens = tokenizer.encode(str(text))[:max_length]
            tokens += [pad_token_id] * (max_length - len(tokens))
            self.encoded_texts.append(tokens)

    def __getitem__(self, index):
        encoded = self.encoded_texts[index]
        label = int(self.data.iloc[index]["Label"])
        return (
            torch.tensor(encoded, dtype=torch.long),
            torch.tensor(label, dtype=torch.long),
        )

    def __len__(self):
        return len(self.data)


def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    logits = model(input_batch)[:, -1, :]
    return torch.nn.functional.cross_entropy(logits, target_batch)


def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0.0
    if len(data_loader) == 0:
        return float("nan")
    num_batches = len(data_loader) if num_batches is None else min(num_batches, len(data_loader))

    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i >= num_batches:
            break
        loss = calc_loss_batch(input_batch, target_batch, model, device)
        total_loss += loss.item()
    return total_loss / num_batches


def calc_accuracy_loader(data_loader, model, device, num_batches=None):
    model.eval()
    correct_predictions, num_examples = 0, 0
    num_batches = len(data_loader) if num_batches is None else min(num_batches, len(data_loader))

    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i >= num_batches:
            break
        input_batch, target_batch = input_batch.to(device), target_batch.to(device)
        with torch.no_grad():
            logits = model(input_batch)[:, -1, :]
        predicted_labels = torch.argmax(logits, dim=-1)
        num_examples += predicted_labels.shape[0]
        correct_predictions += (predicted_labels == target_batch).sum().item()

    return correct_predictions / num_examples


def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss


def train_classifier(
    model, train_loader, val_loader, optimizer, device, num_epochs, eval_freq, eval_iter
):
    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    examples_seen, global_step = 0, -1

    for epoch in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()

            examples_seen += input_batch.shape[0]
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                print(
                    f"Ep {epoch+1} (Step {global_step:06d}): "
                    f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}"
                )

        train_acc = calc_accuracy_loader(train_loader, model, device, num_batches=eval_iter)
        val_acc = calc_accuracy_loader(val_loader, model, device, num_batches=eval_iter)
        print(
            f"--> Fim Ep {epoch+1} | "
            f"Acurácia treino (amostra): {train_acc*100:.2f}% | "
            f"Acurácia validação (amostra): {val_acc*100:.2f}%"
        )
        train_accs.append(train_acc)
        val_accs.append(val_acc)

    return train_losses, val_losses, train_accs, val_accs, examples_seen


def main():
    torch.manual_seed(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo em uso: {device}")

    # 1. Tokenizador e DataLoaders
    tokenizer = tiktoken.get_encoding("gpt2")
    train_dataset = NeurologyDataset(DATA_DIR / "train.csv", tokenizer, MAX_LENGTH)
    val_dataset = NeurologyDataset(DATA_DIR / "validation.csv", tokenizer, MAX_LENGTH)
    test_dataset = NeurologyDataset(DATA_DIR / "test.csv", tokenizer, MAX_LENGTH)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False, num_workers=0)

    print(f"Lotes -> Treino: {len(train_loader)} | Validação: {len(val_loader)} | Teste: {len(test_loader)}")

    # 2. Carrega GPT-2 Small (124M) pré-treinado
    settings, params = download_and_load_gpt2(model_size="124M", models_dir=str(GPT2_MODELS_DIR))
    model = GPTModel(BASE_CONFIG)
    load_weights_into_gpt(model, params)

    # 3. Congela o modelo e substitui a cabeça para 8 classes (Ajuste Parcial)
    for param in model.parameters():
        param.requires_grad = False

    torch.manual_seed(123)
    model.out_head = torch.nn.Linear(in_features=BASE_CONFIG["emb_dim"], out_features=NUM_CLASSES)

    # Descongela apenas último bloco Transformer, normalização final e out_head
    for param in model.trf_blocks[-1].parameters():
        param.requires_grad = True
    for param in model.final_norm.parameters():
        param.requires_grad = True

    model.to(device)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Parâmetros treináveis: {trainable_params:,} de {total_params:,} ({trainable_params/total_params*100:.2f}%)")

    # 4. Métricas ANTES do fine-tuning (para a tabela Antes vs. Depois)
    print("\n--- Avaliação ANTES do Fine-Tuning (amostra de 10 lotes) ---")
    with torch.no_grad():
        init_train_acc = calc_accuracy_loader(train_loader, model, device, num_batches=10)
        init_val_acc = calc_accuracy_loader(val_loader, model, device, num_batches=10)
        init_test_acc = calc_accuracy_loader(test_loader, model, device, num_batches=10)
        init_train_loss = calc_loss_loader(train_loader, model, device, num_batches=10)
        init_val_loss = calc_loss_loader(val_loader, model, device, num_batches=10)
        init_test_loss = calc_loss_loader(test_loader, model, device, num_batches=10)

    print(f"Acurácia inicial -> Treino: {init_train_acc*100:.2f}% | Val: {init_val_acc*100:.2f}% | Teste: {init_test_acc*100:.2f}%")
    print(f"Loss inicial     -> Treino: {init_train_loss:.3f} | Val: {init_val_loss:.3f} | Teste: {init_test_loss:.3f}\n")

    # 5. Treinamento
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    start_time = time.time()
    train_losses, val_losses, train_accs, val_accs, examples_seen = train_classifier(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=NUM_EPOCHS,
        eval_freq=50,
        eval_iter=5,
    )
    elapsed_min = (time.time() - start_time) / 60
    print(f"\nTreinamento concluído em {elapsed_min:.2f} minutos.")

    # 6. Avaliação final COMPLETA (todos os lotes)
    print("\n--- Avaliação FINAL (datasets completos) ---")
    final_train_acc = calc_accuracy_loader(train_loader, model, device)
    final_val_acc = calc_accuracy_loader(val_loader, model, device)
    final_test_acc = calc_accuracy_loader(test_loader, model, device)

    print(f"Acurácia final Treino:    {final_train_acc*100:.2f}%")
    print(f"Acurácia final Validação: {final_val_acc*100:.2f}%")
    print(f"Acurácia final Teste:     {final_test_acc*100:.2f}%")

    # 7. Salva checkpoint completo para gráficos, matriz de confusão e testes
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "base_config": BASE_CONFIG,
            "num_classes": NUM_CLASSES,
            "max_length": MAX_LENGTH,
            "id_to_label": ID_TO_LABEL,
            "train_losses": train_losses,
            "val_losses": val_losses,
            "train_accs": train_accs,
            "val_accs": val_accs,
            "examples_seen": examples_seen,
            "num_epochs": NUM_EPOCHS,
            "training_time_min": elapsed_min,
            "initial_metrics": {
                "train_acc": init_train_acc,
                "val_acc": init_val_acc,
                "test_acc": init_test_acc,
                "train_loss": init_train_loss,
                "val_loss": init_val_loss,
                "test_loss": init_test_loss,
            },
            "final_metrics": {
                "train_acc": final_train_acc,
                "val_acc": final_val_acc,
                "test_acc": final_test_acc,
            },
        },
        CHECKPOINT_PATH,
    )
    print(f"\nCheckpoint salvo com sucesso em: {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()