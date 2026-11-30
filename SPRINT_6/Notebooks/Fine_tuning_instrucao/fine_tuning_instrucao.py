from pathlib import Path
import torch
import time
from SPRINT_5.Notebooks.pretreinamento import calc_loss_loader
from SPRINT_6.Notebooks.Fine_tuning_instrucao.dataloader import val_loader, train_loader
from SPRINT_6.Notebooks.Fine_tuning_instrucao.dataset import format_input, val_data, test_data
from SPRINT_6.Notebooks.Fine_tuning_instrucao.download_modelo import model, BASE_CONFIG
from SPRINT_5.Notebooks.fluxo_treinamento import train_model_simple
from SPRINT_5.Notebooks.geracao_texto import generate
from SPRINT_5.Notebooks.text_idtoken import token_ids_to_text, text_to_token_ids
from SPRINT_6.Notebooks.Fine_tuning_classificacao.endoftext import tokenizer


BASE_DIR = Path(__file__).resolve().parent
checkpoint_path = BASE_DIR / "gpt2-medium355M-sft.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Se o treino já foi salvo antes, apenas carrega os pesos
if checkpoint_path.exists():
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    print("Checkpoint carregado! Pulando o treinamento...") # Para não ficar treinando toda vez que roda

# Caso contrário, roda o treino e salva
else:
    torch.manual_seed(123)
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=5)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=5)

    print("Training loss:", train_loss)
    print("Validation loss:", val_loss)

    start_time = time.time()
    torch.manual_seed(123)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.00005, weight_decay=0.1
    )
    num_epochs = 2

    train_losses, val_losses, tokens_seen = train_model_simple(
        model, train_loader, val_loader, optimizer, device,
        num_epochs=num_epochs, eval_freq=5, eval_iter=5,
        start_context=format_input(val_data[0]), tokenizer=tokenizer
    )
    end_time = time.time()
    execution_time_minutes = (end_time - start_time) / 60
    print(f"Training completed in {execution_time_minutes:.2f} minutes.")

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_losses": train_losses,
            "val_losses": val_losses,
            "tokens_seen": tokens_seen,
        },
        checkpoint_path
    )
    print("Modelo salvo com sucesso!")

# Coloca em modo de avaliação e testa nas 3 primeiras entradas
model.eval()
torch.manual_seed(123)

for entry in test_data[:3]:
    input_text = format_input(entry)
    token_ids = generate(
        model=model,
        idx=text_to_token_ids(input_text, tokenizer).to(device),
        max_new_tokens=256,
        context_size=BASE_CONFIG["context_length"],
        eos_id=50256
    )
    generated_text = token_ids_to_text(token_ids, tokenizer)

    response_text = (
        generated_text[len(input_text):]
        .replace("### Response:", "")
        .strip()
    )
    print(input_text)
    print(f"\nCorrect response:\n>> {entry['output']}")
    print(f"\nModel response:\n>> {response_text.strip()}")
    print("-----------------------------")