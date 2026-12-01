import torch
import time
from SPRINT_6.Notebooks.Fine_tuning_classificacao.camada_classificacao import calc_loss_batch, calc_accuracy_loader, calc_loss_loader, device
from SPRINT_6.Notebooks.Fine_tuning_classificacao.inicializacao_modelo import model
from SPRINT_6.Notebooks.Fine_tuning_classificacao.data_loaders import val_loader, train_loader
from SPRINT_6.Notebooks.Fine_tuning_classificacao.dataset import BASE_DIR
from SPRINT_6.Notebooks.Fine_tuning_classificacao.endoftext import tokenizer

# Mesma função do fluxo_treinamento da SPRINT_5
def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(
            train_loader, model, device, num_batches=eval_iter
        )
        val_loss = calc_loss_loader(
            val_loader, model, device, num_batches=eval_iter
        )
    model.train()
    return train_loss, val_loss


# Afinando modelo para classificar spam
def train_classifier_simple(
    model, train_loader, val_loader, optimizer, device,
    num_epochs, eval_freq, eval_iter):
    # Inicializa com lista para pegar losses e exemplo ja vistos
    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    examples_seen, global_step = 0, -1
    for epoch in range(num_epochs):
        # Modelo em modo d etreinamento
        model.train()
        for input_batch, target_batch in train_loader:
            # Reseta gradientes loss o batch anterior
            optimizer.zero_grad()
            loss = calc_loss_batch(
                input_batch, target_batch, model, device
            )
            # Calcula gradientes de loss
            loss.backward()
            # Atualiza os pesos do modelo usando os gradientes de loss
            optimizer.step()
            # Pega exemplos ao inves de tokens
            examples_seen += input_batch.shape[0]
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, "
                      f"Val loss {val_loss:.3f}"
                )
        # Calcula acuracia depois de cada epoch
        train_accuracy = calc_accuracy_loader(
            train_loader, model, device, num_batches=eval_iter
        )
        val_accuracy = calc_accuracy_loader(
            val_loader, model, device, num_batches=eval_iter
        )
        print(f"Training accuracy: {train_accuracy*100:.2f}% | ", end="")
        print(f"Validation accuracy: {val_accuracy*100:.2f}%")
        train_accs.append(train_accuracy)
        val_accs.append(val_accuracy)
    return train_losses, val_losses, train_accs, val_accs, examples_seen


if __name__ == "__main__":
    # Inicialização do otimizador, numero de epochs treinaveis
    start_time = time.time()
    torch.manual_seed(123)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.1)
    num_epochs = 5
    train_losses, val_losses, train_accs, val_accs, examples_seen = \
        train_classifier_simple(
            model, train_loader, val_loader, optimizer, device,
            num_epochs=num_epochs, eval_freq=50,
            eval_iter=5
        )


   
    
    end_time = time.time()
    execution_time_minutes = (end_time - start_time) / 60
    print(f"Training completed in {execution_time_minutes:.2f} minutes.")

    # Salva os pesos do modelo + todo o histórico do treinamento
    caminho_arquivo = BASE_DIR / "spam_classifier_todo_modelo.pth"
    torch.save({
            "model_state_dict": model.state_dict(),
            "train_losses": train_losses,
            "val_losses": val_losses,
            "train_accs": train_accs,
            "val_accs": val_accs,
            "examples_seen": examples_seen,
    }, caminho_arquivo)
    print(f"Modelo e métricas salvos em: {caminho_arquivo}")

