import matplotlib.pyplot as plt
from pathlib import Path
import torch
from SPRINT_6.Notebooks.Fine_tuning_classificacao.data_loaders import val_loader, train_loader, test_loader
from SPRINT_6.Notebooks.Fine_tuning_classificacao.camada_classificacao import model, device, calc_accuracy_loader

BASE_DIR = Path(__file__).resolve().parent
checkpoint = torch.load(
    BASE_DIR / "spam_classifier_todo_modelo.pth",
    map_location=device,
    weights_only=True
)

# Recupera métricas salvas no .pth
train_losses = checkpoint["train_losses"]
val_losses = checkpoint["val_losses"]
train_accs = checkpoint["train_accs"]
val_accs = checkpoint["val_accs"]
examples_seen = checkpoint["examples_seen"]
num_epochs = 5

# Carrega os pesos treinados no modelo
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()


# Curvas de perda
# É possível observar que o modelo esta aprendendo bem, sem indicação de overfitting
def plot_values(
    epochs_seen, examples_seen, train_values, val_values,
    label="loss"):
    fig, ax1 = plt.subplots(figsize=(5, 3))

    ax1.plot(epochs_seen, train_values, label=f"Training {label}")
    ax1.plot(
        epochs_seen, val_values, linestyle="-.",
        label=f"Validation {label}"
    )
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel(label.capitalize())
    ax1.legend()

    ax2 = ax1.twiny()
    ax2.plot(examples_seen, train_values, alpha=0)
    ax2.set_xlabel("Examples seen")
    fig.tight_layout()
    plt.savefig(f"{label}-plot.pdf")
    plt.show()


epochs_tensor = torch.linspace(0, num_epochs, len(train_losses))
examples_seen_tensor = torch.linspace(0, examples_seen, len(train_losses))
plot_values(epochs_tensor, examples_seen_tensor, train_losses, val_losses)


# Acuracia da classificação
# Modelo alcança  acuracidade relativamente alta em treino e validação depois de 4/5 epochs
# Ele não da overfit nos dados de treino muito
epochs_tensor = torch.linspace(0, num_epochs, len(train_accs))
examples_seen_tensor = torch.linspace(0, examples_seen, len(train_accs))
plot_values(
    epochs_tensor, examples_seen_tensor, train_accs, val_accs,
    label="accuracy"
)

# Nossas estimações de treino e validação na performance são abseadas em 5 lotes para eficiencia durante treino

# Calcular metricas de performance para treino, validação e teste (não define-se o eval_iter)
train_accuracy = calc_accuracy_loader(train_loader, model, device)
val_accuracy = calc_accuracy_loader(val_loader, model, device)
test_accuracy = calc_accuracy_loader(test_loader, model, device)
print(f"Training accuracy: {train_accuracy*100:.2f}%")
print(f"Validation accuracy: {val_accuracy*100:.2f}%")
print(f"Test accuracy: {test_accuracy*100:.2f}%")

print(f"Loss final treino: {train_losses[-1]:.3f}")
print(f"Loss final validação: {val_losses[-1]:.3f}")