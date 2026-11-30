from pathlib import Path
import torch
from SPRINT_5.Notebooks.fluxo_treinamento import plot_losses

BASE_DIR = Path(__file__).resolve().parent

# Carrega as métricas salvas no .pth (usa CPU mesmo, pois são só listas de números)
checkpoint = torch.load(
    BASE_DIR / "gpt2-medium355M-sft.pth",
    map_location="cpu",
    weights_only=True
)

train_losses = checkpoint["train_losses"]
val_losses = checkpoint["val_losses"]
tokens_seen = checkpoint["tokens_seen"]
num_epochs = 2


# Mostra que o modelo melhora bastante ao longo do processo tanto nos dados de treino quanto nos de validação
epochs_tensor = torch.linspace(0, num_epochs, len(train_losses))
plot_losses(epochs_tensor, tokens_seen, train_losses, val_losses)

# No início, a perda (loss) despenca rapidamente porque o modelo absorve logo os padrões principais do formato de instruções 
# Já na segunda época essa queda continua mas em um ritmo bem mais devagar 
# sinal de que o modelo está fazendo apenas os ajustes finos finais e estabilizando o que aprendeu