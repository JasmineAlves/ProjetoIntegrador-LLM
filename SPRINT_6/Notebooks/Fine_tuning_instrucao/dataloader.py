import torch
from SPRINT_6.Notebooks.Fine_tuning_instrucao.dataset import custom_collate_fn, InstructionDataset, val_data, tokenizer, test_data, train_data
from functools import partial
from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Escolhe GPU/CPU
customized_collate_fn = partial(
    custom_collate_fn,
    device=device,
    allowed_max_length=1024 # Trunca para não passar da sequencia mais longa suportada pelo gpt2
)

# Inicialização dos data loaders
# entrega os dados em pacotes prontos para o modelo estudar
num_workers = 0
batch_size = 8

torch.manual_seed(123)

train_dataset = InstructionDataset(train_data, tokenizer)
train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    collate_fn=customized_collate_fn, # iguala tamanho da sequencia (-100)
    shuffle=True, # Embaralha os exemplos a cada volta
    drop_last=True, # Descarta ultimo lote se tiver menos que 8 exemplos
    num_workers=num_workers
)

# Aqui não faz drop nem embaralhamento
val_dataset = InstructionDataset(val_data, tokenizer)
val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    collate_fn=customized_collate_fn,
    shuffle=False,
    drop_last=False,
    num_workers=num_workers
)

test_dataset = InstructionDataset(test_data, tokenizer)
test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    collate_fn=customized_collate_fn,
    shuffle=False,
    drop_last=False,
    num_workers=num_workers
)

# Dimensões de entrada e lotes alvos no treino
print("Train loader:")
for inputs, targets in train_loader:
  # ([numero de lotes, numero de tokens em cada exemplo])
  print(inputs.shape, targets.shape)