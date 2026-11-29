from torch.utils.data import DataLoader
import torch
from SPRINT_6.Notebooks.Fine_tuning_classificacao.spam_dataset_class import train_dataset, val_dataset, test_dataset

#3 Encapsula os 3 conjuntos de dados (train, val e test) em dataloaders
# Organizam as mensagens em lotes pra alimentar o modelo durante treino e validação

# Intrui pytorch carregar os dados no processo principal, evita erros de multiprocessamento e sobrecarga
num_workers = 0
# Cada lote tera 8mensagens por vez
batch_size = 8
# Seed aleatoria para treino ser reproduzivel
torch.manual_seed(123)

train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=batch_size,
    # Embaralha ordem das mensagens a cada passagem pelo dataset (epoch), evita decorar
    shuffle=True,
    num_workers=num_workers,
    # Descarta ultimo lote caso fique incompleto,e vita oscilação
    drop_last=True,
)

# Sem embaralhamento porque é validação e treino
# Mantem ultimo lote para que todas as mensagens sejam avaliadas
val_loader = DataLoader(
    dataset=val_dataset,
    batch_size=batch_size,
    num_workers=num_workers,
    drop_last=False,
)

test_loader = DataLoader(
    dataset=test_dataset,
    batch_size=batch_size,
    num_workers=num_workers,
    drop_last=False,
)

# Garantir que os dataloaders estão funcionando
# Mostra dimensão do tensor no ultimo batch
for input_batch, target_batch in train_loader:
 pass
# 8 exemplos de treinamento com 120 tokens cada
print("Input batch dimensions:", input_batch.shape)
print("Label batch dimensions", target_batch.shape)

# Numero total de lotes em cada dataset
print(f"{len(train_loader)} training batches") # 130
print(f"{len(val_loader)} validation batches") # 19
print(f"{len(test_loader)} test batches") # 38

