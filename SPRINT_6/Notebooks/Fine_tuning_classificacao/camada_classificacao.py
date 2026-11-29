import torch
from SPRINT_6.Notebooks.Fine_tuning_classificacao.inicializacao_modelo import model
from SPRINT_6.Notebooks.Fine_tuning_classificacao.inicializacao_modelo import BASE_CONFIG
from SPRINT_6.Notebooks.Fine_tuning_classificacao.endoftext import tokenizer
from SPRINT_6.Notebooks.Fine_tuning_classificacao.data_loaders import test_loader, val_loader, train_loader


torch.manual_seed(123)
# spam=1 ham=0
num_classes = 2

# Adicionando camada de classificação
model.out_head = torch.nn.Linear(
    # Usamos 768 como no modelo gpt2-small para deixar o codigo mais geral
    # Assim podemos usar o mesmo codigo pra trabalhar com modelos gpt-2 maiores
    in_features=BASE_CONFIG["emb_dim"],
    out_features=num_classes
)

# requires_gra=True porque é a unica camada no modelo que sera atualizada durante treino
for param in model.trf_blocks[-1].parameters():
  param.requires_grad = True
for param in model.final_norm.parameters():
  param.requires_grad = True
# Liberam o último bloco Transformer e a camada de normalização final para serem ajustados durante o treinamento
# trabalhando em conjunto com a nova out_head

# Entretanto fine-tuning camadas adicionais pode melhorar evidentemente a performance de predisão do modelo


# Exemplo de texto igual ao anterior na inicializacao_modelo
inputs = tokenizer.encode("Do you have time")
inputs = torch.tensor(inputs).unsqueeze(0)
# Tensor de 4 tokens de entrada (codificação)
print("Inputs:", inputs) # [4 IDs tokens das palavras]
print("Inputs dimensions:", inputs.shape)  # [tamanho lote, numero de tokens]

# Passra os tokens pelo modelo
with torch.no_grad():
 outputs = model(inputs)
print("Outputs:\n", outputs)
# [1, 4, 2] o 2 seria anteriormente 50257 que é o tamanho do vocabulario, porem mudamos
# na ultima camada que tem só 2 agora (0/1)
print("Outputs dimensions:", outputs.shape)

# Não precisamo finetuning as 4 linahs de saida, focamos apenas em 1 token de saida (nesse caso o ultimo)
print("Last output token:", outputs[:, -1, :])

# Obtem o rotulo de classe
# probas = torch.softmax(outputs[:, -1, :], dim=-1)
# label = torch.argmax(probas)
# print("Class label:", label.item())

# Não precisa usar softmax porque ela converte as pontuações brutas em porcentagem
# como o objetivo é saber apenas a classe vencedora (0/1) oa rgmaz aplica comando direto nas saidas brutas
# Isso vai retornar o mesmo resultado
logits = outputs[:, -1, :]
label = torch.argmax(logits)
print("Class label:", label.item())

# Calculo da acuracidade da classificação
# Aplicamos codigo argmax predições em todos os exemplo do dataset e calculamos a proporção das predições corretas
def calc_accuracy_loader(data_loader, model, device, num_batches=None):
    model.eval()
    correct_predictions, num_examples = 0, 0

    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))

    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            input_batch = input_batch.to(device)
            target_batch = target_batch.to(device)

            with torch.no_grad():
                # Logits do ultimo token
                logits = model(input_batch)[:, -1, :]
            predicted_labels = torch.argmax(logits, dim=-1)

            num_examples += predicted_labels.shape[0]
            correct_predictions += (
                (predicted_labels == target_batch).sum().item()
            )
        else:
            break

    return correct_predictions / num_examples

# Usamos a função para determinar as acuracidades da classificação em varios datasets estimados em 10 batches
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

torch.manual_seed(123)

train_accuracy = calc_accuracy_loader(
  train_loader, model, device, num_batches=10
)
val_accuracy = calc_accuracy_loader(
  val_loader, model, device, num_batches=10
)
test_accuracy = calc_accuracy_loader(
  test_loader, model, device, num_batches=10
)

# São quase predições aleatorias (50% dos casos), para melhorar isso precisamos implemente finetuning
print(f"Training accuracy: {train_accuracy*100:.2f}%")
print(f"Validation accuracy: {val_accuracy*100:.2f}%")
print(f"Test accuracy: {test_accuracy*100:.2f}%")


# Função de perda a ser otimizada durante treinamento
# Usa-se
def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    # Logits do ultimo token de saída
    logits = model(input_batch)[:, -1, :] 
    loss = torch.nn.functional.cross_entropy(logits, target_batch)
    return loss

# Calcula a perda média (loss) de um conjunto de dados inteiro (ou amostra de batch) percorre
# o dataloader e soma erro de cada lote
def calc_loss_loader(data_loader, model, device, num_batches=None):
    # Somar o valor de perda em cada lote
    total_loss = 0.0
    #  Proteção contra divisão por 0
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        # Assegura que numero de batches não passe dos batches em dataloader
        num_batches = min(num_batches, len(data_loader))
    # Itera sobre os lotes numerando cada um
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            # Calcula perda do lote atual
            loss = calc_loss_batch(
                input_batch, target_batch, model, device
            )
            total_loss += loss.item()
        else:
            break
    # Perda média do conjunto
    return total_loss / num_batches

# Calcula a loss inicial do modelo nos conjubntos de treino, validação e teste antes de começar treinamento
# Baseline para medir quanto o modelo vai evoluir depois
# Tira gradiente por conta da eficiencia e porque não estamos treinando ainda
with torch.no_grad():
    train_loss = calc_loss_loader(
        train_loader, model, device, num_batches=5
    )
    val_loss = calc_loss_loader(val_loader, model, device, num_batches=5)
    test_loss = calc_loss_loader(test_loader, model, device, num_batches=5)

print(f"Training loss: {train_loss:.3f}")
print(f"Validation loss: {val_loss:.3f}")
print(f"Test loss: {test_loss:.3f}")