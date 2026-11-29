import json
import os
import urllib.request
from torch.utils.data import Dataset
import tiktoken
import torch


# Instalando o 
# Feito para integrar com dataloader mas pode funcionar com ferramente individual também
# Aqui usuamos sozinha para testar e verificar se opera de forma correta
def download_and_load_file(file_path, url):
    if not os.path.exists(file_path):
        with urllib.request.urlopen(url) as response:
            text_data = response.read().decode("utf-8")
        with open(file_path, "w", encoding="utf-8") as file:
            file.write(text_data)
    else:
        with open(file_path, "r", encoding="utf-8") as file:
            text_data = file.read()
    with open(file_path, "r") as file:
        data = json.load(file)
    return data


file_path = "instruction-data.json"
url = (
    "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch"
    "/main/ch07/01_main-chapter-code/instruction-data.json"
)
data = download_and_load_file(file_path, url)
# A lista de dados que carregamos no formato JSON tem 1100 entradas de instruções de econjunto de dados
print("Number of entries:", len(data))

# Observar uma das entradas
# As entradas são python objetos dicionarios que contém uma (instrução, entrada, saida) 
print("Example entry:\n", data[50])

# Outro exemplo
# As vezes o input pode estar avzio e fine-tuning envolve treinar o modelo em um dataset que input-output sejam pares
print("Another example entry:\n", data[999])

# Converte as entradas em lista de dados no estilo Alpaca (formato de entrada)
# Pega um dicionario entry e constroi uma string formatada
def format_input(entry):
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )

    input_text = (
        f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""
    )
    return instruction_text + input_text

# Testar dataset de entrada [50]
model_input = format_input(data[50])
desired_response = f"\n\n### Response:\n{data[50]['output']}"
print(model_input + desired_response)

# Percebe-se qie o format_input pula a seção Input se estiver vazia
model_input = format_input(data[999])
desired_response = f"\n\n### Response:\n{data[999]['output']}"
print(model_input + desired_response)

# Dividir o dataset em treino, validação e teste
train_portion = int(len(data) * 0.85) # Usa 85% treino
test_portion = int(len(data) * 0.1) # Usa 10% teste
val_portion = len(data) - train_portion - test_portion # Usa 5% validação
train_data = data[:train_portion]
test_data = data[train_portion:train_portion + test_portion]
val_data = data[train_portion + test_portion:]
print("Training set length:", len(train_data))
print("Validation set length:", len(val_data))
print("Test set length:", len(test_data))

# Implementa o dataset de instrução
# Formata e pré-tokeniza todos os exemplos de instrução e resposta do JSON
class InstructionDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data
        self.encoded_texts = []
        for entry in data:
            instruction_plus_input = format_input(entry)
            response_text = f"\n\n### Response:\n{entry['output']}"
            full_text = instruction_plus_input + response_text
            self.encoded_texts.append(
                tokenizer.encode(full_text)
            )

    def __getitem__(self, index):
        return self.encoded_texts[index]

    def __len__(self):
        return len(self.data)

# Queremos acelerar treino atarves da coleta de exemplos de treino multiplos em um lote
# Usamos o ID token especial de endoftext (50256)
tokenizer = tiktoken.get_encoding("gpt2")
print(tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"}))

# Processo de preenchimento com função collate customizada
def custom_collate_draft_1(
    batch,
    pad_token_id=50256,
    device="cpu"
):
    # Acha a maior sequencia no lote
    batch_max_length = max(len(item)+1 for item in batch)
    inputs_lst = []
    # Preenche e prepara as entradas
    for item in batch:
        new_item = item.copy()
        new_item += [pad_token_id]
        padded = (
            new_item + [pad_token_id] *
            (batch_max_length - len(new_item))
        )
        # Remove extra preenchimento token que foi adicionado antes
        inputs = torch.tensor(padded[:-1])
        inputs_lst.append(inputs)
    # Converte a lista de entradas em um tensor e tranfere para o dispositivo 
    inputs_tensor = torch.stack(inputs_lst).to(device)
    return inputs_tensor

# Testar em 3 entradas que queremos carregar no lote com mesmo comprimento
inputs_1 = [0, 1, 2, 3, 4]
inputs_2 = [5, 6]
inputs_3 = [7, 8, 9]
batch = (
    inputs_1,
    inputs_2,
    inputs_3
)
print(custom_collate_draft_1(batch))

# Collate função atualizada
# Gera o token IDs alvo a partir dos token IDs de entrada
def custom_collate_draft_2(
    batch,
    pad_token_id=50256,
    device="cpu"
):
    batch_max_length = max(len(item)+1 for item in batch)
    inputs_lst, targets_lst = [], []
    for item in batch:
        new_item = item.copy()
        new_item += [pad_token_id]
        padded = (
            new_item + [pad_token_id] *
            (batch_max_length - len(new_item))
        )
        # Trunca o ultimo token das entradas
        inputs = torch.tensor(padded[:-1])
        # Muda +1 para a direita para alvos
        targets = torch.tensor(padded[1:])
        inputs_lst.append(inputs)
        targets_lst.append(targets)
    inputs_tensor = torch.stack(inputs_lst).to(device)
    targets_tensor = torch.stack(targets_lst).to(device)
    return inputs_tensor, targets_tensor


inputs, targets = custom_collate_draft_2(batch)
# Entradas
print(inputs)
# Alvos
print(targets)

# Substituimos os tokens de preenchimento na lista de alvos pelo valor -100
# O numero funciona com marcação que faz o calculo de perda ignorar esse preenchimento
# Assim o modelo só aprende com o texto real
def custom_collate_fn(
    batch,
    pad_token_id=50256,
    ignore_index=-100,
    allowed_max_length=None,
    device="cpu"
):
    # Sequencia de preenchimento do mesmo tamanho que a maior do lote
    batch_max_length = max(len(item)+1 for item in batch)
    inputs_lst, targets_lst = [], []
    for item in batch:
        new_item = item.copy()
        new_item += [pad_token_id]

        padded = (
            new_item + [pad_token_id] *
            (batch_max_length - len(new_item))
        )
        inputs = torch.tensor(padded[:-1])
        targets = torch.tensor(padded[1:])
        # Troca todos os tokens de preenchimento menos o primeiro
        mask = targets == pad_token_id
        indices = torch.nonzero(mask).squeeze()
        if indices.numel() > 1:
            targets[indices[1:]] = ignore_index
        # Opcionalmente trunca a sequencia maxima de comprimento
        if allowed_max_length is not None:
            inputs = inputs[:allowed_max_length]
            targets = targets[:allowed_max_length]
        inputs_lst.append(inputs)
        targets_lst.append(targets)
    inputs_tensor = torch.stack(inputs_lst).to(device)
    targets_tensor = torch.stack(targets_lst).to(device)
    return inputs_tensor, targets_tensor

# Testando ver se está funcionando a função de forma correta
inputs, targets = custom_collate_fn(batch)
# Entradas
print(inputs)
# Alvos
print(targets)
# Vimos que alterou a target list inseriu o token ID -100

# Lógica por trás desse ajuste
""" logits_1 = torch.tensor(
    # Predição 1 token
    [[-1.0, 1.0],
    # Predição 2 token
    [-0.5, 1.5]]
)
# Calcula croos entropy perda
targets_1 = torch.tensor([0, 1]) # Correct token indices to generate
loss_1 = torch.nn.functional.cross_entropy(logits_1, targets_1)
print(loss_1)

# Adiciona token ID especial afeta o calculo da loss
logits_2 = torch.tensor(
    [[-1.0, 1.0],
    [-0.5, 1.5],
    [-0.5, 1.5]]
)
targets_2 = torch.tensor([0, 1, 1])
loss_2 = torch.nn.functional.cross_entropy(logits_2, targets_2)
print(loss_2) 

# Substitui 3 token ID com -100 (resultado identico a loss que calculamos primeiro)
# Ou seja, cross entropy ignorou o terceiro ID
targets_3 = torch.tensor([0, 1, -100])
loss_3 = torch.nn.functional.cross_entropy(logits_2, targets_3)
print(loss_3)
print("loss_1 == loss_3:", loss_1 == loss_3) """

# OBS: Ainda queremos manter o 50256 apesar de ignorarmos o -100
# porque ajuda a LLM aprender a gerar endoftext tokens