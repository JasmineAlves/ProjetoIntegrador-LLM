import random    
import time  # Mede o tempo total de treinamento em minutos
from pathlib import Path                
import pandas as pd  # Lê os arquivos CSV 
import tiktoken                        
import torch                            
from torch.utils.data import Dataset, DataLoader  # Organiza os dados em lotes
# Importações dos módulos do próprio projeto do livro (arquitetura GPT-2 e carregamento de pesos)
from src.gpt_download import download_and_load_gpt2
from SPRINT_5.Notebooks.inicializacao_modelo import GPTModel
from src.carregador_pesos import load_weights_into_gpt

# Caminho arquivos
BASE_DIR = Path(__file__).resolve().parent  # Pasta onde este script está salvo
DATA_DIR = BASE_DIR / "dados_neurologia_8classes" # Pasta com os CSVs do PubMed
CHECKPOINT_PATH = BASE_DIR / "neurologia_8classes_v2.pth" # Arquivo final onde o modelo será salvo
GPT2_MODELS_DIR = BASE_DIR / "gpt2" # Pasta onde ficam os pesos do GPT-2


NUM_CLASSES = 8         # Quantidade de doenças neurológicas classificadas
MAX_LENGTH = 192        # Tamanho máximo de cada texto em tokens 
PAD_TOKEN_ID = 50256    # ID do token <|endoftext|>, usado como preenchimento (padding)
BATCH_SIZE = 8          # Quantos textos a rede processa por vez em cada atualização de pesos
NUM_EPOCHS = 5          # Quantas vezes o modelo percorre todo o conjunto de treino
LEARNING_RATE = 1e-4    # Taxa de aprendizado 
WEIGHT_DECAY = 0.1      # Regularização do AdamW para evitar que os pesos cresçam demais

# Mapeamento do número da classe (usado pela rede) para o nome da doença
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

# Arquitetura padrão do GPT-2 small 124m
BASE_CONFIG = {
    "vocab_size": 50257,      
    "context_length": 1024,   
    "drop_rate": 0.1,         
    "qkv_bias": True,        
    "emb_dim": 768,           
    "n_layers": 12,          
    "n_heads": 12,            
}


#  Lê um arquivo CSV, converte cada resumo em tokens e devolve três tensores
class NeurologyDatasetV2(Dataset):

    def __init__(
        self,
        csv_file,
        tokenizer,
        max_length=192,
        pad_token_id=PAD_TOKEN_ID,
        random_crop=False,
        fixed_crop_len=None,
    ):
        self.data = pd.read_csv(csv_file)
        self.max_length = max_length
        self.pad_token_id = pad_token_id
        self.random_crop = random_crop          # Se True, recorta textos curtos aleatoriamente no treino
        self.fixed_crop_len = fixed_crop_len    # Se definido (35), corta todos os textos nesse tamanho

        # Tokeniza todos os textos uma única vez na memória (ainda sem padding)
        # Isso deixa o treino mais raapido e permite recrtar trechos diferentes a cada epoch
        self.encoded_texts = []
        for text in self.data["Text"]:
            tokens = tokenizer.encode(str(text))[:max_length]
            # Proteção caso algum texto venha vazio
            self.encoded_texts.append(tokens if len(tokens) > 0 else [pad_token_id])

    def __getitem__(self, index):
        tokens = self.encoded_texts[index]

        # Caso 1, avaliação controlada de textos curtos (primeiros 35 tokens)
        if self.fixed_crop_len is not None:
            tokens = tokens[: self.fixed_crop_len]

        # Caso 2: aumento de dados (Random Cropping) durante o treinamento
        # Em 50% das vezes, entrega um trecho curto (15 a 75 tokens) para ensinar
        # o modelo a diagnosticar tanto frases curtas quanto resumos inteiros
        elif self.random_crop and len(tokens) > 25 and random.random() < 0.5:
            crop_len = random.randint(15, min(75, len(tokens)))
            # Metade dos recortes começa do início do resumo a outra metade de um trecho aleatório
            start = 0 if random.random() < 0.5 else random.randint(0, len(tokens) - crop_len)
            tokens = tokens[start : start + crop_len]

        # Preenche o restante até max_length para todos os itens do lote terem o mesmo tamanho
        valid_len = len(tokens)
        padded = tokens + [self.pad_token_id] * (self.max_length - valid_len)

        # Máscara binária indica exatamente quais posições são texto real (1.0) e quais são vazias (0.0)
        mask = [1.0] * valid_len + [0.0] * (self.max_length - valid_len)
        label = int(self.data.iloc[index]["Label"])

        return (
            torch.tensor(padded, dtype=torch.long),
            torch.tensor(mask, dtype=torch.float32),
            torch.tensor(label, dtype=torch.long),
        )

    def __len__(self):
        return len(self.data)


# Masked Mean Pooling: em vez de ler só o último token, calcula a média das
# saídas (logits) de TODOS os tokens reais do textoo ignorando o padding
def get_pooled_logits(model, input_batch, mask_batch):

    logits = model(input_batch)  # Saída bruta para cada posição (lote, 192, 8)
    mask = mask_batch.unsqueeze(-1) # Ajusta a máscara para multiplicar cada classe (lote, 192, 1)
    summed = (logits * mask).sum(dim=1) # Zera o padding e soma os logits reais (lote, 8)
    counts = mask.sum(dim=1).clamp(min=1.0) # Conta quantos tokens reais cada texto tinha (lote, 1)
    return summed / counts # Divide a soma pela contagem = média real por classe


# Calcula o erro (Cross-Entropy Loss) para um unico lote de textos
def calc_loss_batch(input_batch, mask_batch, target_batch, model, device):
    
    input_batch = input_batch.to(device)
    mask_batch = mask_batch.to(device)
    target_batch = target_batch.to(device)

    logits = get_pooled_logits(model, input_batch, mask_batch)
    return torch.nn.functional.cross_entropy(logits, target_batch)


# Calcula a perda média sobre todo o DataLoader (ou apenas uma amostra de lotes)
def calc_loss_loader(data_loader, model, device, num_batches=None):
   
    total_loss = 0.0
    if len(data_loader) == 0:
        return float("nan")

    # Se num_batches for passado avalia só essa amostra para ganhar tempo
    num_batches = len(data_loader) if num_batches is None else min(num_batches, len(data_loader))

    for i, (input_batch, mask_batch, target_batch) in enumerate(data_loader):
        if i >= num_batches:
            break
        loss = calc_loss_batch(input_batch, mask_batch, target_batch, model, device)
        total_loss += loss.item()

    return total_loss / num_batches

# Calcula o percentual de acertos (acurácia) do modelo em um DataLoader
def calc_accuracy_loader(data_loader, model, device, num_batches=None):

    model.eval() # Desativa dropout para uma medição limpa
    correct_predictions, num_examples = 0, 0
    num_batches = len(data_loader) if num_batches is None else min(num_batches, len(data_loader))

    for i, (input_batch, mask_batch, target_batch) in enumerate(data_loader):
        if i >= num_batches:
            break

        input_batch = input_batch.to(device)
        mask_batch = mask_batch.to(device)
        target_batch = target_batch.to(device)

        # torch.no_grad() desliga o cálculo de gradientes (economiza memória e tempo)
        with torch.no_grad():
            logits = get_pooled_logits(model, input_batch, mask_batch)

        # Escolhe a classe (0 a 7) com maior pontuação para cada resumo do lote
        predicted_labels = torch.argmax(logits, dim=-1)
        num_examples += predicted_labels.shape[0]
        correct_predictions += (predicted_labels == target_batch).sum().item()

    return correct_predictions / num_examples


def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    """Pausa o treino brevemente para medir a perda em amostras de treino e validação."""
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()  # Reativa o modo de treinamento (reabilita dropout)
    return train_loss, val_loss


# Executa o ajuste fino por num_epochs épocas e registra o histórico de perdas 
# e acurácias para gerar os graficos depois
def train_classifier(
    model, train_loader, val_loader, optimizer, device, num_epochs, eval_freq, eval_iter
):
    
    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    examples_seen, global_step = 0, -1

    for epoch in range(num_epochs):
        model.train()  # Garante que a rede está em modo de treino

        for input_batch, mask_batch, target_batch in train_loader:
            optimizer.zero_grad()  # Zera gradientes acumulados do passo anterior
            loss = calc_loss_batch(input_batch, mask_batch, target_batch, model, device)  # 2. Calcula erro
            loss.backward()        # Retropropagação
            optimizer.step()       # Atualiza apenas os pesos descongelados

            examples_seen += input_batch.shape[0]
            global_step += 1

            # A cada eval_freq passos (50) imprime e salva as perdas de treino e validação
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

        # Ao final de cada época, mede a acurácia em uma amostra rápida de treino e validação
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
    # Fixa sementes aleatórias para tornar os resultados reproduzíveis
    random.seed(123)
    torch.manual_seed(123)

    # Usa placa de vídeo (GPU/CUDA) se disponível caso contrárioroda na CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo em uso: {device}")

    tokenizer = tiktoken.get_encoding("gpt2")

    # Criação dos Datasets:
    # Treino: usa recorte aleatório (random_crop=True) para aprender textos curtos e longos
    # Validação e Teste: avaliam resumos completos (até 192 tokens)
    # Teste Curto: avalia os mesmos resumos de teste truncados em apenas 35 tokens
    train_dataset = NeurologyDatasetV2(
        DATA_DIR / "train.csv", tokenizer, MAX_LENGTH, random_crop=True
    )
    val_dataset = NeurologyDatasetV2(
        DATA_DIR / "validation.csv", tokenizer, MAX_LENGTH, random_crop=False
    )
    test_dataset = NeurologyDatasetV2(
        DATA_DIR / "test.csv", tokenizer, MAX_LENGTH, random_crop=False
    )
    test_short_dataset = NeurologyDatasetV2(
        DATA_DIR / "test.csv", tokenizer, MAX_LENGTH, fixed_crop_len=35
    )

    # Agrupa os dados em lotes de 8 exemplos (embaralha apenas o conjunto de treino)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False, num_workers=0)
    test_short_loader = DataLoader(test_short_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False, num_workers=0)

    # Carrega os pesos pré-treinados do GPT-2 Small
    settings, params = download_and_load_gpt2(model_size="124M", models_dir=str(GPT2_MODELS_DIR))
    model = GPTModel(BASE_CONFIG)
    load_weights_into_gpt(model, params)

    # Adaptação arquitetural, primeiro congela todos os pesos pré-treinados para preservar o conhecimento de linguagem
    for param in model.parameters():
        param.requires_grad = False

    # Troca a camada final (50.257 palavras) por uma cabeça classificadora de 8 doenças
    # Nova camada já nascedescongelada 
    torch.manual_seed(123)
    model.out_head = torch.nn.Linear(in_features=BASE_CONFIG["emb_dim"], out_features=NUM_CLASSES)

    # Descongela os 2 últimos blocos transformer e a normalização final para aprender o domínio médico
    for block in model.trf_blocks[-2:]:
        for param in block.parameters():
            param.requires_grad = True
    for param in model.final_norm.parameters():
        param.requires_grad = True

    model.to(device)

    # Exibe quantos parâmetros serão efetivamente atualizados durante o treino
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Parâmetros treináveis: {trainable_params:,} de {total_params:,} ({trainable_params/total_params*100:.2f}%)")

    # Avaliação ANTES do treinamento
    print("\n--- Avaliação ANTES (amostra de 10 lotes) ---")
    with torch.no_grad():
        init_train_acc = calc_accuracy_loader(train_loader, model, device, num_batches=10)
        init_val_acc = calc_accuracy_loader(val_loader, model, device, num_batches=10)
        init_test_acc = calc_accuracy_loader(test_loader, model, device, num_batches=10)
        init_train_loss = calc_loss_loader(train_loader, model, device, num_batches=10)
        init_val_loss = calc_loss_loader(val_loader, model, device, num_batches=10)
        init_test_loss = calc_loss_loader(test_loader, model, device, num_batches=10)

    print(f"Acurácia inicial - Treino: {init_train_acc*100:.2f}% | Val: {init_val_acc*100:.2f}% | Teste: {init_test_acc*100:.2f}%")
    print(f"Loss inicial - Treino: {init_train_loss:.3f} | Val: {init_val_loss:.3f} | Teste: {init_test_loss:.3f}\n")

    # Configura o otimizador AdamW passando somente os parâmetros descongelados
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # Executa o treinamento e cronometra a duração total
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
    print(f"\nTreinamento V2 concluído em {elapsed_min:.2f} minutos.")

    # Avaliação FINAL sobre 100% dos dado
    train_dataset.random_crop = False
    print("\n--- Avaliação FINAL ---")
    final_train_acc = calc_accuracy_loader(train_loader, model, device)
    final_val_acc = calc_accuracy_loader(val_loader, model, device)
    final_test_acc = calc_accuracy_loader(test_loader, model, device)
    final_test_short_acc = calc_accuracy_loader(test_short_loader, model, device)

    print(f"Acurácia final Treino:               {final_train_acc*100:.2f}%")
    print(f"Acurácia final Validação:            {final_val_acc*100:.2f}%")
    print(f"Acurácia final Teste (resumo 192):   {final_test_acc*100:.2f}%")
    print(f"Acurácia final Teste (curto 35 tok): {final_test_short_acc*100:.2f}%")

    # Salva o checkpoint completo (.pth): pesos + configurações + histórico de métricas
    # Assim os scripts de avaliação e diagnóstico funcionam sem precisar treinar novamente
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "base_config": BASE_CONFIG,
            "num_classes": NUM_CLASSES,
            "max_length": MAX_LENGTH,
            "pooling": "masked_mean",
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
                "test_short_acc": final_test_short_acc,
            },
        },
        CHECKPOINT_PATH,
    )
    print(f"\nCheckpoint V2 salvo com sucesso em: {CHECKPOINT_PATH}")


# Executa main() apenas quando este arquivo for rodado diretamente
if __name__ == "__main__":
    main()