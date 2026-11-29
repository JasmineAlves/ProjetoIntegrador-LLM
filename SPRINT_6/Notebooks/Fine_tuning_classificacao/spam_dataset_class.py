import torch
from torch.utils.data import Dataset
import pandas as pd
from pathlib import Path
from SPRINT_6.Notebooks.Fine_tuning_classificacao.endoftext import tokenizer

# Aponta automaticamente para a pasta SPRINT_6/Notebooks
BASE_DIR = Path(__file__).resolve().parent


class SpamDataset(Dataset):
    def __init__(self, csv_file, tokenizer, max_length=None, pad_token_id=50256):
        # Carrega arquivo csv
        self.data = pd.read_csv(csv_file)

        # Tokeniza todas as mensagens de texto (transforma cada coluna de texto em IDs de tokens)
        self.encoded_texts = [
            tokenizer.encode(text) for text in self.data["Text"]
        ]

        # Define o tamanho máximo e corta textos maiores, se necessário
        if max_length is None:
            self.max_length = self._longest_encoded_length()
        else:
            self.max_length = max_length
            self.encoded_texts = [
                encoded_text[:self.max_length]
                for encoded_text in self.encoded_texts
            ]

        # Preenche as mensagens menores com o token 50256 até atingirem max_length
        self.encoded_texts = [
            encoded_text + [pad_token_id] * (self.max_length - len(encoded_text))
            for encoded_text in self.encoded_texts
        ]

    # Busca exemplo específico pelo índice
    # Retorna tupla com texto tokenizado e rótulo (0 ou 1)
    def __getitem__(self, index):
        encoded = self.encoded_texts[index]
        label = self.data.iloc[index]["Label"]
        return (
            torch.tensor(encoded, dtype=torch.long),
            torch.tensor(label, dtype=torch.long)
        )

    # Retorna número total de mensagens na tabela para montar os lotes
    def __len__(self):
        return len(self.data)

    # Percorre todas as mensagens já tokenizadas e retorna o tamanho da maior delas
    def _longest_encoded_length(self):
        max_length = 0
        for encoded_text in self.encoded_texts:
            encoded_length = len(encoded_text)
            if encoded_length > max_length:
                max_length = encoded_length
        return max_length


# Cria o conjunto de dados de treinamento usando o caminho completo
train_dataset = SpamDataset(
    csv_file=BASE_DIR / "train.csv",
    max_length=None,  # Descobre automaticamente o tamanho da maior mensagem existente
    # O modelo aguenta ate 1024 tokens, então se no dataset q escolhermos passar mude max_length=1024
    tokenizer=tokenizer
)

# Exibe o valor máximo encontrado (120 tokens)
print(train_dataset.max_length)

# Cria os conjuntos de dados de validação e teste
# Garante que ambos sigam mesma estrutura numerica
val_dataset = SpamDataset(
    csv_file=BASE_DIR / "validation.csv", # 10% validação
    max_length=train_dataset.max_length,
    tokenizer=tokenizer
)
test_dataset = SpamDataset(
    csv_file=BASE_DIR / "test.csv", # 20% teste
    max_length=train_dataset.max_length,
    tokenizer=tokenizer
)