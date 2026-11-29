import urllib.request
import zipfile
import os
from pathlib import Path
import pandas as pd

# Aponta automaticamente para a pasta onde este script está salvo (SPRINT_6/Notebooks)
BASE_DIR = Path(__file__).resolve().parent

# Facilita o download, descompactação e organização de um dataset de mensagens SMS
# Repositório UCI Machine Learning

url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip" # Baixa os arquivos
zip_path = BASE_DIR / "sms_spam_collection.zip" # Caminho do arquivo compactado
extracted_path = BASE_DIR / "sms_spam_collection" # Nome da pasta onde os arquivos serão extraidos
data_file_path = extracted_path / "SMSSpamCollection.tsv" # Caminho até o arquivo

def download_and_unzip_spam_data(url, zip_path, extracted_path, data_file_path):
    # Checa se o arquivo final já está no disco para evitar dowload repetido
    if data_file_path.exists():
        print(f"{data_file_path} already exists. Skipping download and extraction.")
        return

    # Conecta-se a URL, le o conteudo binario e grava no arquivo local de escrita binaria (wb)
    with urllib.request.urlopen(url) as response:
        with open(zip_path, "wb") as out_file:
            out_file.write(response.read())

    # Abre o .zip em modo leitura (r) e extrai todo conteudo para a pasta definida
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extracted_path)

    # Codigo renomeia para extensão .tsv pois os dados são separados por tabulações
    original_file_path = extracted_path / "SMSSpamCollection"
    os.rename(original_file_path, data_file_path)
    print(f"File downloaded and saved as {data_file_path}")

download_and_unzip_spam_data(url, zip_path, extracted_path, data_file_path)

# Le o arquivo .tsv tranforma os dados em uma tabel estrutura (dataframe) e exibe previa na pasta sms_spam_collection
# Dataset tem 5572 linhas
df = pd.read_csv(
    data_file_path, sep="\t", header=None, names=["Label", "Text"]
)

# Examinar a distribuição de rotulos da classe
# Percebe-se que tem mais ham (not spam) do que spam
# Por simplicidade vamos realizar uma subamostragem do conjunto de dados de modo a incluir 747 instâncias de cada classe
print(df["Label"].value_counts())

# Criar dataset balanceado
def create_balanced_dataset(df):
    # Conta a quantidade de instancias de spam
    num_spam = df[df["Label"] == "spam"].shape[0]
    ham_subset = df[df["Label"] == "ham"].sample(
        num_spam, random_state=123
    )
    # Escolhe aleatoriamente ham instancias para ficar na mesma quantidade de spam
    balanced_df = pd.concat([
        ham_subset, df[df["Label"] == "spam"]
        # Combina o subset de ham de spam
    ])
    # Devolve o novo dataframe
    return balanced_df

# Chama função
balanced_df = create_balanced_dataset(df)
# Exibe quantas ocorrências de cada rótulo existem na nova tabela para confirmar que ambas as classes tem o mesmo tamanho
print(balanced_df["Label"].value_counts())

# Converte as "strings" dos rotulos de classe ham e spam em inteiros 0 e 1
# 2 tokens IDs: 0 e 1
balanced_df["Label"] = balanced_df["Label"].map({"ham": 0, "spam": 1})

# Cria função para separar o dataset em 3 partes, 70% treino, 10% validação, 20% teste
def random_split(df, train_frac, validation_frac):
    # Embaralha todo o DataFrame
    df = df.sample(frac=1, random_state=123).reset_index(drop=True)

    # Calcula os índices de corte
    train_end = int(len(df) * train_frac)
    validation_end = train_end + int(len(df) * validation_frac)

    # Divide o DataFrame nas três fatias
    train_df = df[:train_end]
    validation_df = df[train_end:validation_end]
    test_df = df[validation_end:]

    return train_df, validation_df, test_df

train_df, validation_df, test_df = random_split(balanced_df, 0.7, 0.1)

# Salva o dataset como .csv dentro de SPRINT_6/Notebooks para usar mais tarde
train_df.to_csv(BASE_DIR / "train.csv", index=None)
validation_df.to_csv(BASE_DIR / "validation.csv", index=None)
test_df.to_csv(BASE_DIR / "test.csv", index=None)