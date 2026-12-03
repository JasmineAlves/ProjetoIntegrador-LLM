import re  # Expressões regulares (usadas para mascarar nomes de doenças)
import time # Pausas entre requisições para respeitar o limite da API
import urllib.parse # Monta os parâmetros de busca na URL da API
import urllib.request # Faz o download dos dados pela internet
import xml.etree.ElementTree as ET # Lê os arquivos XML retornados pelo PubMed
from pathlib import Path # Manipula caminhos de pastas e arquivos de forma segura
import pandas as pd # Organiza os dados em tabelas e salva em CSV

# Pasta onde este script está salvo
BASE_DIR = Path(__file__).resolve().parent
# Pasta onde os arquivos train.csv, validation.csv e test.csv serão criados
OUTPUT_DIR = BASE_DIR / "dados_neurologia_8classes"
OUTPUT_DIR.mkdir(exist_ok=True)  # Cria a pasta se ela ainda não existir

SAMPLES_PER_CLASS = 350   # Quantidade final por doença (8 x 350 = 2.800 resumos)
FETCH_LIMIT = 550         # Busca mais artigos do que o necessário para compensar descartes


# DEFINIÇÃO DAS 8 CLASSES NEUROLÓGICAS
# ("Nome legível", "Termo de busca no PubMed")
# [Title/Abstract] restringe a busca ao título e ao resumo do artigo
BASE_TERMS = {
    0: ("Epilepsy", 'epilepsy[Title/Abstract]'),
    1: ("Parkinson's Disease", '"parkinson\'s disease"[Title/Abstract]'),
    2: ("Alzheimer's Disease", '"alzheimer\'s disease"[Title/Abstract]'),
    3: ("Migraine", 'migraine[Title/Abstract]'),
    4: ("Stroke", '"ischemic stroke"[Title/Abstract]'),
    5: ("Multiple Sclerosis", '"multiple sclerosis"[Title/Abstract]'),
    6: ("Glioblastoma", 'glioblastoma[Title/Abstract]'),
    7: ("Meningitis", 'meningitis[Title/Abstract]'),
}


# REGRAS DE MASCARAMENTO (Evita que cole pelo nome da doença)
# Padrões sem diferencação entre maiúsculas e minúsculas (Case Insensitive)
# \b garante palavra inteira \w* pega variações (eex: epileptic, migraines, etc)
MASK_PATTERNS_CI = [
    r"\bepilep\w*\b",
    r"\bparkinson['’]?s?\w*\b",
    r"\balzheimer['’]?s?\w*\b",
    r"\bmigrain\w*\b",
    r"\bstroke\w*\b",
    r"\bmultiple\s+sclerosis\b",
    r"\bglioblastom\w*\b",
    r"\bmeningit\w*\b",
]

# Assim evita apagar palavras comuns como "ad" ou "ms" minúsculas por engano
MASK_PATTERNS_CS = [
    r"\bPD\b", # Parkinson's Disease
    r"\bAD\b", # Alzheimer's Disease
    r"\bMS\b", # Multiple Sclerosis
    r"\bGBM\b", # Glioblastoma
    r"\bAIS\b", # Acute Ischemic Stroke
]

#  Monta uma busca exclusiva no PubMed para uma doença específica
# Exige que o artigo tenha resumo, esteja em inglês e NÃO cite as outras 7 doenças
def build_exclusive_query(target_id: int) -> str:

    _, target_term = BASE_TERMS[target_id]

    # Lista os termos de busca de todas as outras classes diferentes da atual
    other_terms = [term for cid, (_, term) in BASE_TERMS.items() if cid != target_id]
    exclusions = " OR ".join(other_terms)

    return f"({target_term}) AND hasabstract[text] AND english[lang] NOT ({exclusions})"

# Substitui qualquer nome ou sigla das 8 doenças no texto por '[CONDITION]'
# forçando o modelo a aprender pelos sintomas, exames e termos clínicos
def mask_disease_names(text: str) -> str:

    # Aplica os padrões ignorando maiusculas/minusculas
    for pattern in MASK_PATTERNS_CI:
        text = re.sub(pattern, "[CONDITION]", text, flags=re.IGNORECASE)

    # Aplica os padrões de siglas respeitando letras maiúsculas
    for pattern in MASK_PATTERNS_CS:
        text = re.sub(pattern, "[CONDITION]", text)

    # Remove espaços duplicados ou quebras extras e limpa início ou fim do texto
    return re.sub(r"\s+", " ", text).strip()


# Acessa uma URL da API do PubMed e retorna os dados brutos
# Se a conexão falhar momentaneamente, tenta novamente até 3 vezes
def fetch_url(url: str, retries: int = 3) -> bytes:

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Unoesc-Neurology-LLM-Classifier/1.0"}
    )
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                return response.read()
        except Exception as exc:
            # Se falhou na última tentativa, interrompe mostrando o erro
            if attempt == retries - 1:
                raise exc
            time.sleep(1.5)  # Aguarda 1,5 segundos antes de tentar de novo

# Pesquisa no PubMed e retorna apenas a lista de códigos identificadores (PMIDs) dos artigos mais relevantes encontrados para a consulta
def search_pmids(query: str, retmax: int) -> list[str]:
    
    params = urllib.parse.urlencode({
        "db": "pubmed",
        "term": query,
        "retmax": retmax,
        "retmode": "xml",
        "sort": "relevance",
    })
    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?{params}"

    # Converte o XML recebido em uma estrutura que da pra navegar e extrai cada <Id>
    root = ET.fromstring(fetch_url(url))
    return [elem.text for elem in root.findall(".//IdList/Id") if elem.text]


# Recebe a lista de PMIDs e baixa o texto completo dos resumos em pacotes de 100
# (evita sobrecarregar a API ou criar URLs longas demais), rretorna uma lista de pares(pmid, texto_mascarado).
def fetch_abstracts(pmids: list[str], chunk_size: int = 100) -> list[tuple[str, str]]:

    results = []

    # Percorre os PMIDs de 100 em 100
    for i in range(0, len(pmids), chunk_size):
        chunk = pmids[i:i + chunk_size]
        params = urllib.parse.urlencode({
            "db": "pubmed",
            "id": ",".join(chunk),
            "retmode": "xml",
        })
        url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?{params}"
        root = ET.fromstring(fetch_url(url))

        # Percorre cada artigo retornado no XML
        for article in root.findall(".//PubmedArticle"):
            pmid_elem = article.find(".//MedlineCitation/PMID")
            abstract_elems = article.findall(".//Abstract/AbstractText")

            # Pula o artigo se não tiver ID ou se o resumo estiver vazio
            if pmid_elem is None or not abstract_elems:
                continue

            # Junta todas as seções do resumo 
            # itertext() garante que textos dentro de tags internas (como itálico) não se percam
            full_abstract = " ".join(
                "".join(el.itertext()).strip() for el in abstract_elems
            )

            # Mascara o nome e siglas das doenças
            full_abstract = mask_disease_names(full_abstract)

            # Mantém apenas resumos com pelo menos 200 caracteres (sem textos incompletos)
            if len(full_abstract) >= 200:
                results.append((pmid_elem.text, full_abstract))

        # Pausa de 0,4s para respeitar o limite da API pública do NCBI (maximo é 3 req/s)
        time.sleep(0.4)

    return results



def main():
    seen_pmids = set() # Conjunto para impedir artigos repetidos entre classes
    train_dfs, val_dfs, test_dfs = [], [], []  # Listas que acumulam cada fatia por classe

    # Coleta os dados de cada uma das 8 doenças separadamente
    for label_id, (name, _) in BASE_TERMS.items():
        print(f"[{label_id}/7] Coletando resumos de {name}...")

        # Busca os IDs no PubMed usando consulta exclusiva
        query = build_exclusive_query(label_id)
        pmids = search_pmids(query, FETCH_LIMIT)
        time.sleep(0.4)

        # Baixa e mascara os resumos encontrados
        articles = fetch_abstracts(pmids)

        # Filtra duplicatas e para assim que completar os 350 resumos da classe
        unique_texts = []
        for pmid, text in articles:
            if pmid not in seen_pmids:
                seen_pmids.add(pmid)
                unique_texts.append(text)
            if len(unique_texts) == SAMPLES_PER_CLASS:
                break

        # Cria uma tabela (DataFrame) com os textos dessa classe e embaralha a ordem
        # random_state=123 garante que o embaralhamento sejareproduzivel
        df_class = pd.DataFrame({
            "Label": label_id,
            "Text": unique_texts,
        }).sample(frac=1, random_state=123).reset_index(drop=True)

        # Divisão ppor classe (70% treino, 10% validação, 20% teste)
        # Fazer isso classe por classe garante que todas as doenças fiquem balanceadas nos 3 arquivos
        n = len(df_class)
        train_end = int(n * 0.7)
        val_end = train_end + int(n * 0.1)
        train_dfs.append(df_class.iloc[:train_end])
        val_dfs.append(df_class.iloc[train_end:val_end])
        test_dfs.append(df_class.iloc[val_end:])
        print(f"    -> {n} resumos coletados e mascarados.")

    # Junta todas as 8 classes em cada conjunto e embaralha tudo novamente
    train_df = pd.concat(train_dfs, ignore_index=True).sample(frac=1, random_state=123)
    val_df = pd.concat(val_dfs, ignore_index=True).sample(frac=1, random_state=123)
    test_df = pd.concat(test_dfs, ignore_index=True).sample(frac=1, random_state=123)

    # Salva os arquivos CSV prontos para o treino
    train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
    val_df.to_csv(OUTPUT_DIR / "validation.csv", index=False)
    test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

    print("\nConcluído! Arquivos salvos em:", OUTPUT_DIR)
    print(f"Treino: {len(train_df)} | Validação: {len(val_df)} | Teste: {len(test_df)}")


# Garante que main() só seja executada quando rodarmos este arquivo direto
if __name__ == "__main__":
    main()