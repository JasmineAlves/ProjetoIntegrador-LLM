import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "dados_neurologia_8classes"
OUTPUT_DIR.mkdir(exist_ok=True)

SAMPLES_PER_CLASS = 350   # 8 x 350 = 2.800 resumos 
FETCH_LIMIT = 550         # margem extra para filtrar resumos curtos/vazios

# Termos principais de cada uma das 8 condições neurológicas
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

# Mascaramento para impedir que o modelo "cole" pelo nome ou sigla da doença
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
MASK_PATTERNS_CS = [
    r"\bPD\b",   # Parkinson's Disease
    r"\bAD\b",   # Alzheimer's Disease
    r"\bMS\b",   # Multiple Sclerosis
    r"\bGBM\b",  # Glioblastoma
    r"\bAIS\b",  # Acute Ischemic Stroke
]


def build_exclusive_query(target_id: int) -> str:
    _, target_term = BASE_TERMS[target_id]
    other_terms = [term for cid, (_, term) in BASE_TERMS.items() if cid != target_id]
    exclusions = " OR ".join(other_terms)
    return f"({target_term}) AND hasabstract[text] AND english[lang] NOT ({exclusions})"


def mask_disease_names(text: str) -> str:
    for pattern in MASK_PATTERNS_CI:
        text = re.sub(pattern, "[CONDITION]", text, flags=re.IGNORECASE)
    for pattern in MASK_PATTERNS_CS:
        text = re.sub(pattern, "[CONDITION]", text)
    return re.sub(r"\s+", " ", text).strip()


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
            if attempt == retries - 1:
                raise exc
            time.sleep(1.5)


def search_pmids(query: str, retmax: int) -> list[str]:
    params = urllib.parse.urlencode({
        "db": "pubmed",
        "term": query,
        "retmax": retmax,
        "retmode": "xml",
        "sort": "relevance",
    })
    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?{params}"
    root = ET.fromstring(fetch_url(url))
    return [elem.text for elem in root.findall(".//IdList/Id") if elem.text]


def fetch_abstracts(pmids: list[str], chunk_size: int = 100) -> list[tuple[str, str]]:
    results = []
    for i in range(0, len(pmids), chunk_size):
        chunk = pmids[i:i + chunk_size]
        params = urllib.parse.urlencode({
            "db": "pubmed",
            "id": ",".join(chunk),
            "retmode": "xml",
        })
        url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?{params}"
        root = ET.fromstring(fetch_url(url))

        for article in root.findall(".//PubmedArticle"):
            pmid_elem = article.find(".//MedlineCitation/PMID")
            abstract_elems = article.findall(".//Abstract/AbstractText")
            if pmid_elem is None or not abstract_elems:
                continue

            full_abstract = " ".join(
                "".join(el.itertext()).strip() for el in abstract_elems
            )
            full_abstract = mask_disease_names(full_abstract)

            if len(full_abstract) >= 200:
                results.append((pmid_elem.text, full_abstract))

        time.sleep(0.4)  # respeita o limite de 3 req da API pública do NCBI
    return results


def main():
    seen_pmids = set()
    train_dfs, val_dfs, test_dfs = [], [], []

    for label_id, (name, _) in BASE_TERMS.items():
        print(f"[{label_id}/7] Coletando resumos de {name}...")
        query = build_exclusive_query(label_id)
        pmids = search_pmids(query, FETCH_LIMIT)
        time.sleep(0.4)

        articles = fetch_abstracts(pmids)
        unique_texts = []
        for pmid, text in articles:
            if pmid not in seen_pmids:
                seen_pmids.add(pmid)
                unique_texts.append(text)
            if len(unique_texts) == SAMPLES_PER_CLASS:
                break

        df_class = pd.DataFrame({
            "Label": label_id,
            "Text": unique_texts,
        }).sample(frac=1, random_state=123).reset_index(drop=True)

        # 70% treino, 10% validação, 20% teste por classe
        n = len(df_class)
        train_end = int(n * 0.7)
        val_end = train_end + int(n * 0.1)

        train_dfs.append(df_class.iloc[:train_end])
        val_dfs.append(df_class.iloc[train_end:val_end])
        test_dfs.append(df_class.iloc[val_end:])
        print(f"    -> {n} resumos coletados e mascarados.")

    train_df = pd.concat(train_dfs, ignore_index=True).sample(frac=1, random_state=123)
    val_df = pd.concat(val_dfs, ignore_index=True).sample(frac=1, random_state=123)
    test_df = pd.concat(test_dfs, ignore_index=True).sample(frac=1, random_state=123)

    train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
    val_df.to_csv(OUTPUT_DIR / "validation.csv", index=False)
    test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

    print("\nConcluído! Arquivos salvos em:", OUTPUT_DIR)
    print(f"Treino: {len(train_df)} | Validação: {len(val_df)} | Teste: {len(test_df)}")


if __name__ == "__main__":
    main()