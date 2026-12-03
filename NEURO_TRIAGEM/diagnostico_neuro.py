from pathlib import Path
import tiktoken
import torch


from SPRINT_5.Notebooks.inicializacao_modelo import GPTModel

BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = BASE_DIR / "neurologia_8classes_v2.pth"
PAD_TOKEN_ID = 50256

# Tradução apenas para exibição no terminal
TRADUCAO_CLASSES = {
    "Epilepsy": "Epilepsia",
    "Parkinson's Disease": "Doença de Parkinson",
    "Alzheimer's Disease": "Doença de Alzheimer",
    "Migraine": "Enxaqueca",
    "Stroke": "AVC (Acidente Vascular Cerebral)",
    "Multiple Sclerosis": "Esclerose Múltipla",
    "Glioblastoma": "Glioblastoma (Tumor Cerebral)",
    "Meningitis": "Meningite",
}


def carregar_modelo(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    base_config = checkpoint["base_config"]
    num_classes = checkpoint["num_classes"]
    max_length = checkpoint["max_length"]
    id_to_label = {int(k): v for k, v in checkpoint["id_to_label"].items()}

    model = GPTModel(base_config)
    model.out_head = torch.nn.Linear(base_config["emb_dim"], num_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, id_to_label, max_length


def classificar_texto(texto: str, model, tokenizer, id_to_label: dict, device, max_length: int):
    input_ids = tokenizer.encode(texto)[:max_length]
    input_tensor = torch.tensor(input_ids, dtype=torch.long, device=device).unsqueeze(0)

    with torch.no_grad():
        # Média sobre todos os tokens reais (idêntico ao Masked Mean Pooling do treino)
        logits = model(input_tensor).mean(dim=1)
        probs = torch.softmax(logits, dim=-1).squeeze(0)

    top_probs, top_indices = torch.topk(probs, k=3)
    resultados = []
    for prob, idx in zip(top_probs, top_indices):
        nome_en = id_to_label[int(idx.item())]
        nome_pt = TRADUCAO_CLASSES.get(nome_en, nome_en)
        resultados.append((nome_en, nome_pt, float(prob.item()) * 100.0))

    return resultados

def barra_confianca(percentual: float, largura: int = 20) -> str:
    preenchido = int(round((percentual / 100.0) * largura))
    return "#" * preenchido + "-" * (largura - preenchido)


def main():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {CHECKPOINT_PATH}\n"
            "Verifique se o script está na mesma pasta do neurologia_8classes.pth."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = tiktoken.get_encoding("gpt2")

    print("Carregando modelo treinado...")
    model, id_to_label, max_length = carregar_modelo(CHECKPOINT_PATH, device)

    print("\n" + "-" * 68)
    print("  CLASSIFICADOR BIOMÉDICO EM NEUROLOGIA")
    print("-" * 68)
    print("Digite a descrição clínica em INGLÊS e pressione Enter.")
    print("Digite 'sair' para encerrar.\n")

    while True:
        texto = input("Texto clínico > ").strip()
        if not texto:
            continue
        if texto.lower() in {"sair", "exit", "quit"}:
            print("Encerrado.")
            break

        top3 = classificar_texto(texto, model, tokenizer, id_to_label, device, max_length)
        principal_en, principal_pt, conf_principal = top3[0]

        print("\n" + "-" * 68)
        print(f"Condição mais provável: {principal_pt} ({principal_en})")
        print(f"Confiança do modelo:    {conf_principal:.2f}%")
        print("\nTop 3 probabilidades (Softmax):")
        for nome_en, nome_pt, prob in top3:
            barra = barra_confianca(prob)
            print(f"  {nome_pt:<34} [{barra}] {prob:6.2f}%")
        print("-" * 68 + "\n")


if __name__ == "__main__":
    main()