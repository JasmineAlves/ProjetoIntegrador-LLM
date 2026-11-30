import json
from pathlib import Path
import torch
from tqdm import tqdm
import re

from SPRINT_4.Notebooks.GPT_model import GPTModel
from SPRINT_5.Notebooks.geracao_texto import generate
from SPRINT_5.Notebooks.text_idtoken import token_ids_to_text, text_to_token_ids
from SPRINT_6.Notebooks.Fine_tuning_classificacao.endoftext import tokenizer
from SPRINT_6.Notebooks.Fine_tuning_instrucao.dataset import format_input, test_data
from SPRINT_6.Notebooks.Fine_tuning_instrucao.download_modelo import BASE_CONFIG, CHOOSE_MODEL

BASE_DIR = Path(__file__).resolve().parent
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Carrega os pesos já treinados do SFT
checkpoint = torch.load(
    BASE_DIR / "gpt2-medium355M-sft.pth",
    map_location=device,
    weights_only=True
)

model = GPTModel(BASE_CONFIG)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

# Gera respostas para todo o conjunto de teste
for i, entry in tqdm(enumerate(test_data), total=len(test_data)):
    input_text = format_input(entry)
    token_ids = generate(
        model=model,
        idx=text_to_token_ids(input_text, tokenizer).to(device),
        max_new_tokens=256,
        context_size=BASE_CONFIG["context_length"],
        eos_id=50256
    )
    generated_text = token_ids_to_text(token_ids, tokenizer)

    response_text = (
        generated_text[len(input_text):]
        .replace("### Response:", "")
        .strip()
    )
    test_data[i]["model_response"] = response_text

# Salva o resultado na mesma pasta para a próxima etapa de avaliação
output_path = BASE_DIR / "instruction-data-with-response.json"
with open(output_path, "w", encoding="utf-8") as file:
    json.dump(test_data, file, indent=4)

print(f"Respostas salvas com sucesso em: {output_path}")

print(test_data[0])
