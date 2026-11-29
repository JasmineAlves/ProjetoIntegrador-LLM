from pathlib import Path
import tiktoken
import torch
from SPRINT_6.Notebooks.Fine_tuning_classificacao.camada_classificacao import model, device
from SPRINT_6.Notebooks.Fine_tuning_classificacao.data_loaders import train_dataset

BASE_DIR = Path(__file__).resolve().parent

# Carrega os pesos treinados do arquivo .pth
checkpoint = torch.load(
    BASE_DIR / "spam_classifier_todo_modelo.pth",
    map_location=device,
    weights_only=True
)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

tokenizer = tiktoken.get_encoding("gpt2")


# Usando o modelo para classificar novos textos
def classify_review(
    text, model, tokenizer, device, max_length=None,
    pad_token_id=50256):
    model.eval()
    input_ids = tokenizer.encode(text)
    supported_context_length = model.pos_emb.weight.shape[1]
    input_ids = input_ids[:min(
        max_length, supported_context_length
    )]
    input_ids += [pad_token_id] * (max_length - len(input_ids))

    input_tensor = torch.tensor(
        input_ids, device=device
    ).unsqueeze(0)

    with torch.no_grad():
        logits = model(input_tensor)[:, -1, :]
    predicted_label = torch.argmax(logits, dim=-1).item()
    return "spam" if predicted_label == 1 else "not spam"


# Testando modelo
text_1 = (
    "You are a winner you have been specially"
    " selected to receive $1000 cash or a $2000 award."
)
print(classify_review(
    text_1, model, tokenizer, device, max_length=train_dataset.max_length
))

# Testando modelo
text_2 = (
 "Hey, just wanted to check if we're still on"
 " for dinner tonight? Let me know!"
)
print(classify_review(
 text_2, model, tokenizer, device, max_length=train_dataset.max_length
))

# Salvar modelo para ser usado
# torch.save(model.state_dict(), "review_classifier.pth")

# Carregar o modelo
# model_state_dict = torch.load("review_classifier.pth, map_location=device")
# model.load_state_dict(model_state_dict)