from src.gpt_download import download_and_load_gpt2
from src.carregador_pesos import load_weights_into_gpt
from SPRINT_5.Notebooks.inicializacao_modelo import GPTModel
from SPRINT_5.Notebooks.geracao_texto import generate
from SPRINT_6.Notebooks.Fine_tuning_instrucao.dataset import format_input, val_data
from SPRINT_5.Notebooks.text_idtoken import token_ids_to_text, text_to_token_ids
from SPRINT_6.Notebooks.Fine_tuning_classificacao.endoftext import tokenizer
import torch


BASE_CONFIG = {
    "vocab_size": 50257,     # Vocabulary size
    "context_length": 1024,  # Context length
    "drop_rate": 0.0,        # Dropout rate
    "qkv_bias": True         # Query-key-value bias
}

model_configs = {
    "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "gpt2-large (774M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
}

CHOOSE_MODEL = "gpt2-medium (355M)"
BASE_CONFIG.update(model_configs[CHOOSE_MODEL])

model_size = CHOOSE_MODEL.split(" ")[-1].lstrip("(").rstrip(")")
settings, params = download_and_load_gpt2(
    model_size=model_size,
    models_dir="gpt2"
)

model = GPTModel(BASE_CONFIG)
load_weights_into_gpt(model, params)
model.eval()

# Compara as saídas com as respostas esperadas, observamos 1 exemplo do set de validação
torch.manual_seed(123)
input_text = format_input(val_data[0])
print(input_text)


# Gerar resposta do modelo usando função generate
# Retorna a combinação/concatenação de entrada e saída de texto
token_ids = generate(
 model=model,
 idx=text_to_token_ids(input_text, tokenizer),
 max_new_tokens=35,
 context_size=BASE_CONFIG["context_length"],
 eos_id=50256,
)
generated_text = token_ids_to_text(token_ids, tokenizer)

# Para separar a saída (resposta) da entrada, subtrai-se o comprimento da entrada (instrução)
response_text = generated_text[len(input_text):].strip()
print(response_text)
# Isso mostra que o modelo não é ainda capaz de seguir a instrução, simplesmente repete a entrada original
# Falha em converter a sequencia ativa em voz passiva como requerido
# Temos que aplicar afinação