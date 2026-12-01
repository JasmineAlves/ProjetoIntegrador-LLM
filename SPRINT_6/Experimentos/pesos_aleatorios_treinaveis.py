import torch
from src.gpt_download import download_and_load_gpt2
from src.carregador_pesos import load_weights_into_gpt
from SPRINT_5.Notebooks.inicializacao_modelo import GPTModel
from SPRINT_4.Notebooks.GPT_model import generate_text_simple
from SPRINT_5.Notebooks.text_idtoken import token_ids_to_text
from SPRINT_5.Notebooks.text_idtoken import text_to_token_ids
from SPRINT_6.Notebooks.Fine_tuning_classificacao.endoftext import tokenizer

# Mesma configurações usados no pretreino de dados sem rotulos

CHOOSE_MODEL = "gpt2-small (124M)"
INPUT_PROMPT = "Every effort moves"

BASE_CONFIG = {
 "vocab_size": 50257,
 "context_length": 1024,
 "drop_rate": 0.0, # Zerada quando carregamos os pesos pre treinados
 "qkv_bias": True # bias para query, key e value do mecanismo de atenção
}
# Versões escolhidas, deixa dicionario completo e pronto pra instanciar o modelo
model_configs = {
 "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
 "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
 "gpt2-large (774M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
 "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
}
BASE_CONFIG.update(model_configs[CHOOSE_MODEL])

# Carregar os pesos pre treinados baixados no GPT model
model_size = CHOOSE_MODEL.split(" ")[-1].lstrip("(").rstrip(")")
settings, params = download_and_load_gpt2(
  model_size=model_size, models_dir="gpt2"
)

# Instancia a estrutura do modelo com as dimensões definidas anteriormente (12 blocos transformer, 768 dimensões de embedding)
model = GPTModel(BASE_CONFIG)
# Coloca pesos reais baixados da gpt2 dentro das camadas desse modelo
load_weights_into_gpt(model, params)
# Modelo em modo avaliação (tira dropout)
model.eval()

# Teste de sanidade, converte frase em IDs tokens pra gerar os proximo 15 tokens
text_1 = "Every effort moves you"
token_ids = generate_text_simple(
 model=model,
 idx=text_to_token_ids(text_1, tokenizer),
 max_new_tokens=15,
 context_size=BASE_CONFIG["context_length"]
)
# Mostra a continuação da frase em texto, se gerou coerente quer dizer que os pesos foram carregados corretamente
print(token_ids_to_text(token_ids, tokenizer))

# Vendo se o modelo ja classifica spam pelo prompting com instruções
text_2 = (
 "Is the following text 'spam'? Answer with 'yes' or 'no':"
 " 'You are a winner you have been specially"
 " selected to receive $1000 cash or a $2000 award.'"
)
token_ids = generate_text_simple(
 model=model,
 idx=text_to_token_ids(text_2, tokenizer),
 max_new_tokens=23,
 context_size=BASE_CONFIG["context_length"]
)
# Nos mostra que o modelo tem dificuldade de seguir instruções, e isso é esperado porque não aplicamos fine-tunning
print(token_ids_to_text(token_ids, tokenizer))

# Arquitetura do modelo
# Mostra um raio-x do caminho que o texto percorre dentro do GPT-2, dividido em três etapas
# Entrada (tok_emb e pos_emb): Traduz as palavras da mensagem e a posição de cada uma em números.
# Processamento (trf_blocks): Passa esses números por 12 blocos iguais para entender o contexto da frase
# Saída (final_norme e out_head): A camada final que entrega a resposta hoje configurada para escolher entre 50.257 palavras
# mas que será trocada para responder apenas spam ou não spam
print(model)

# Vamos substituir o out_head com camada nova de saída

# deixar o modelo pronto para fine tuning, congelamos o modelo, ou seja,
# fazemos todas as camadas não treinaveis
for param in model.parameters():
  param.requires_grad = False

torch.manual_seed(123)
modelo_aleatorio = GPTModel(BASE_CONFIG)
modelo_aleatorio.eval()

token_ids_rand = generate_text_simple(
    model=modelo_aleatorio,
    idx=text_to_token_ids("Every effort moves you", tokenizer),
    max_new_tokens=15,
    context_size=BASE_CONFIG["context_length"]
)
print("Saída pesos aleatórios:", token_ids_to_text(token_ids_rand, tokenizer))