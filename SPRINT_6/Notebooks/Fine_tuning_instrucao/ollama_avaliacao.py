import psutil
import json
import urllib.request
from pathlib import Path
from SPRINT_6.Notebooks.Fine_tuning_instrucao.dataset import format_input
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent


# Verica se o ollama está funcionando (True)
def check_if_running(process_name):
    running = False
    for proc in psutil.process_iter(["name"]):
        if process_name in proc.info["name"]:
            running = True
            break
    return running


ollama_running = check_if_running("ollama")
if not ollama_running:
    raise RuntimeError(
        "Ollama not running. Launch ollama before proceeding."
    )
print("Ollama running:", check_if_running("ollama"))

# Query de um modelo ollama local
def query_model(
    prompt,
    model="llama3",
    url="http://localhost:11434/api/chat"
):
    data = {
        "model": model,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "options": {
            "seed": 123,
            "temperature": 0,
            "num_ctx": 2048
        }
    }

    payload = json.dumps(data).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=payload,
        method="POST"
    )
    request.add_header("Content-Type", "application/json")

    response_data = ""
    with urllib.request.urlopen(request) as response:
        while True:
            line = response.readline().decode("utf-8")
            if not line:
                break
            response_json = json.loads(line)
            response_data += response_json["message"]["content"]

    return response_data

model = "llama3"
# result = query_model("What do Llamas eat?", model)
# print(result)

# Vai verificar nos 3 primeiros exemplos de teste
# Pde ao llama 3 comparar a resposta que o modelo deu pra pergunta e a resposta verdadeira 
# e da uma nota de 0 a 100 para a resposta do modelo
# Carrega o JSON que já tem as respostas geradas pelo seu GPT-2
with open(BASE_DIR / "instruction-data-with-response.json", "r", encoding="utf-8") as file:
    test_data = json.load(file)

"""for entry in test_data[:3]:
    prompt = (
        f"Given the input `{format_input(entry)}` "
        f"and correct output `{entry['output']}`, "
        f"score the model response `{entry['model_response']}`"
        f" on a scale from 0 to 100, where 100 is the best score. "
    )
    print("\nDataset response:")
    print(">>", entry["output"])
    print("\nModel response:")
    print(">>", entry["model_response"])
    print("\nScore:")
    print(">>", query_model(prompt))
    print("\n-------------------------")"""


# Avaliando a afinação de instrução da LLM
def generate_model_scores(json_data, json_key, model="llama3"):
    scores = []
    for entry in tqdm(json_data, desc="Scoring entries"):
        prompt = (
            f"Given the input `{format_input(entry)}` "
            f"and correct output `{entry['output']}`, "
            f"score the model response `{entry[json_key]}`"
            f" on a scale from 0 to 100, where 100 is the best score. "
            f"Respond with the integer number only."
        )
        score = query_model(prompt, model)
        try:
            scores.append(int(score))
        except ValueError:
            print(f"Could not convert score: {score}")
            continue
    return scores

# Aplica função em tidi dataset d eteste
scores = generate_model_scores(test_data, "model_response")
print(f"Number of scores: {len(scores)} of {len(test_data)}")
print(f"Average score: {sum(scores)/len(scores):.2f}\n")

# O resultado mostra que o nosso modelo ajustado conseguiu uma nota média acima de 50
# o que já serve como uma boa base de comparação para medir futuras melhorias
# O ideal para ter uma medição mais confiável é rodar essa avaliação algumas vezes e tirar a média final
# Para fazer o modelo alcançar pontuações ainda melhores, você pode ajustar configurações do treino 
# (como a taxa de aprendizado, o tamanho dos lotes e o número de épocas), aaumentar e diversificar os exemplos do conjunto de dados