import tiktoken

# Carrega o tokenizador do GPT-2 e descobre qual o numero de ID corresponde ao token especial (endoftext)
# Vai ser usado pra preencher as mensagens sms mais curtas
tokenizer = tiktoken.get_encoding("gpt2") # Vocabulario e regras do kodelo gpt2
print(tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})) # Transforma endoftext em ID numerico
# Mensagens mais curtas então recebem esse token especial até completar o tamanho da mensagem mais longa
# ID = 50256