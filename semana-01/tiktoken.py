
import tiktoken
from tiktoken._educational import SimpleBytePairEncoding

# Tokenizador real
tokenizer = tiktoken.get_encoding("cl100k_base")

# Tokenizador educativo
educational = SimpleBytePairEncoding.from_tiktoken("cl100k_base")

palabras = [
    "supermercado",
    "supermecado",
    "necesitaba",
    "nesesitaba",
    "después",
    "despues",
]

for palabra in palabras:
    tokens = tokenizer.encode(palabra)

    print(f"\nPalabra: {palabra}")
    print(f"Tokens: {len(tokens)}")
    print(f"IDs: {tokens}")

    educational.encode(palabra, visualise="colour")
