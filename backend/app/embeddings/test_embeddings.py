from ollama import Client

client = Client(host="http://localhost:11434")

sentences = [
    "I love building software.",
    "Developing applications is enjoyable.",
    "The weather is beautiful today."
]

response = client.embed(
	model="qwen3-embedding:0.6b",
	input=sentences
)


embeddings = response["embeddings"]

print(type(embeddings))
print(len(embeddings))

for embedding in embeddings:
    print(len(embedding))