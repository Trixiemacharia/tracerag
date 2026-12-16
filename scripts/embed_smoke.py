from tracerag.embeddings import SentenceTransformerEmbedder

emb = SentenceTransformerEmbedder()
print(f"model={emb.model_name} dim={emb.dimension}")

query = "How do we stop a ransomware infection from spreading?"
passages = [
    "Isolate affected systems from the network to limit the spread of malware.",
    "Passwords should be hashed with a slow, salted algorithm such as Argon2id.",
    "Session identifiers must be regenerated after a user logs in.",
]

q = emb.embed_query(query)
docs = emb.embed_documents(passages)
scores = sorted(((sum(a * b for a, b in zip(q, d)), p) for d, p in zip(docs, passages)), reverse=True)
for s, p in scores:
    print(f"{s:.3f}  {p}")