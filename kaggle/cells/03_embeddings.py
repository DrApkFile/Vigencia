# Embed every passage and question once for the vector-RAG baseline (bge-base-en-v1.5, normalised, fp16).
if EMBED_FILE is None:
    print("no texts to embed in this batch")
else:
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    embed_started = time.monotonic()
    records = [json.loads(line) for line in EMBED_FILE.read_text().splitlines() if line.strip()]
    texts = [(EMBED_QUERY_PREFIX + r["text"]) if r["kind"] == "query" else r["text"] for r in records]
    encoder = SentenceTransformer(EMBED_MODEL, device="cuda:0")
    encoder.half()
    vectors = encoder.encode(texts, batch_size=256, normalize_embeddings=True, show_progress_bar=True,
                             convert_to_numpy=True)
    np.save(WORK / "embeddings.npy", vectors.astype(np.float16))
    (WORK / "embed_ids.txt").write_text("\n".join(r["id"] for r in records) + "\n")
    run_info["embeddings"] = {"model": EMBED_MODEL, "count": len(records), "dim": int(vectors.shape[1]),
                              "seconds": round(time.monotonic() - embed_started, 1)}
    del encoder
    torch.cuda.empty_cache()
    print(run_info["embeddings"])
