"""Create (or recreate) the three Milvus collections used by HSM-LCR.

Run once after Milvus is up:
    python scripts/create_milvus_collections.py

Metric: Inner Product (IP).
sentence-transformers outputs L2-normalised embeddings, so IP == cosine similarity.
"""

from pymilvus import (
    connections, FieldSchema, CollectionSchema, DataType, Collection, utility,
)

EMBED_DIM = 384   # all-MiniLM-L6-v2 output dimension
MILVUS_HOST = "localhost"
MILVUS_PORT = "19530"


def _recreate(name, fields, description):
    if utility.has_collection(name):
        Collection(name).drop()
        print(f"  dropped: {name}")
    coll = Collection(name=name, schema=CollectionSchema(fields=fields, description=description))
    coll.create_index(
        field_name="embedding",
        index_params={"index_type": "IVF_FLAT", "metric_type": "IP", "params": {"nlist": 64}},
    )
    print(f"✓ {name}")
    return coll


def main():
    connections.connect("default", host=MILVUS_HOST, port=MILVUS_PORT)
    print(f"Connected to Milvus at {MILVUS_HOST}:{MILVUS_PORT}\n")

    _recreate("chapters", [
        FieldSchema("chapter_id", DataType.VARCHAR, max_length=128, is_primary=True),
        FieldSchema("doc_id",     DataType.VARCHAR, max_length=128),
        FieldSchema("title",      DataType.VARCHAR, max_length=1024),
        FieldSchema("embedding",  DataType.FLOAT_VECTOR, dim=EMBED_DIM),
    ], "chapter-level embeddings")

    _recreate("paragraphs", [
        FieldSchema("paragraph_id", DataType.VARCHAR, max_length=128, is_primary=True),
        FieldSchema("doc_id",       DataType.VARCHAR, max_length=128),
        FieldSchema("chapter_id",   DataType.VARCHAR, max_length=128),
        FieldSchema("text",         DataType.VARCHAR, max_length=4096),
        FieldSchema("embedding",    DataType.FLOAT_VECTOR, dim=EMBED_DIM),
    ], "paragraph-level embeddings")

    _recreate("sentences", [
        FieldSchema("sentence_id",  DataType.VARCHAR, max_length=128, is_primary=True),
        FieldSchema("doc_id",       DataType.VARCHAR, max_length=128),
        FieldSchema("paragraph_id", DataType.VARCHAR, max_length=128),
        FieldSchema("text",         DataType.VARCHAR, max_length=4096),
        FieldSchema("embedding",    DataType.FLOAT_VECTOR, dim=EMBED_DIM),
    ], "sentence-level embeddings")

    print("\nAll Milvus collections ready.")


if __name__ == "__main__":
    main()
