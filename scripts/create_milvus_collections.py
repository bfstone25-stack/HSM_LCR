from pymilvus import (
    connections,
    FieldSchema,
    CollectionSchema,
    DataType,
    Collection
)

EMBED_DIM = 384   # adjust if your embedding model outputs different size


def create_collection(name, fields, description):
    # Drop if exists
    try:
        Collection(name).drop()
        print(f"Dropped existing collection: {name}")
    except:
        pass

    schema = CollectionSchema(fields=fields, description=description)
    collection = Collection(name=name, schema=schema)
    print(f"Created Milvus collection: {name}")
    return collection


def create_index(collection_name):
    collection = Collection(collection_name)

    # detect vector field automatically
    vector_field = None
    for f in collection.schema.fields:
        if f.dtype == DataType.FLOAT_VECTOR:
            vector_field = f.name

    if vector_field is None:
        print(f"No vector field in {collection_name}, skip index.")
        return

    print(f"Creating index for {collection_name}.{vector_field} ...")

    collection.create_index(
        field_name=vector_field,
        index_params={
            "index_type": "IVF_FLAT",
            "metric_type": "L2",
            "params": {"nlist": 64},
        }
    )

    print(f"Index created for {collection_name}")


def main():
    connections.connect("default", host="localhost", port="19530")

    # -----------------------------
    # CHAPTERS
    # -----------------------------
    chapter_fields = [
        FieldSchema(name="chapter_id", dtype=DataType.VARCHAR, max_length=64, is_primary=True),
        FieldSchema(name="doc_id", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="title", dtype=DataType.VARCHAR, max_length=1024),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=EMBED_DIM),
    ]
    create_collection("chapters", chapter_fields, "chapter embeddings")
    create_index("chapters")

    # -----------------------------
    # PARAGRAPHS
    # -----------------------------
    paragraph_fields = [
        FieldSchema(name="paragraph_id", dtype=DataType.VARCHAR, max_length=64, is_primary=True),
        FieldSchema(name="doc_id", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="chapter_id", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=4096),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=EMBED_DIM),
    ]
    create_collection("paragraphs", paragraph_fields, "paragraph embeddings")
    create_index("paragraphs")

    # -----------------------------
    # SENTENCES
    # -----------------------------
    sentence_fields = [
        FieldSchema(name="sentence_id", dtype=DataType.VARCHAR, max_length=64, is_primary=True),
        FieldSchema(name="doc_id", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="paragraph_id", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=4096),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=EMBED_DIM),
    ]
    create_collection("sentences", sentence_fields, "sentence embeddings")
    create_index("sentences")

    # -----------------------------
    # DOCUMENT CHUNKS
    # -----------------------------
    chunk_fields = [
        FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, max_length=64, is_primary=True),
        FieldSchema(name="doc_id", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=4096),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=EMBED_DIM),
    ]
    create_collection("document_chunks", chunk_fields, "chunk embeddings")
    create_index("document_chunks")

    print("All collections and indexes created.")


if __name__ == "__main__":
    main()
