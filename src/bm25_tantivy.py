# import tempfile
import pathlib
import tantivy

# Declaring our schema.
schema_builder = tantivy.SchemaBuilder()
schema_builder.add_text_field("title", stored=True)
schema_builder.add_text_field("body", stored=True)
schema_builder.add_integer_field("doc_id", stored=True)
schema = schema_builder.build()

index_path = pathlib.Path("data/processed/tantivy")
index_path.mkdir(parents=True, exist_ok=True)
index = tantivy.Index(schema, path=str(index_path))
index = tantivy.Index.open(str(index_path))
