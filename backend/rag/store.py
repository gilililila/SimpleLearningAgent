import os
import lancedb
import pyarrow as pa


class LanceDBStore:
    def __init__(self, db_path: str = "./data/lancedb"):
        os.makedirs(db_path, exist_ok=True)
        self.db = lancedb.connect(db_path)

    def get_table_name(self, notebook_id: str) -> str:
        return f"notebook_{notebook_id.replace('-', '_')}"

    def create_notebook_table(self, notebook_id: str):
        table_name = self.get_table_name(notebook_id)
        if table_name not in self.db.table_names():
            schema = pa.schema(
                [
                    ("id", pa.string()),
                    ("text", pa.string()),
                    ("vector", pa.list_(pa.float32(), 1024)),
                    ("source_title", pa.string()),
                    ("chunk_index", pa.int32()),
                ]
            )
            self.db.create_table(table_name, schema=schema)

    def add_chunks(self, notebook_id: str, chunks_data: list[dict]):
        table_name = self.get_table_name(notebook_id)
        table = self.db.open_table(table_name)
        table.add(chunks_data)

    def search_candidates(
        self, notebook_id: str, query_vector: list[float], limit: int = 20
    ) -> list[dict]:
        table_name = self.get_table_name(notebook_id)
        if table_name not in self.db.table_names():
            return []
        table = self.db.open_table(table_name)
        results = table.search(query_vector).limit(limit).to_list()
        return results

    def delete_by_filename(self, notebook_id: str, filename: str):
        table_name = self.get_table_name(notebook_id)
        if table_name in self.db.table_names():
            table = self.db.open_table(table_name)
            table.delete(f"source_title = '{filename}'")

    def delete_notebook_table(self, notebook_id: str):
        table_name = self.get_table_name(notebook_id)
        if table_name in self.db.table_names():
            self.db.drop_table(table_name)
