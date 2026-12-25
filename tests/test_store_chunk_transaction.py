import pandas as pd
import pytest
from sqlalchemy import Column, Integer, String

from datapipe.datatable import DataStore
from datapipe.store.database import DBConn, TableStoreDB


def test_store_chunk_rolls_back_data_when_metadata_write_fails(dbconn: DBConn, monkeypatch):
    ds = DataStore(dbconn, create_meta_table=True)
    table = ds.create_table(
        "transactional_store",
        TableStoreDB(
            dbconn,
            "transactional_store",
            [Column("id", String, primary_key=True), Column("value", Integer)],
            create_table=True,
        ),
    )

    def fail_metadata_write(*args, **kwargs):
        raise RuntimeError("metadata write failed")

    monkeypatch.setattr(table.meta_table, "update_rows", fail_metadata_write)

    with pytest.raises(RuntimeError, match="metadata write failed"):
        table.store_chunk(pd.DataFrame({"id": ["one"], "value": [1]}))

    assert table.table_store.read_rows().empty
    assert table.meta_table.get_metadata(include_deleted=True).empty
