import pandas as pd
import pytest
from sqlalchemy import Column, Integer, String

from datapipe.datatable import DataStore
from datapipe.store.database import DBConn, TableStoreDB
from datapipe.types import IndexDF


def _create_table(meta_dbconn: DBConn, table_dbconn: DBConn | None = None):
    table_dbconn = table_dbconn or meta_dbconn
    ds = DataStore(meta_dbconn, create_meta_table=True)
    table = ds.create_table(
        "transactional_store",
        TableStoreDB(
            table_dbconn,
            "transactional_store",
            [Column("id", String, primary_key=True), Column("value", Integer)],
            create_table=True,
        ),
    )
    return table


def test_store_chunk_rolls_back_data_when_metadata_write_fails(dbconn: DBConn, monkeypatch):
    table = _create_table(dbconn)

    def fail_metadata_write(*args, **kwargs):
        raise RuntimeError("metadata write failed")

    monkeypatch.setattr(table.meta_table, "update_rows", fail_metadata_write)

    with pytest.raises(RuntimeError, match="metadata write failed"):
        table.store_chunk(pd.DataFrame({"id": ["one"], "value": [1]}))

    assert table.table_store.read_rows().empty
    assert table.meta_table.get_metadata(include_deleted=True).empty


def test_store_chunk_rolls_back_data_when_cleanup_metadata_write_fails(dbconn: DBConn, monkeypatch):
    table = _create_table(dbconn)
    initial_df = pd.DataFrame({"id": ["one"], "value": [1]})
    table.store_chunk(initial_df)

    def fail_metadata_cleanup(*args, **kwargs):
        raise RuntimeError("metadata cleanup failed")

    monkeypatch.setattr(table.meta_table, "mark_rows_deleted", fail_metadata_cleanup)

    with pytest.raises(RuntimeError, match="metadata cleanup failed"):
        table.store_chunk(
            pd.DataFrame(columns=initial_df.columns),
            processed_idx=IndexDF(initial_df[["id"]]),
        )

    assert table.table_store.read_rows().to_dict("records") == initial_df.to_dict("records")
    metadata_df = table.meta_table.get_metadata()
    assert len(metadata_df) == 1
    assert metadata_df.iloc[0]["id"] == "one"


def test_delete_by_idx_rolls_back_data_when_metadata_write_fails(dbconn: DBConn, monkeypatch):
    table = _create_table(dbconn)
    initial_df = pd.DataFrame({"id": ["one"], "value": [1]})
    table.store_chunk(initial_df)

    def fail_metadata_cleanup(*args, **kwargs):
        raise RuntimeError("metadata cleanup failed")

    monkeypatch.setattr(table.meta_table, "mark_rows_deleted", fail_metadata_cleanup)

    with pytest.raises(RuntimeError, match="metadata cleanup failed"):
        table.delete_by_idx(IndexDF(initial_df[["id"]]))

    assert table.table_store.read_rows().to_dict("records") == initial_df.to_dict("records")
    assert len(table.meta_table.get_metadata()) == 1


def test_store_chunk_with_separate_db_connections_keeps_existing_non_atomic_behavior(
    dbconn: DBConn, monkeypatch
):
    data_dbconn = DBConn(dbconn.connstr, dbconn.schema)
    table = _create_table(dbconn, data_dbconn)

    def fail_metadata_write(*args, **kwargs):
        raise RuntimeError("metadata write failed")

    monkeypatch.setattr(table.meta_table, "update_rows", fail_metadata_write)

    with pytest.raises(RuntimeError, match="metadata write failed"):
        table.store_chunk(pd.DataFrame({"id": ["one"], "value": [1]}))

    assert table.table_store.read_rows().to_dict("records") == [{"id": "one", "value": 1}]
    assert table.meta_table.get_metadata(include_deleted=True).empty
