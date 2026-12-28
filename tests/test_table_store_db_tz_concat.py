from datetime import datetime, timezone
from typing import List

import cloudpickle
import pandas as pd
import pytest
from sqlalchemy import Column, DateTime, String, text

from datapipe.datatable import DataStore
from datapipe.store.database import DBConn, TableStoreDB
from datapipe.types import IndexDF

FOLLOWING_TZ_SCHEMA: List[Column] = [
    Column("profile_id", String, primary_key=True),
    Column("target_profile_id", String, primary_key=True),
    Column("created_at", DateTime(timezone=True), nullable=True),
    Column("updated_at", DateTime(timezone=True), nullable=True),
]


def _require_postgres(dbconn: DBConn) -> None:
    if dbconn.con.dialect.name != "postgresql":
        pytest.skip("PostgreSQL timezone-aware DateTime test")


def _make_following_table(dbconn: DBConn, name: str = "following_tz_test"):
    ds = DataStore(dbconn, create_meta_table=True)
    store = TableStoreDB(
        dbconn=dbconn,
        name=name,
        data_sql_schema=FOLLOWING_TZ_SCHEMA,
        create_table=True,
    )
    tbl = ds.create_table(name=name, table_store=store)
    return ds, tbl, store


def test_read_rows_multichunk_tz_datetime_with_all_null_chunk(dbconn: DBConn) -> None:
    _require_postgres(dbconn)
    _, tbl, store = _make_following_table(dbconn, "following_multichunk_tz")

    chunk_size = store._chunk_size()
    assert chunk_size > 0

    ts = pd.Timestamp("2026-01-10T12:00:00Z")
    total_rows = chunk_size + 1
    initial_df = pd.DataFrame(
        {
            "profile_id": ["p1"] * total_rows,
            "target_profile_id": [f"t{i:04d}" for i in range(total_rows)],
            "created_at": pd.Series([ts] + [pd.NaT] * (total_rows - 1), dtype="datetime64[ns, UTC]"),
            "updated_at": pd.Series([None] * total_rows, dtype=object),
        }
    )

    t1 = 1000.0
    t2 = 2000.0
    initial_changes = tbl.store_chunk(initial_df, now=t1)
    assert len(initial_changes) == total_rows

    meta_before = tbl.get_metadata().sort_values(["profile_id", "target_profile_id"]).reset_index(drop=True)

    idx = IndexDF(initial_df[["profile_id", "target_profile_id"]].copy())
    df_read = store.read_rows(idx)

    assert len(df_read) == total_rows
    assert set(df_read["target_profile_id"]) == set(initial_df["target_profile_id"])
    assert isinstance(df_read["created_at"].dtype, pd.DatetimeTZDtype)

    df_sorted = df_read.sort_values(["profile_id", "target_profile_id"]).reset_index(drop=True)
    assert df_sorted.loc[0, "created_at"] == ts
    assert df_sorted.loc[1:, "created_at"].isna().all()
    assert df_sorted["updated_at"].dtype == object
    assert all(val is None for val in df_sorted["updated_at"])

    # Re-storing unchanged rows must keep hash & update_ts intact and emit no changes.
    repeat_changes = tbl.store_chunk(df_read, now=t2)
    assert repeat_changes.empty

    meta_after = tbl.get_metadata().sort_values(["profile_id", "target_profile_id"]).reset_index(drop=True)
    assert meta_after["hash"].tolist() == meta_before["hash"].tolist()
    assert meta_after["update_ts"].tolist() == meta_before["update_ts"].tolist()
    assert all(val == t2 for val in meta_after["process_ts"])


def test_read_rows_three_chunks_tz_out_of_bounds_and_all_null(dbconn: DBConn) -> None:
    _require_postgres(dbconn)
    _, tbl, store = _make_following_table(dbconn, "following_3chunks_oob")

    chunk_size = store._chunk_size()
    assert chunk_size > 0

    normal_dt = datetime(2026, 1, 10, 12, 0, tzinfo=timezone.utc)
    far_future_dt = datetime(3000, 1, 1, 0, 0, tzinfo=timezone.utc)
    total_rows = 2 * chunk_size + 1
    far_future_target_id = f"t{chunk_size:04d}"
    null_target_id = f"t{total_rows - 1:04d}"

    created_at_values = [normal_dt] * chunk_size + [far_future_dt] * chunk_size + [None]
    initial_df = pd.DataFrame(
        {
            "profile_id": ["p1"] * total_rows,
            "target_profile_id": [f"t{i:04d}" for i in range(total_rows)],
            "created_at": pd.Series(created_at_values, dtype=object),
            "updated_at": pd.Series([None] * total_rows, dtype=object),
        }
    )

    t1 = 1000.0
    t2 = 2000.0
    tbl.store_chunk(initial_df, now=t1)

    far_future_key = IndexDF(pd.DataFrame({"profile_id": ["p1"], "target_profile_id": [far_future_target_id]}))
    far_future_dtype = store.read_rows(far_future_key)["created_at"].dtype

    null_key = IndexDF(pd.DataFrame({"profile_id": ["p1"], "target_profile_id": [null_target_id]}))
    meta_null_before = tbl.get_metadata(null_key).reset_index(drop=True)

    idx = IndexDF(initial_df[["profile_id", "target_profile_id"]].copy())
    df_read = store.read_rows(idx)

    assert len(df_read) == total_rows
    assert df_read["updated_at"].dtype == object

    null_row = df_read.loc[df_read["target_profile_id"] == null_target_id].reset_index(drop=True)
    assert len(null_row) == 1
    assert null_row.loc[0, "updated_at"] is None

    if far_future_dtype == object:
        # pandas <3 (nanosecond resolution): year 3000 stays object, so concat stays object
        # and the unchanged all-NULL row must keep None without drifting hash or update_ts.
        assert df_read["created_at"].dtype == object
        assert null_row.loc[0, "created_at"] is None

        repeat_changes = tbl.store_chunk(null_row, now=t2)
        assert repeat_changes.empty

        meta_null_after = tbl.get_metadata(null_key).reset_index(drop=True)
        assert meta_null_after.loc[0, "hash"] == meta_null_before.loc[0, "hash"]
        assert meta_null_after.loc[0, "update_ts"] == meta_null_before.loc[0, "update_ts"]
        assert meta_null_after.loc[0, "process_ts"] == t2
    else:
        # pandas >=3 (microsecond resolution): year 3000 fits natively into DatetimeTZDtype.
        assert isinstance(far_future_dtype, pd.DatetimeTZDtype)
        assert df_read["created_at"].dtype == far_future_dtype
        assert pd.isna(null_row.loc[0, "created_at"])


def test_update_rows_writes_nat_as_sql_null(dbconn: DBConn) -> None:
    _require_postgres(dbconn)
    _, tbl, store = _make_following_table(dbconn, "following_nat_update")

    chunk_size = store._chunk_size()
    assert chunk_size > 0

    ts = pd.Timestamp("2026-01-10T12:00:00Z")
    total_rows = chunk_size + 1
    df_in = pd.DataFrame(
        {
            "profile_id": ["p1"] * total_rows,
            "target_profile_id": [f"t{i:04d}" for i in range(total_rows)],
            "created_at": pd.Series([ts] + [pd.NaT] * (total_rows - 1), dtype="datetime64[ns, UTC]"),
            "updated_at": pd.Series([None] * total_rows, dtype=object),
        }
    )
    tbl.store_chunk(df_in)

    idx = IndexDF(df_in[["profile_id", "target_profile_id"]].copy())
    df_read = store.read_rows(idx)
    assert isinstance(df_read["created_at"].dtype, pd.DatetimeTZDtype)

    # Explicitly overwrite the non-null timestamp of t0000 with pd.NaT and verify
    # update_rows persists it as SQL NULL in PostgreSQL.
    df_read.loc[df_read["target_profile_id"] == "t0000", "created_at"] = pd.NaT
    assert isinstance(df_read["created_at"].dtype, pd.DatetimeTZDtype)
    assert df_read["created_at"].isna().all()

    store.update_rows(df_read)

    table_ref = f"{dbconn.schema}.{store.name}" if dbconn.schema else store.name
    with dbconn.con.begin() as con:
        null_count = con.execute(text(f"SELECT COUNT(*) FROM {table_ref} WHERE created_at IS NULL")).scalar()
        non_null_count = con.execute(text(f"SELECT COUNT(*) FROM {table_ref} WHERE created_at IS NOT NULL")).scalar()
        updated_null_count = con.execute(text(f"SELECT COUNT(*) FROM {table_ref} WHERE updated_at IS NULL")).scalar()

    assert null_count == total_rows
    assert non_null_count == 0
    assert updated_null_count == total_rows


def test_read_rows_tz_edge_cases(dbconn: DBConn) -> None:
    _require_postgres(dbconn)
    _, tbl, store = _make_following_table(dbconn, "following_tz_edges")

    chunk_size = store._chunk_size()
    assert chunk_size > 0

    # 1. Empty idx
    empty_idx = IndexDF(pd.DataFrame(columns=["profile_id", "target_profile_id"]))
    empty_df = store.read_rows(empty_idx)
    assert empty_df.empty
    assert list(empty_df.columns) == ["profile_id", "target_profile_id", "created_at", "updated_at"]

    # 2. Single-chunk all-NULL read stays object with None
    all_null_df = pd.DataFrame(
        {
            "profile_id": ["p_null"] * 5,
            "target_profile_id": [f"n{i}" for i in range(5)],
            "created_at": pd.Series([None] * 5, dtype=object),
            "updated_at": pd.Series([None] * 5, dtype=object),
        }
    )
    tbl.store_chunk(all_null_df)
    single_chunk_read = store.read_rows(IndexDF(all_null_df[["profile_id", "target_profile_id"]]))
    assert len(single_chunk_read) == 5
    assert single_chunk_read["created_at"].dtype == object
    assert all(val is None for val in single_chunk_read["created_at"])

    # 3. idx is None reads full table
    full_read = store.read_rows(None)
    assert len(full_read) == 5

    # 4. Empty second chunk (0 rows returned by SQL for chunk 2)
    ts = pd.Timestamp("2026-01-10T12:00:00Z")
    chunk1_df = pd.DataFrame(
        {
            "profile_id": ["p_chunk"] * chunk_size,
            "target_profile_id": [f"c{i:04d}" for i in range(chunk_size)],
            "created_at": pd.Series([ts] + [pd.NaT] * (chunk_size - 1), dtype="datetime64[ns, UTC]"),
            "updated_at": pd.Series([None] * chunk_size, dtype=object),
        }
    )
    tbl.store_chunk(chunk1_df)

    idx_with_empty_second_chunk = IndexDF(
        pd.concat(
            [
                chunk1_df[["profile_id", "target_profile_id"]],
                pd.DataFrame({"profile_id": ["p_chunk"], "target_profile_id": ["missing_key"]}),
            ],
            ignore_index=True,
        )
    )
    res_with_empty_second = store.read_rows(idx_with_empty_second_chunk)
    assert len(res_with_empty_second) == chunk_size
    assert isinstance(res_with_empty_second["created_at"].dtype, pd.DatetimeTZDtype)
    assert res_with_empty_second["updated_at"].dtype == object
    assert all(val is None for val in res_with_empty_second["updated_at"])

    # 5. Unpickled store handles a real 2-chunk TZ + all-NULL batch without AttributeError
    chunk2_null_row = pd.DataFrame(
        {
            "profile_id": ["p_chunk"],
            "target_profile_id": [f"c{chunk_size:04d}"],
            "created_at": pd.Series([None], dtype=object),
            "updated_at": pd.Series([None], dtype=object),
        }
    )
    tbl.store_chunk(chunk2_null_row)
    idx_unpickled_multichunk = IndexDF(
        pd.concat(
            [
                chunk1_df[["profile_id", "target_profile_id"]],
                chunk2_null_row[["profile_id", "target_profile_id"]],
            ],
            ignore_index=True,
        )
    )
    unpickled_store: TableStoreDB = cloudpickle.loads(cloudpickle.dumps(store))
    res_unpickled = unpickled_store.read_rows(idx_unpickled_multichunk)
    assert len(res_unpickled) == chunk_size + 1
    assert isinstance(res_unpickled["created_at"].dtype, pd.DatetimeTZDtype)
    assert res_unpickled["created_at"].isna().sum() == chunk_size
    assert res_unpickled["updated_at"].dtype == object
    assert all(val is None for val in res_unpickled["updated_at"])
