import time

import pandas as pd
from sqlalchemy import Column, Integer, String

from datapipe.compute import ComputeInput
from datapipe.datatable import DataStore
from datapipe.step.batch_transform import BatchTransformStep
from datapipe.store.database import DBConn, TableStoreDB


def test_delayed_commit_with_old_update_ts_is_processed_on_next_run(dbconn: DBConn):
    ds = DataStore(dbconn, create_meta_table=True)
    input_dt = ds.create_table(
        "offset_race_input",
        TableStoreDB(
            dbconn,
            "offset_race_input",
            [Column("id", String, primary_key=True), Column("value", Integer)],
            create_table=True,
        ),
    )
    output_dt = ds.create_table(
        "offset_race_output",
        TableStoreDB(
            dbconn,
            "offset_race_output",
            [Column("id", String, primary_key=True), Column("value", Integer)],
            create_table=True,
        ),
    )

    processed_ids: list[str] = []

    def transform(df: pd.DataFrame) -> pd.DataFrame:
        processed_ids.extend(df["id"].tolist())
        return df

    step = BatchTransformStep(
        ds=ds,
        name="offset_race_step",
        func=transform,
        input_dts=[ComputeInput(dt=input_dt, join_type="full")],
        output_dts=[output_dt],
        transform_keys=["id"],
        use_offset_optimization=True,
    )

    batch_started_at = time.time()
    input_dt.store_chunk(
        pd.DataFrame({"id": ["first"], "value": [1]}),
        now=batch_started_at,
    )
    step.run_full(ds)

    # The writer started before the batch but committed after it completed.
    input_dt.store_chunk(
        pd.DataFrame({"id": ["late"], "value": [2]}),
        now=batch_started_at - 1,
    )
    step.run_full(ds)

    assert processed_ids == ["first", "late"]
    assert sorted(output_dt.get_data()["id"].tolist()) == ["first", "late"]


def test_output_update_ts_is_captured_when_output_is_written(dbconn: DBConn):
    ds = DataStore(dbconn, create_meta_table=True)
    input_dt = ds.create_table(
        "write_timestamp_input",
        TableStoreDB(
            dbconn,
            "write_timestamp_input",
            [Column("id", String, primary_key=True), Column("value", Integer)],
            create_table=True,
        ),
    )
    output_dt = ds.create_table(
        "write_timestamp_output",
        TableStoreDB(
            dbconn,
            "write_timestamp_output",
            [Column("id", String, primary_key=True), Column("value", Integer)],
            create_table=True,
        ),
    )

    transform_finished_at: list[float] = []

    def transform(df: pd.DataFrame) -> pd.DataFrame:
        time.sleep(0.05)
        transform_finished_at.append(time.time())
        return df

    step = BatchTransformStep(
        ds=ds,
        name="write_timestamp_step",
        func=transform,
        input_dts=[ComputeInput(dt=input_dt, join_type="full")],
        output_dts=[output_dt],
        transform_keys=["id"],
        use_offset_optimization=True,
    )

    input_dt.store_chunk(
        pd.DataFrame({"id": ["one"], "value": [1]}),
        now=time.time(),
    )
    step.run_full(ds)

    output_update_ts = output_dt.get_metadata().iloc[0]["update_ts"]
    assert output_update_ts >= transform_finished_at[0]


def test_self_referencing_step_does_not_reprocess_its_output(dbconn: DBConn):
    ds = DataStore(dbconn, create_meta_table=True)
    table = ds.create_table(
        "self_referencing_input",
        TableStoreDB(
            dbconn,
            "self_referencing_input",
            [Column("id", String, primary_key=True), Column("value", Integer)],
            create_table=True,
        ),
    )
    calls = 0

    def transform(df: pd.DataFrame) -> pd.DataFrame:
        nonlocal calls
        calls += 1
        return df.assign(value=1)

    step = BatchTransformStep(
        ds=ds,
        name="self_referencing_step",
        func=transform,
        input_dts=[ComputeInput(dt=table, join_type="full")],
        output_dts=[table],
        transform_keys=["id"],
        use_offset_optimization=True,
    )

    table.store_chunk(pd.DataFrame({"id": ["one"], "value": [0]}), now=time.time())
    step.run_full(ds)
    step.run_full(ds)

    assert calls == 1
