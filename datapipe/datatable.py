import logging
from typing import TYPE_CHECKING, Any, Dict, Optional, cast

import pandas as pd
from opentelemetry import trace

from datapipe.event_logger import EventLogger
from datapipe.meta.sql_meta import MetaTable, TransformInputOffsetTable
from datapipe.run_config import RunConfig
from datapipe.store.database import DBConn, TableStoreDB
from datapipe.store.table_store import TableStore
from datapipe.types import DataDF, HashDF, IndexDF, MetadataDF, data_to_index, index_difference, index_to_data

if TYPE_CHECKING:
    try:
        # works only with sqlalchemy>=2
        from sqlalchemy.sql.expression import ColumnClause
    except ImportError:
        ColumnClause = Any  # type: ignore

logger = logging.getLogger("datapipe.datatable")
tracer = trace.get_tracer("datapipe.datatable")


class DataTable:
    def __init__(
        self,
        name: str,
        meta_dbconn: DBConn,
        meta_table: MetaTable,
        table_store: TableStore,
        event_logger: EventLogger,
    ):
        self.name = name
        self.meta_dbconn = meta_dbconn
        self.meta_table = meta_table
        self.table_store = table_store
        self.event_logger = event_logger

        self.primary_schema = meta_table.primary_schema
        self.primary_keys = meta_table.primary_keys

    def get_metadata(self, idx: Optional[IndexDF] = None) -> MetadataDF:
        return self.meta_table.get_metadata(idx)

    def get_data(self, idx: Optional[IndexDF] = None) -> DataDF:
        return self.table_store.read_rows(self.meta_table.get_existing_idx(idx))

    def reset_metadata(self):
        with self.meta_dbconn.con.begin() as con:
            con.execute(self.meta_table.sql_table.update().values(process_ts=0, update_ts=0))

    def get_size(self) -> int:
        """
        Get the number of non-deleted rows in the DataTable
        """
        return self.meta_table.get_metadata_size(idx=None, include_deleted=False)

    def store_chunk(
        self,
        data_df: DataDF,
        processed_idx: Optional[IndexDF] = None,
        now: Optional[float] = None,
        run_config: Optional[RunConfig] = None,
    ) -> IndexDF:
        if processed_idx is not None:
            relevant_keys = set(self.primary_keys) & set(processed_idx.columns)
            if not relevant_keys:
                processed_idx = None

        if data_df.duplicated(self.primary_keys).any():
            raise ValueError("`data_df` index values should be unique")

        hash_df = self.table_store.hash_rows(data_df) if not data_df.empty else None

        if self._uses_shared_db_connection():
            with self.meta_dbconn.con.begin() as con:
                return self._store_chunk(data_df, processed_idx, now, run_config, hash_df=hash_df, con=con)

        return self._store_chunk(data_df, processed_idx, now, run_config, hash_df=hash_df)

    def _uses_shared_db_connection(self) -> bool:
        return isinstance(self.table_store, TableStoreDB) and self.table_store.dbconn is self.meta_dbconn

    def _store_chunk(
        self,
        data_df: DataDF,
        processed_idx: Optional[IndexDF] = None,
        now: Optional[float] = None,
        run_config: Optional[RunConfig] = None,
        hash_df: Optional[HashDF] = None,
        con: Optional[Any] = None,
    ) -> IndexDF:
        """
        Записать новые данные в таблицу.

        При указанном `processed_idx` удалить те строки, которые находятся
        внутри `processed_idx`, но отсутствуют в `data_df`.
        """

        if data_df.empty:
            data_df = pd.DataFrame(columns=self.primary_keys)

        changes = [IndexDF(pd.DataFrame(columns=self.primary_keys))]
        data_idx = data_to_index(data_df, self.primary_keys)
        deleted_idx = IndexDF(pd.DataFrame(columns=self.primary_keys))

        if processed_idx is not None:
            existing_idx = self.meta_table.get_existing_idx(processed_idx, con=con)
            deleted_idx = index_difference(existing_idx, data_idx)

        with tracer.start_as_current_span(f"{self.name} store_chunk"):
            if not data_df.empty:
                logger.debug(f"Inserting chunk {len(data_df.index)} rows into {self.name}")

                assert hash_df is not None

                with tracer.start_as_current_span("get_changes_for_store_chunk"):
                    (
                        new_index_df,
                        changed_index_df,
                        new_meta_df,
                        changed_meta_df,
                    ) = self.meta_table.get_changes_for_store_chunk(hash_df, now, con=con)

                new_df = index_to_data(data_df, new_index_df)
                changed_df = index_to_data(data_df, changed_index_df)

                with tracer.start_as_current_span("store data"):
                    if con is None:
                        self.table_store.insert_rows(new_df)
                        self.table_store.update_rows(changed_df)
                    else:
                        db_store = cast(TableStoreDB, self.table_store)
                        db_store.insert_rows(new_df, con=con)
                        db_store.update_rows(changed_df, con=con)

                if not new_df.empty:
                    changes.append(data_to_index(new_df, self.primary_keys))
                if not changed_df.empty:
                    changes.append(data_to_index(changed_df, self.primary_keys))
            with tracer.start_as_current_span("cleanup deleted rows"):
                if not deleted_idx.empty:
                    if con is None:
                        self.table_store.delete_rows(deleted_idx)
                    else:
                        db_store = cast(TableStoreDB, self.table_store)
                        db_store.delete_rows(deleted_idx, con=con)
                    changes.append(deleted_idx)

            with tracer.start_as_current_span("store metadata"):
                if not data_df.empty:
                    self.meta_table.update_rows(
                        cast(
                            MetadataDF,
                            pd.concat([df for df in [new_meta_df, changed_meta_df] if not df.empty]),
                        ),
                        con=con,
                    )

                if not deleted_idx.empty:
                    self.meta_table.mark_rows_deleted(deleted_idx, now=now, con=con)

        return cast(IndexDF, pd.concat(changes))

    def delete_by_idx(
        self,
        idx: IndexDF,
        now: Optional[float] = None,
        run_config: Optional[RunConfig] = None,
        con: Optional[Any] = None,
    ) -> None:
        if len(idx) > 0:
            logger.debug(f"Deleting {len(idx.index)} rows from {self.name} data")

            if con is None:
                if self._uses_shared_db_connection():
                    with self.meta_dbconn.con.begin() as transaction_con:
                        return self.delete_by_idx(idx, now=now, run_config=run_config, con=transaction_con)
                self.table_store.delete_rows(idx)
            else:
                db_store = cast(TableStoreDB, self.table_store)
                db_store.delete_rows(idx, con=con)
            self.meta_table.mark_rows_deleted(idx, now=now, con=con)

    def delete_stale_by_process_ts(
        self,
        process_ts: float,
        now: Optional[float] = None,
        run_config: Optional[RunConfig] = None,
    ) -> None:
        for deleted_df in self.meta_table.get_stale_idx(process_ts, run_config=run_config):
            deleted_idx = data_to_index(deleted_df, self.primary_keys)

            self.delete_by_idx(deleted_idx, now=now, run_config=run_config)


class DataStore:
    def __init__(
        self,
        meta_dbconn: DBConn,
        create_meta_table: bool = False,
    ) -> None:
        self.meta_dbconn = meta_dbconn
        self.event_logger = EventLogger()
        self.tables: Dict[str, DataTable] = {}

        self.create_meta_table = create_meta_table

        # Создать таблицу offset'ов (используем тот же флаг create_meta_table)
        self.offset_table = TransformInputOffsetTable(meta_dbconn, create_table=create_meta_table)

    def create_table(self, name: str, table_store: TableStore) -> DataTable:
        assert name not in self.tables

        primary_schema = table_store.get_primary_schema()
        meta_schema = table_store.get_meta_schema()

        res = DataTable(
            name=name,
            meta_dbconn=self.meta_dbconn,
            meta_table=MetaTable(
                dbconn=self.meta_dbconn,
                name=name,
                primary_schema=primary_schema,
                meta_schema=meta_schema,
                create_table=self.create_meta_table,
            ),
            table_store=table_store,
            event_logger=self.event_logger,
        )

        self.tables[name] = res

        return res

    def get_or_create_table(self, name: str, table_store: TableStore) -> DataTable:
        if name in self.tables:
            return self.tables[name]
        else:
            return self.create_table(name, table_store)

    def get_table(self, name: str) -> DataTable:
        return self.tables[name]
