import pandas as pd

from datapipe.step.update_external_table import update_external_table


class EmptyMeta:
    def get_changes_for_store_chunk(self, *_args, **_kwargs):
        empty = pd.DataFrame()
        return empty, empty, empty, empty

    def get_stale_idx(self, *_args, **_kwargs):
        return []

    def update_rows(self, _df):
        raise AssertionError("no-op chunks must not update metadata")


class EmptyStore:
    def read_rows_meta_pseudo_df(self, **_kwargs):
        yield pd.DataFrame()

    def hash_rows(self, df):
        return df


class EmptyTable:
    name = "test"
    table_store = EmptyStore()
    meta = EmptyMeta()
    event_logger = None


def test_update_external_table_skips_empty_metadata_updates():
    update_external_table(None, EmptyTable())
