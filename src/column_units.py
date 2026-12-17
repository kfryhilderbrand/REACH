"""Helpers for explicit units in CSV headers."""


def with_unit(column: str, unit: str) -> str:
    return f"{column} [{unit}]"


def strip_unit(column: str) -> str:
    if column.endswith("]") and " [" in column:
        return column.rsplit(" [", 1)[0]
    return column


def strip_units_from_columns(df):
    return df.rename(columns={column: strip_unit(column) for column in df.columns})
