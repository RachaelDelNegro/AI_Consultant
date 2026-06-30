"""Schema contracts shared by the UI and data pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable


@dataclass(frozen=True)
class SchemaMapping:
    """The explicit role assigned to every column used by InsightFlow.

    Protected attributes are intentionally separate from model features. They are
    retained for future auditing but are not passed to the preprocessing pipeline.
    """

    target: str
    id_column: str | None = None
    protected_attributes: tuple[str, ...] = field(default_factory=tuple)
    numeric_features: tuple[str, ...] = field(default_factory=tuple)
    categorical_features: tuple[str, ...] = field(default_factory=tuple)
    positive_target: Any = 1

    @property
    def features(self) -> tuple[str, ...]:
        return self.numeric_features + self.categorical_features

    @property
    def mapped_columns(self) -> tuple[str, ...]:
        columns: list[str] = [self.target]
        if self.id_column:
            columns.append(self.id_column)
        columns.extend(self.protected_attributes)
        columns.extend(self.features)
        return tuple(dict.fromkeys(columns))

    def role_errors(self, available_columns: Iterable[str]) -> list[str]:
        """Return human-readable schema errors without raising from the UI."""

        available = set(available_columns)
        errors: list[str] = []
        roles = {
            "target": (self.target,),
            "ID": (self.id_column,) if self.id_column else (),
            "protected": self.protected_attributes,
            "numeric": self.numeric_features,
            "categorical": self.categorical_features,
        }

        missing = [column for column in self.mapped_columns if column not in available]
        if missing:
            errors.append(f"Mapped columns are missing from the dataset: {', '.join(missing)}.")

        seen: dict[str, str] = {}
        for role, columns in roles.items():
            for column in columns:
                if column in seen:
                    errors.append(
                        f"'{column}' is assigned to both {seen[column]} and {role}; roles must be exclusive."
                    )
                seen[column] = role

        if not self.features:
            errors.append("At least one numeric or categorical feature is required.")
        return errors
