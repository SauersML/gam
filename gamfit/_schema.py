from __future__ import annotations

from dataclasses import dataclass
from html import escape

from .errors import SchemaMismatchError


@dataclass(frozen=True, slots=True)
class SchemaIssue:
    """One reason why a model cannot predict from a table.

    ``kind`` is ``"missing_column"``, ``"non_finite"``, ``"missing_level"``, ``"unseen_level"``
    or ``"schema_mismatch"``: the column holds another type than in the training table.
    ``message`` says it in words, with the first row that has the problem.
    """

    kind: str
    message: str
    column: str


@dataclass(frozen=True, slots=True)
class SchemaCheck:
    """What :meth:`Model.check` found. It is true when nothing keeps the model from predicting.

    >>> check = model.check(rows)
    >>> if not check:
    ...     check.raise_for_error()
    """

    issues: tuple[SchemaIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues

    def __bool__(self) -> bool:
        return self.ok

    def raise_for_error(self) -> None:
        """Raise a :class:`~gamfit.errors.SchemaMismatchError` with every message, if any."""
        if self.issues:
            raise SchemaMismatchError("; ".join(issue.message for issue in self.issues))

    def _repr_html_(self) -> str:
        if not self.issues:
            return (
                "<div style='font-family: ui-sans-serif, system-ui, sans-serif;'>"
                "<strong>SchemaCheck</strong><p style='margin:0.5rem 0 0 0;'>OK</p></div>"
            )
        rows = "".join(
            "<tr>"
            f"<td>{escape(issue.kind)}</td>"
            f"<td>{escape(issue.column)}</td>"
            f"<td>{escape(issue.message)}</td>"
            "</tr>"
            for issue in self.issues
        )
        return (
            "<div style='font-family: ui-sans-serif, system-ui, sans-serif;'>"
            "<strong>SchemaCheck</strong>"
            "<table style='margin-top:0.5rem;border-collapse:collapse;'>"
            "<thead><tr><th>kind</th><th>column</th><th>message</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div>"
        )
