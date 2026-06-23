"""CY014: Repeated terminal actions on the same DataFrame without .cache()."""

import ast
from collections import defaultdict
from copy import deepcopy

from cylint.models import Finding, RuleMeta, Severity
from cylint.rules import BaseRule, register_rule
from cylint.tracker import DataFrameTracker, find_root_name

# Actions that represent real work — count for CY014
TERMINAL_ACTIONS = frozenset({
    "count", "collect", "take", "first", "head",
    "toPandas", "toLocalIterator",
    # write terminals (when .write is chained):
    "save", "saveAsTable", "parquet", "csv", "json", "orc",
    "insertInto", "writeTo",
})

# Debug methods — excluded from CY014 action count, handled by CY012
DEBUG_ACTIONS = frozenset({"show", "display", "printSchema", "explain"})

CACHE_METHODS = frozenset({"cache", "persist"})


@register_rule
class RepeatedActionsRule(BaseRule):
    META = RuleMeta(
        rule_id="CY014",
        name="repeated-actions-no-cache",
        description="Multiple terminal actions without .cache() — recomputes full lineage each time",
        default_severity=Severity.CRITICAL,
    )

    def check(self, tree: ast.Module, tracker: DataFrameTracker, filepath: str) -> list[Finding]:
        path_actions = _collect_path_actions(tree.body, tracker)
        actions = _merge_path_actions(path_actions)

        # Emit findings
        findings = []
        for df_name, acts in actions.items():
            if len(acts) < 2:
                continue

            # Single source of truth: tracker knows cache status
            info = tracker.get_info(df_name)
            if info and info.has_cache:
                continue

            action_count = len(acts)
            action_names = [a[0] for a in acts]
            first_line = acts[0][1]

            display_names = ", ".join(f".{n}()" for n in action_names[:3])
            if action_count > 3:
                display_names += " ..."

            findings.append(Finding(
                rule_id=self.META.rule_id,
                severity=self.severity,
                message=(
                    f"DataFrame `{df_name}` has {action_count} terminal actions "
                    f"({display_names}) without .cache(). "
                    "Each action recomputes the full lineage from source. "
                    "Add .cache() before the first action, and .unpersist() when done."
                ),
                filepath=filepath,
                line=first_line,
                col=0,
                action_count=action_count,
            ))

        return findings


def _collect_path_actions(
    statements: list[ast.stmt],
    tracker: DataFrameTracker,
    states: list[dict[str, list[tuple[str, int]]]] | None = None,
) -> list[dict[str, list[tuple[str, int]]]]:
    """Collect terminal actions for each possible execution path."""
    if states is None:
        states = [{}]

    current_states = states
    for stmt in statements:
        if isinstance(stmt, ast.If):
            then_states = _collect_path_actions(stmt.body, tracker, _copy_states(current_states))
            else_body = stmt.orelse or []
            else_states = _collect_path_actions(else_body, tracker, _copy_states(current_states))
            current_states = then_states + else_states
            continue

        stmt_actions = _collect_statement_actions(stmt, tracker)
        if not stmt_actions:
            continue

        for state in current_states:
            for root, acts in stmt_actions.items():
                state.setdefault(root, []).extend(acts)

    return current_states


def _collect_statement_actions(
    statement: ast.stmt,
    tracker: DataFrameTracker,
) -> dict[str, list[tuple[str, int]]]:
    """Collect terminal actions from a single non-branch statement."""
    actions: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for node in _walk_statement_ordered(statement):
        if not isinstance(node, ast.Call):
            continue

        func = node.func
        if not isinstance(func, ast.Attribute):
            continue

        method = func.attr
        root = find_root_name(func.value)
        if root is None or not tracker.is_tracked(root):
            continue

        if method in CACHE_METHODS or method in DEBUG_ACTIONS:
            continue

        if method in TERMINAL_ACTIONS:
            actions[root].append((method, node.lineno))

    return actions


def _merge_path_actions(
    states: list[dict[str, list[tuple[str, int]]]],
) -> dict[str, list[tuple[str, int]]]:
    """Keep the action sequence from the path with the most actions per DataFrame."""
    merged: dict[str, list[tuple[str, int]]] = {}
    for state in states:
        for root, acts in state.items():
            previous = merged.get(root)
            if previous is None or len(acts) > len(previous):
                merged[root] = acts
    return merged


def _copy_states(
    states: list[dict[str, list[tuple[str, int]]]],
) -> list[dict[str, list[tuple[str, int]]]]:
    return deepcopy(states)


def _walk_statement_ordered(statement: ast.AST) -> list[ast.AST]:
    """Walk nodes for a statement without descending into nested if/else blocks."""
    nodes: list[ast.AST] = []

    def visit(node: ast.AST):
        nodes.append(node)
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.If):
                continue
            visit(child)

    visit(statement)
    nodes.sort(key=lambda n: (getattr(n, "lineno", 0), getattr(n, "col_offset", 0)))
    return nodes
