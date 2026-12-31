"""Strict Zero-Privilege Closed-Loop Evaluation Harness & Process Score Calculator for CoFly-S."""

from .process_score import (
    compute_process_score,
    format_process_score_report,
    run_unmodified_evaluator,
)
from .task_registry import (
    SELECTED_9_TASKS,
    TaskConfig,
    list_supported_tasks,
    resolve_task_config,
)
from .zero_priv_env import (
    ACTION_SCHEMA,
    ZeroPrivilegeSession,
    assert_zero_privilege_payload,
)

__all__ = [
    "ACTION_SCHEMA",
    "SELECTED_9_TASKS",
    "TaskConfig",
    "ZeroPrivilegeSession",
    "assert_zero_privilege_payload",
    "compute_process_score",
    "format_process_score_report",
    "list_supported_tasks",
    "resolve_task_config",
    "run_unmodified_evaluator",
]
