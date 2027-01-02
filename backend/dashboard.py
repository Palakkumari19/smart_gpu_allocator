"""Dashboard serialization shared by local and public services."""

import time
from datetime import datetime, timezone
from typing import Optional


def serialize_tasks(
    env, limit: int = 50, status_filter: Optional[str] = None, offset: int = 0
) -> tuple:
    """Return total count and formatted list of tasks from environment task queue."""
    tasks_output = []
    with env.task_queue._lock:
        all_tasks = env.task_queue.get_all_tasks()
        sorted_items = sorted(
            all_tasks.items(),
            key=lambda item: item[1][1].arrival_time if (item[1] and item[1][1]) else 0,
            reverse=True,
        )

        filtered = []
        for task_id, (task, meta) in sorted_items:
            task_status_str = (
                meta.status.value if (meta and hasattr(meta, "status")) else "UNKNOWN"
            )
            if status_filter and task_status_str != status_filter:
                continue
            filtered.append((task_id, task, meta, task_status_str))

        total_count = len(filtered)
        paginated = filtered[offset : offset + limit]

        now = time.time()
        for task_id, task, meta, task_status_str in paginated:
            start_t = meta.start_time if meta else None
            comp_t = meta.completion_time if meta else None
            duration = None
            if start_t and comp_t:
                duration = round(comp_t - start_t, 3)
            elif start_t:
                duration = round(now - start_t, 3)

            sub_iso = (
                datetime.fromtimestamp(meta.arrival_time, timezone.utc).isoformat()
                if (meta and meta.arrival_time)
                else None
            )
            start_iso = (
                datetime.fromtimestamp(meta.start_time, timezone.utc).isoformat()
                if (meta and meta.start_time)
                else None
            )
            comp_iso = (
                datetime.fromtimestamp(meta.completion_time, timezone.utc).isoformat()
                if (meta and meta.completion_time)
                else None
            )

            tasks_output.append(
                {
                    "task_id": task_id,
                    "status": task_status_str,
                    "requested_memory_gb": getattr(task, "memory_required", 0.0),
                    "priority": getattr(task, "priority", "medium"),
                    "workload_type": getattr(task, "task_type", "Video"),
                    "profile_name": getattr(task, "profile_name", "Medium"),
                    "description": getattr(task, "description", ""),
                    "submission_time": sub_iso,
                    "start_time": start_iso,
                    "completion_time": comp_iso,
                    "duration": duration,
                    "assigned_gpu": meta.assigned_gpu if meta else None,
                    "retry_count": meta.retry_count if meta else 0,
                    "failure_reason": getattr(meta, "failure_reason", None)
                    if hasattr(meta, "failure_reason")
                    else None,
                }
            )

    return total_count, tasks_output
