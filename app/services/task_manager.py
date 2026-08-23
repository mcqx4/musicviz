"""
MusicViz — Task Manager (Thread-Safe)
Author: Artem Protasov
Copyright (c) 2026 Artem Protasov. Released under the MIT License.
"""
import threading
import uuid
from datetime import datetime, timezone

from app.models.schemas import TaskStatus, TaskResponse, VideoResult


class TaskInfo:
    def __init__(self, task_id: str):
        self.task_id = task_id
        self.status = TaskStatus.PENDING
        self.progress = 0
        self.created_at = datetime.now(timezone.utc)
        self.completed_at: datetime | None = None
        self.result: VideoResult | None = None
        self.error: str | None = None

    def to_response(self) -> TaskResponse:
        return TaskResponse(
            task_id=self.task_id,
            status=self.status,
            progress=self.progress,
            created_at=self.created_at,
            completed_at=self.completed_at,
            result=self.result,
            error=self.error,
        )


class TaskManager:
    """Thread-safe in-memory task storage."""

    def __init__(self):
        self._tasks: dict[str, TaskInfo] = {}
        self._lock = threading.Lock()

    def create_task(self) -> TaskInfo:
        task_id = uuid.uuid4().hex[:16]
        task = TaskInfo(task_id)
        with self._lock:
            self._tasks[task_id] = task
        return task

    def get_task(self, task_id: str) -> TaskInfo | None:
        with self._lock:
            return self._tasks.get(task_id)

    def update_progress(self, task_id: str, progress: int):
        with self._lock:
            task = self._tasks.get(task_id)
            if task:
                task.progress = progress
                if task.status == TaskStatus.PENDING:
                    task.status = TaskStatus.PROCESSING

    def complete_task(self, task_id: str, result: VideoResult):
        with self._lock:
            task = self._tasks.get(task_id)
            if task:
                task.status = TaskStatus.COMPLETED
                task.progress = 100
                task.completed_at = datetime.now(timezone.utc)
                task.result = result

    def fail_task(self, task_id: str, error: str):
        with self._lock:
            task = self._tasks.get(task_id)
            if task:
                task.status = TaskStatus.FAILED
                task.completed_at = datetime.now(timezone.utc)
                task.error = error


task_manager = TaskManager()
