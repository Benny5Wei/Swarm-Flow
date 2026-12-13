"""Publish progress for one generator process without sharing state with other runs."""
import json
import logging
import os
from pathlib import Path
import tempfile
import uuid

from bench_snapshot import process_token, timestamp


class BenchJob:
    def __init__(self, root, task, title, output):
        root = Path(root).resolve()
        self.output = Path(output).resolve()
        self.id = uuid.uuid4().hex
        self.path = root / "system/bench-jobs" / (self.id + ".json")
        display_path = self.output.relative_to(root) if self.output.is_relative_to(root) else self.output
        self.record = dict(schema="bench-job-v1", id=self.id, task=task, title=title, output=str(display_path),
                           started_at=timestamp(), pid=os.getpid(), process_token=process_token(os.getpid()),
                           gpu=os.environ.get("BENCH_GPU_LABEL"), status="running")

    def stage(self, name):
        self.record.update(stage=name, updated_at=timestamp())
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", dir=self.path.parent, delete=False, encoding="utf-8") as stream:
                temporary = Path(stream.name)
                try:
                    json.dump(self.record, stream, ensure_ascii=False, allow_nan=False)
                    stream.flush()
                    os.replace(temporary, self.path)
                finally:
                    temporary.unlink(missing_ok=True)
        except OSError as exc:
            logging.warning("无法写入 bench 进度 %s: %s", self.id, exc)

    def __enter__(self):
        self.stage("准备任务")
        return self

    def publish(self, ready):
        # The marker moves with the verified output. Readers can reconcile a crash
        # between the atomic publication and the final status update.
        if self.output.exists():
            raise FileExistsError(self.output)
        (ready / "generation-job.json").write_text(json.dumps({"job_id": self.id}) + "\n", encoding="utf-8")
        ready.rename(self.output)
        self.record["status"] = "completed"
        self.stage("实例已发布")

    def __exit__(self, kind, error, traceback):
        if self.record["status"] != "completed":
            self.record["status"] = "failed" if error is not None else "incomplete"
            self.record["error"] = str(error) if error is not None else "生成器退出时尚未发布实例"
            self.stage(self.record["stage"])
