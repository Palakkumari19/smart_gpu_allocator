"""Bounded instrumentation for a single browser. Never imported by research runs."""

from collections import deque
from functools import lru_cache
import json
from pathlib import Path
from fastapi import HTTPException
from simulation.environment import GPUEnvironment
from workload.task_generator import EnhancedTask


@lru_cache(maxsize=1)
def traces():
    path = Path(__file__).resolve().parents[1] / "frontend/src/console/data/traces.json"
    if not path.exists():
        raise HTTPException(503, "Replay extract unavailable")
    return json.loads(path.read_text())


def plan(source, size, sample):
    if source == "sample":
        return [
            dict(at=0, gb=m, steps=t, priority="medium") for m, t in (sample * 4)[:size]
        ]
    return traces()[source]["rows"][:size]


class LiveEnvironment(GPUEnvironment):
    def __init__(self, scheduler):
        super().__init__(scheduler)
        self.attach_workload_trace([])
        self.set_eval_mode()
        self.pending = []
        self.bids = {}
        self.jobs = {}
        self.transitions = deque(maxlen=40)
        self.holds = {}
        self.interventions = 0
        self.samples = deque(maxlen=60)

    def queue(self, task):
        task.id = f"video_{self.total_tasks + 1:04d}"
        self.add_task(task)
        self.jobs[task.id] = dict(
            arrival=self.time_step,
            execution_steps=task.execution_time,
            first=None,
            end=None,
            gpu=None,
            track=[],
            preemptions=0,
            progress=0,
        )
        self._record_event(f"{task.id} queued · {task.memory_required:.2f} GB", "info")
        return task.id

    def arrive(self, source):
        while self.pending and self.pending[0]["at"] <= self.time_step:
            row = self.pending.pop(0)
            task = EnhancedTask(
                "LLM" if source == "burst" else "Video",
                row["gb"],
                row["steps"],
                source,
                row["priority"],
            )
            task.profile_name = source
            self.queue(task)

    def _schedule_task(self, task):
        before = self.last_marl_decision
        placed = super()._schedule_task(task)
        if self.last_marl_decision is not before:
            self.bids[task.id] = dict(self.last_marl_decision, step=self.time_step)
        if placed:
            self.jobs[task.id]["gpu"] = self.task_queue.get_assigned_gpu(task.id)
        return placed

    def log_transition(self, gpu, action, task=None):
        self.transitions.appendleft(
            dict(
                step=self.time_step,
                gpu=gpu.id,
                action=action,
                task=task.id if task else None,
                progress=task.execution_progress if task else None,
                queue=len(gpu.task_queue),
                memory=gpu.current_memory,
            )
        )
        self._record_event(f"GPU {gpu.id} · {action} {task.id if task else ''}", "info")

    def hold(self, gpu):
        risk = gpu.get_risk_state()
        risk.is_quarantined = True
        risk.quarantine_reason = "Demo admission hold"
        self.holds[gpu.id] = self.time_step + 5

    def intervene(self, index, action):
        if self.interventions >= 12:
            raise HTTPException(409, "Reset to run more fault drills")
        gpu = self.gpus[index]
        with self._step_lock, self.task_queue._lock, gpu._lock:
            if action == "recover":
                if gpu.crashed:
                    gpu.recover()
                if gpu.id in self.holds:
                    self.holds.pop(gpu.id)
                    gpu.get_risk_state().is_quarantined = False
            elif action == "quarantine":
                self.hold(gpu)
            elif action == "migrate":
                if not gpu.running_tasks or gpu.crashed:
                    raise HTTPException(409, "Choose a device with a running task")
                task = gpu.running_tasks[0]
                # Release one reservation before retrying through the ordinary scheduler.
                gpu.running_tasks.remove(task)
                gpu.current_memory = round(gpu.current_memory - task.memory_required, 4)
                task.preempted = True
                task.preemption_count += 1
                gpu.total_preemptions += 1
                gpu.record_preemption_event()
                self.task_queue.fail_task(task.id, retry=True)
                self.jobs[task.id]["gpu"] = None
                self.jobs[task.id]["preemptions"] += 1
                self.hold(gpu)
                self.log_transition(gpu, "Released for retry", task)
            else:
                if gpu.crashed:
                    raise HTTPException(409, "Device is already recovering")
                if action == "thermal":
                    gpu.temperature = gpu.crash_threshold_temp
                gpu.crash()
                gpu.crash_cooldown_timer = 5
                for task in gpu.running_tasks:
                    task.preempted = True
                    task.preemption_count += 1
                    gpu.preempted_tasks.append(task)
                    gpu.total_preemptions += 1
                    self.jobs[task.id]["preemptions"] += 1
                    self.jobs[task.id]["manual"] = True
                    self.log_transition(gpu, "Suspended", task)
                gpu.running_tasks.clear()
            gpu.update_risk()
            self.interventions += 1
            self.log_transition(gpu, action.capitalize())

    def busy(self):
        return (
            self.pending
            or self.has_pending_work()
            or self.holds
            or any(g.crashed for g in self.gpus)
        )

    def step(self):
        down = {g.id for g in self.gpus if g.crashed}
        super().step()
        for gpu in self.gpus:
            if gpu.id in down and not gpu.crashed:
                self.log_transition(gpu, "Recovered")
            if gpu.id in self.holds:
                if self.time_step >= self.holds[gpu.id]:
                    self.holds.pop(gpu.id)
                    gpu.get_risk_state().is_quarantined = False
                    gpu.update_risk()
                    self.log_transition(gpu, "Admission hold ended")
                else:
                    gpu.get_risk_state().is_quarantined = True
        for tid, (task, meta) in self.task_queue.get_all_tasks().items():
            job = self.jobs[tid]
            suspended = any(task in g.preempted_tasks for g in self.gpus)
            if (
                suspended
                and not job.get("paused", False)
                and not job.pop("manual", False)
            ):
                job["preemptions"] += 1
            job["paused"] = suspended
            if job["end"] is not None:
                continue
            ran = task.execution_progress > job["progress"]
            if ran:
                if job["first"] is None:
                    job["first"] = self.time_step
                elif job["track"] and job["track"][-1] != job["gpu"]:
                    self.log_transition(
                        next(g for g in self.gpus if g.id == job["gpu"]),
                        "Resumed",
                        task,
                    )
            if meta.completion_time:
                job["end"] = self.time_step
            job["track"].append(job["gpu"] if ran else -1 if task.preempted else None)
            job["progress"] = task.execution_progress
        self.samples.append(
            [self.time_step, *[round(g.utilization, 1) for g in self.gpus]]
        )

    def instrument(self, state, tasks):
        for row, g in zip(state["gpus"], self.gpus):
            row.update(
                allocated=g.current_memory,
                capacity=g.memory_capacity,
                suspended=[t.id for t in g.preempted_tasks],
                hold=max(0, self.holds.get(g.id, 0) - self.time_step),
                timer=g.crash_cooldown_timer,
            )
        for row in tasks:
            job = self.jobs[row["task_id"]]
            row.update(job)
            if job["end"] is None and any(
                t.id == row["task_id"] for g in self.gpus for t in g.preempted_tasks
            ):
                row["status"] = "PREEMPTED"
        return dict(
            transitions=list(self.transitions),
            bids=list(self.bids.values()),
            samples=list(self.samples),
            future=len(self.pending),
            interventions=self.interventions,
        )
