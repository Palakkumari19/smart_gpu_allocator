from simulation.environment import GPUEnvironment
from simulation.gpu import GPU
from simulation.task import Task


def test_preemption_then_cooldown_keeps_one_copy_and_one_reservation():
    gpu = GPU(1)
    gpu.enable_deterministic_physics()
    gpu.is_warmed_up = True
    task = Task()
    task.id = "resumable"
    task.memory_required = 3
    task.execution_time = 4
    assert gpu.assign_task(task)
    gpu.process_tasks()
    assert task.execution_progress == 1
    assert gpu.preempt_task(task.id)
    gpu.crash()
    gpu.crash_cooldown_timer = 1
    gpu.process_tasks()
    assert gpu.task_queue == [task]
    assert gpu.current_memory == 3
    gpu.process_tasks()
    assert task.execution_progress == 2
    assert gpu.running_tasks == [task]
    assert gpu.current_memory == 3
    for _ in range(4):
        gpu.process_tasks()
    assert gpu.completed_tasks == 1
    assert gpu.current_memory == 0
    assert not gpu.preempted_tasks


def test_thermal_recovery_resumes_every_parallel_task():
    gpu = GPU(1)
    gpu.enable_deterministic_physics()
    gpu.is_warmed_up = True
    for _ in range(gpu.max_parallel_tasks):
        task = Task()
        task.memory_required = 2
        task.execution_time = 3
        assert gpu.assign_task(task)
    gpu.process_tasks()
    gpu.temperature = gpu.crash_threshold_temp
    gpu.process_tasks()
    assert gpu.crashed
    for _ in range(12):
        gpu.process_tasks()
    assert gpu.completed_tasks == gpu.max_parallel_tasks
    assert not gpu.preempted_tasks
    assert gpu.current_memory == 0


def test_round_robin_skips_crashed_gpu_and_serves_it_after_recovery():
    env = GPUEnvironment(scheduler="round_robin")
    env.gpus[1].crash()
    placements = []
    for i in range(10):
        if i == 6:
            env.gpus[1].recover()
        task = env.generate_task()
        task.id = f"job-{i}"
        task.memory_required = 1
        assert env.round_robin_scheduler(task)
        placements.append(
            next(j for j, gpu in enumerate(env.gpus) if task in gpu.task_queue)
        )
    assert placements[:6] == [0, 2, 3] * 2
    assert sorted(placements[6:]) == [0, 1, 2, 3]


def test_cooldown_does_not_publish_a_false_completion():
    env = GPUEnvironment(scheduler="fcfs")
    env.enable_deterministic_physics()
    env.set_fault_injection_enabled(False)
    env.attach_workload_trace([[] for _ in range(12)])
    task = env.generate_task()
    task.execution_time = 4
    gpu = env.gpus[0]
    gpu.is_warmed_up = True
    assert env._try_assign(gpu, task)
    env.step()
    gpu.temperature = 90
    env.step()
    assert gpu.crashed
    assert task.id not in env.task_queue.completed_tasks
    gpu.recover()
    for _ in range(4):
        env.step()
    assert task.id in env.task_queue.completed_tasks
    assert gpu.completed_tasks == 1
    assert gpu.current_memory == 0
