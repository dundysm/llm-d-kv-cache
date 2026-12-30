"""Child processes must stop on shutdown: on their own, even if nobody reads what they queued, or killed."""

import logging
import multiprocessing
import os
import signal
import time

import evictor as evictor_module
import pytest
from evictor import stop_processes
from processes.crawler import crawler_process
from processes.deleter import deleter_process
from utils.pipe_queue import PipeQueue

# More paths than a pipe buffers, so the queue's feeder thread cannot flush them.
ITEMS = 1500

CONFIG = {
    "file_queue_min_size": ITEMS,
    "file_queue_maxsize": ITEMS,
    "file_access_time_threshold_minutes": 60,
    "deletion_batch_size": 100,
    "dry_run": False,
}


def _cold_files(root, count, per_dir):
    for i in range(count):
        parent = root / "model_r0" / "abc" / f"{i // per_dir:04d}_g0"
        parent.mkdir(parents=True, exist_ok=True)
        path = parent / f"{i:064x}.bin"
        path.write_bytes(b"x")
        os.utime(path, (1, 1))


def _assert_exits_on_shutdown(process, unread, shutdown_event, feed=(), into=None):
    process.start()
    try:
        for item in feed:  # after start(), so that fork sees no feeder thread
            into.put(item)
        deadline = time.monotonic() + 30
        while not unread():
            assert time.monotonic() < deadline, "nothing was queued"
            time.sleep(0.05)
        shutdown_event.set()
        process.join(10)
        assert not process.is_alive(), "still running after shutdown"
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.kill()
            process.join()


@pytest.mark.parametrize("unread", ["files", "folders"])
def test_crawler_exits_with_unread_queue(tmp_path, unread):
    deletion, shutdown = multiprocessing.Event(), multiprocessing.Event()
    files = multiprocessing.Queue(maxsize=ITEMS)
    folders, results = PipeQueue(), PipeQueue()  # must outlive start() under spawn
    if unread == "files":
        _cold_files(tmp_path, ITEMS, per_dir=ITEMS)
        deletion.set()
    else:
        for i in range(ITEMS):
            (tmp_path / "model_r0" / "abc" / f"{i:04d}_g0").mkdir(parents=True)

    process = multiprocessing.Process(
        target=crawler_process,
        args=(0, (0, 15), tmp_path, CONFIG, deletion, files, results, shutdown, folders),
    )
    _assert_exits_on_shutdown(process, files.full if unread == "files" else folders._reader.poll, shutdown)


def test_deleter_exits_with_unread_folder_queue(tmp_path):
    deletion, shutdown = multiprocessing.Event(), multiprocessing.Event()
    deletion.set()
    files = multiprocessing.Queue()
    folders, results = PipeQueue(), PipeQueue()
    _cold_files(tmp_path, ITEMS, per_dir=1)
    files.cancel_join_thread()  # a failing deleter must not hang pytest too
    process = multiprocessing.Process(
        target=deleter_process,
        args=(1, tmp_path, CONFIG, deletion, files, results, shutdown, folders),
    )
    _assert_exits_on_shutdown(process, folders._reader.poll, shutdown, map(str, tmp_path.rglob("*.bin")), files)


def _ignore_sigterm_and_hang():
    # What a forked child inherits from the evictor: SIGTERM only sets the
    # shutdown events, and the child keeps running.
    signal.signal(signal.SIGTERM, lambda *_: None)
    while True:
        time.sleep(0.1)


def _hanging_children(count):
    ctx = multiprocessing.get_context("fork")
    children = [ctx.Process(target=_ignore_sigterm_and_hang, name=f"Hung-P{i + 1}") for i in range(count)]
    for child in children:
        child.start()
    return children


def test_stop_processes_kills_child_that_ignores_sigterm():
    (child,) = _hanging_children(1)
    try:
        survivors = stop_processes([child], logging.getLogger("test"), grace=0.5, kill_wait=5.0)
        assert survivors == []
        assert child.exitcode == -signal.SIGKILL
    finally:
        if child.is_alive():
            child.kill()
            child.join()


def test_stop_processes_shares_one_deadline():
    children = _hanging_children(4)
    try:
        started = time.monotonic()
        survivors = stop_processes(children, logging.getLogger("test"), grace=1.0, kill_wait=5.0)
        elapsed = time.monotonic() - started
        assert survivors == []
        # One grace period in total, not one per child.
        assert elapsed < 3.0, f"shutdown took {elapsed:.1f}s"
        assert all(child.exitcode == -signal.SIGKILL for child in children)
    finally:
        for child in children:
            if child.is_alive():
                child.kill()
                child.join()


def test_stop_processes_does_not_kill_children_that_exit(caplog):
    child = multiprocessing.get_context("fork").Process(target=time.sleep, args=(0.2,), name="Quick-P1")
    child.start()
    survivors = stop_processes([child], logging.getLogger("test"), grace=10.0, kill_wait=5.0)
    assert survivors == []
    assert child.exitcode == 0
    assert "killing" not in caplog.text


class _Unkillable:
    """A child blocked in the kernel, which SIGKILL cannot end."""

    name = "Stuck-P1"

    def join(self, timeout=None):
        pass

    def is_alive(self):
        return True

    def kill(self):
        pass


def test_stop_processes_reports_child_that_survives_sigkill(caplog):
    child = _Unkillable()
    survivors = stop_processes([child], logging.getLogger("test"), grace=0.0, kill_wait=0.0)
    assert survivors == [child]
    assert "Stuck-P1 did not exit after SIGKILL" in caplog.text


def test_main_exits_without_joining_children_that_survive(tmp_path, monkeypatch):
    class Evictor:
        def __init__(self, config):
            pass

        def run(self):
            return False

    class Exited(Exception):
        pass

    def fake_exit(code):
        raise Exited(code)

    monkeypatch.setenv("PVC_MOUNT_PATH", str(tmp_path))
    monkeypatch.setattr(evictor_module, "PVCEvictor", Evictor)
    monkeypatch.setattr(evictor_module, "setup_logging", lambda *_: None)
    monkeypatch.setattr(evictor_module.logging, "shutdown", lambda: None)
    monkeypatch.setattr(evictor_module.os, "_exit", fake_exit)

    with pytest.raises(Exited) as exited:
        evictor_module.main()
    assert exited.value.args == (1,)
