"""Native job lifecycle replaces the retired host-baseline publisher."""
import json
from threading import Event
from product import app


def test_running_native_job_cancel_terminates_worker(tmp_path, monkeypatch):
    queue = app.Queue(tmp_path)
    identifier = 'a' * 32
    job = tmp_path / identifier
    job.mkdir()
    (job / 'request.json').write_text(json.dumps({'sources': ['01.png'], 'orchestrator': 'native_synthesis'}))
    with queue.connect() as db:
        db.execute('INSERT INTO jobs VALUES(?,?,?)', (identifier, 'QUEUED', 0))
    killed = Event()

    class Process:
        def poll(self):
            return None

    def spawn(*args, **kwargs):
        (job / 'cancel.requested').write_text('{}')
        return Process()

    monkeypatch.setattr(app.subprocess, 'Popen', spawn)
    monkeypatch.setattr(queue, 'kill', lambda process=None: killed.set())
    queue.start()
    try:
        assert killed.wait(3), 'Cancellation did not terminate the child'
        for _ in range(100):
            if queue.status(identifier)['status'] == 'CANCELLED':
                break
            Event().wait(.01)
        assert queue.status(identifier)['status'] == 'CANCELLED'
    finally:
        queue.stop()
