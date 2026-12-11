import numpy as np
from fastapi.testclient import TestClient

from whisper_diarize import server
from whisper_diarize.config import CHECK_USER
from whisper_diarize.jobs import JobQueue
from whisper_diarize.models import ModelPool
from whisper_diarize.options import Options
from whisper_diarize.pipeline import Sentence, Transcript


def test_users_take_turns_and_positions_follow_the_schedule():
    queue = JobQueue(ModelPool(), start=False)
    audio = np.zeros(16000, np.float32)
    a1, a2, a3 = (queue.create("alice", Options()) for _ in range(3))
    b1, b2 = (queue.create("bob", Options()) for _ in range(2))
    for job in (a1, a2, a3, b1, b2):
        queue.submit(job, audio)
    queue._last_served["alice"] = 1.0  # alice went last, so bob is first in line
    assert queue.schedule() == [b1, a1, b2, a2, a3]
    assert queue.position(a3) == 5


def test_proxy_secret_is_required_when_configured(monkeypatch):
    client = TestClient(server.app)
    monkeypatch.setattr(server.settings, "proxy_secret", "s3cret")
    assert client.get("/api/config").status_code == 403
    assert client.get("/api/config", headers={"X-Proxy-Secret": "nope"}).status_code == 403
    assert client.get("/api/config", headers={"X-Proxy-Secret": "s3cret"}).status_code == 200
    monkeypatch.setattr(server.settings, "proxy_secret", None)
    assert client.get("/api/config").status_code == 200


def test_jobs_are_private_to_their_user():
    client = TestClient(server.app)
    job_id = client.post("/api/jobs", json={}, headers={"X-Remote-User": "alice"}).json()["id"]
    assert client.get(f"/api/jobs/{job_id}", headers={"X-Remote-User": "alice"}).status_code == 200
    assert client.get(f"/api/jobs/{job_id}", headers={"X-Remote-User": "bob"}).status_code == 404
    assert client.delete(f"/api/jobs/{job_id}", headers={"X-Remote-User": "bob"}).status_code == 404


def test_status_counts_work_in_progress_but_not_rejected_requests(monkeypatch):
    client = TestClient(server.app)
    state = client.get("/api/status").json()
    assert state["busy"] is False and state["recording"] == 0

    monkeypatch.setattr(server.settings, "proxy_secret", "s3cret")
    before = server.activity.last_request
    assert client.get("/api/config").status_code == 403
    assert server.activity.last_request == before

    monkeypatch.setattr(server.activity, "uploads", 1)
    state = client.get("/api/status", headers={"X-Proxy-Secret": "s3cret"}).json()
    assert state["busy"] is True and state["uploading"] == 1


def test_health_checks_dont_count_as_activity():
    client = TestClient(server.app)
    before = server.activity.last_request
    client.get("/api/config", headers={"X-Remote-User": CHECK_USER})
    assert server.activity.last_request == before
    client.get("/api/config", headers={"X-Remote-User": "alice"})
    assert server.activity.last_request > before


def test_job_counts():
    queue = JobQueue(ModelPool(), start=False)
    queue.submit(queue.create("alice", Options()), np.zeros(16000, np.float32))
    queue.create("bob", Options())  # created, never uploaded: not work in progress
    assert queue.counts() == {"queued": 1, "running": 0, "unclaimed": 0}


def test_stopping_live_can_transcribe_the_whole_recording_again(monkeypatch):
    calls = []

    def run(audio, options, ctx, wait_s):
        calls.append((len(audio), options.diarize, wait_s))
        sentences = [Sentence(0, 1, None, "I think we should"), Sentence(1, 2, None, "ship it.")]
        return Transcript("en", 2.0, sentences)

    monkeypatch.setattr(server.pipeline, "run", run)
    client = TestClient(server.app)
    stop = {"diarize": False, "retranscribe": True}
    silence = np.zeros(32000, "<i2").tobytes()

    session_id = client.post("/api/live", json={}).json()["id"]
    client.post(f"/api/live/{session_id}/audio", content=silence)
    assert client.post(f"/api/live/{session_id}/stop", params=stop).json()["text"] == ""
    assert calls == []  # live heard no speech: nothing to transcribe again

    session_id = client.post("/api/live", json={}).json()["id"]
    client.post(f"/api/live/{session_id}/audio", content=silence)
    session = server.live.get(session_id, "local")
    assert session
    session.lines.append({"start": 0.0, "end": 1.0, "text": "I think."})
    response = client.post(f"/api/live/{session_id}/stop", params=stop).json()
    assert response["text"] == "I think we should ship it." and response["job_id"] is None
    assert calls == [(32000, False, 0)]  # no speaker labels, and no waiting for the GPU
