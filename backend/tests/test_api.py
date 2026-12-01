"""API tests against mocks (owner: C). Needs httpx for TestClient."""

import os

os.environ["MOCK_A"] = "1"
os.environ["MOCK_B"] = "1"

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

client = TestClient(app)
STRONG = "word " * 80
WEAK = "not sure"


def start(n=3, itype="mixed"):
    r = client.post("/api/session", data={"jd_text": "ML Engineer JD", "interview_type": itype,
                                           "num_questions": str(n), "resume_text": "my resume"})
    assert r.status_code == 200, r.text
    return r.json()["session_id"]


def test_health():
    assert client.get("/api/health").json()["status"] == "ok"


def test_full_flow_with_follow_up():
    sid = start(n=3)
    q1 = client.get(f"/api/session/{sid}/question").json()
    assert q1["number"] == 1 and q1["total"] == 3 and q1["context"]
    # Refresh returns the same question.
    assert client.get(f"/api/session/{sid}/question").json()["question"]["id"] == q1["question"]["id"]

    fb = client.post(f"/api/session/{sid}/answer", json={"question_id": q1["question"]["id"], "answer": WEAK}).json()
    assert fb["score"] == 2

    q2 = client.get(f"/api/session/{sid}/question").json()
    assert q2["question"]["is_follow_up"] is True
    client.post(f"/api/session/{sid}/answer", json={"question_id": q2["question"]["id"], "answer": STRONG})

    q3 = client.get(f"/api/session/{sid}/question").json()
    client.post(f"/api/session/{sid}/answer", json={"question_id": q3["question"]["id"], "answer": STRONG})

    assert client.get(f"/api/session/{sid}/question").json()["done"] is True
    report = client.get(f"/api/session/{sid}/report").json()
    assert len(report["per_question"]) == 3


def test_errors():
    assert client.get("/api/session/nope/question").status_code == 404
    r = client.post("/api/session", data={"jd_text": "x"})
    assert r.status_code == 422
    sid = start()
    q = client.get(f"/api/session/{sid}/question").json()["question"]
    assert client.post(f"/api/session/{sid}/answer", json={"question_id": "wrong", "answer": "hi"}).status_code == 409
    assert client.get(f"/api/session/{sid}/report").status_code == 409
    assert q
