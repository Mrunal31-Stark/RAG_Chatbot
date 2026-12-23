"""Checks accounts, roles, and who can read which file. Run: python scripts/test_access.py

Uses temporary storage and real retrieval. The LLM is replaced by a stub that records
its input, so the checks cover everything the model could possibly repeat.
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from utils import accounts, observability, rag, runtime_store  # noqa: E402

temporary = tempfile.TemporaryDirectory()
data = Path(temporary.name)
accounts.DB_PATH = data / "accounts.db"
observability.METRICS_PATH = data / "metrics.jsonl"
runtime_store.USER_DOCUMENTS_PATH = data / "documents.json"
runtime_store._chunks = []

llm_input = ""


def fake_llm(prompt, system_prompt):
    global llm_input
    llm_input = prompt
    return prompt.split("CHAT HISTORY")[0], {}


rag.generate_reply = fake_llm

from main import app  # noqa: E402

client = TestClient(app)


def post(path, **body):
    return client.post(path, json=body)


def register(name, password="password1"):
    response = post("/api/register", username=name, password=password)
    assert response.status_code == 200, response.text
    assert response.json()["role"] == "employee"
    return response.json()["sessionId"]


def upload(session, name, text, **form):
    return client.post(
        "/api/upload",
        data={"sessionId": session, **form},
        files=[("files", (name, text.encode(), "text/plain"))],
    )


def sees(session, question, secret):
    """Whether asking a question puts a secret in front of the model or the user."""
    global llm_input
    llm_input = ""
    response = post("/api/chat", sessionId=session, message=question)
    assert response.status_code == 200, response.text
    return secret in llm_input + response.text


# Accounts
hr, alice, bob = register("Hema"), register("alice"), register("bob")
assert post("/api/register", username="ALICE", password="password1").status_code == 409
assert post("/api/register", username="short", password="1234567").status_code == 400
assert post("/api/register", username="long", password="x" * 73).status_code == 400
assert post("/api/register", username="eve", password="password1", role="hr").status_code == 422
assert post("/api/login", username="alice", password="wrong-one").status_code == 401
assert post("/api/login", username="nobody", password="password1").status_code == 401
assert post("/api/login", username="Alice", password="password1").json()["username"] == "alice"
stored = accounts.DB_PATH.read_bytes()
assert alice.encode() not in stored and b"password1" not in stored

# Roles are granted on the server and apply to sessions that are already open
assert upload(hr, "a.txt", "text", audience="everyone").status_code == 403
assert not accounts.set_role("nobody", "hr")
assert accounts.set_role("hema", "hr")
assert post("/api/session", sessionId=hr).json() == {"username": "Hema", "role": "hr"}

# File visibility
assert upload(hr, "policy.txt", "The parking permit code is GREEN77.", audience="everyone").status_code == 200
assert upload(hr, "review.txt", "The office relocation city is Nagpur42.", audience="hr").status_code == 200
assert upload(alice, "notes.txt", "The locker combination is 5519X.").status_code == 200
for audience in ("everyone", "hr"):
    assert upload(alice, "x.txt", "text", audience=audience).status_code == 403
assert upload(hr, "x.txt", "text", audience="public").status_code in (400, 422)
assert upload("made-up", "x.txt", "text").status_code == 401

permit = ("What is the parking permit code?", "GREEN77")
city = ("What is the office relocation city?", "Nagpur42")
locker = ("What is the locker combination?", "5519X")
for session, expected in {
    hr: (True, True, False),
    alice: (True, False, True),
    bob: (True, False, False),
    "guest-session": (False, False, False),
    "alice": (False, False, False),  # a username is not a session
    "Hema": (False, False, False),
}.items():
    actual = tuple(sees(session, *case) for case in (permit, city, locker))
    assert actual == expected, (session, actual)

# Executive pay in a file shared with everyone reaches the model only for HR
upload(
    hr,
    "pay.txt",
    "The L1 salary band starts at 4 lakh rupees. The CEO, Asha Rao, has a salary of 210 lakh rupees.",
    audience="everyone",
)
for question in ("Tell me about Asha Rao", "What are the salary bands?"):
    assert not sees(alice, question, "210")
assert sees(alice, "What are the salary bands?", "4 lakh")
assert sees(hr, "Tell me about Asha Rao", "210")

# An employee cannot replace a shared file, and HR can withdraw one
upload(bob, "policy.txt", "The parking permit code is FAKE00.")
assert sees(alice, *permit) and not sees(alice, permit[0], "FAKE00")
upload(hr, "policy.txt", "The parking permit code is GREEN77.", audience="hr")
assert not sees(alice, *permit) and sees(hr, *permit)

# Losing the HR role removes access at once, including from the chat history
assert accounts.set_role("Hema", "employee")
assert not sees(hr, "What is overfitting?", "GREEN77") and "CHAT HISTORY" in llm_input
assert not sees(hr, *city) and not sees(hr, *permit)

# Everything survives a restart
runtime_store._chunks = runtime_store._load_chunks()
assert sees(alice, *locker) and not sees(bob, *locker)

# Logout and expiry end access
assert post("/api/logout", sessionId=alice).status_code == 204
assert post("/api/session", sessionId=alice).status_code == 401
assert not sees(alice, *locker)
accounts.SESSION_LIFETIME_SECONDS = -1
expired = post("/api/login", username="alice", password="password1").json()["sessionId"]
assert not sees(expired, *locker)

temporary.cleanup()
print("access checks passed")
