"""The API and the agent, against a real database, with stand-ins for the models."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient
from helpers import ColourEmbedder, ScriptedTracker, write_video
from test_queue import settings_for

from rewind.agent.agent import Agent, AgentUnavailable
from rewind.api.app import create_app
from rewind.pipeline import process


@pytest.fixture
def settings(conn, tmp_path):
    # Nothing listens on port 9, so the agent is unavailable unless a test supplies one.
    settings = settings_for(conn, tmp_path / "data")
    return settings.model_copy(update={"ollama_url": "http://127.0.0.1:9"})


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings, ColourEmbedder())) as client:
        yield client


@pytest.fixture
def film(tmp_path):
    path = tmp_path / "film.mp4"
    write_video(path, [(10, 10, (0, 200, 0)), (4, 10, (200, 0, 0)), (10, 10, (0, 200, 0))])
    return path.read_bytes()


@pytest.fixture
def video_id(client, conn, settings, film):
    video_id = client.post("/api/videos", params={"name": "film.mp4"}, content=film).json()["id"]
    process(conn, video_id, ColourEmbedder(), ScriptedTracker(), settings)
    conn.execute(
        "INSERT INTO events (video_id, type, t_start, t_end, label) VALUES"
        " (%(v)s, 'person_appeared', 3, 4, NULL), (%(v)s, 'object_left', 11, 12, 'backpack')",
        {"v": video_id},
    )
    conn.commit()
    return video_id


def test_upload_is_stored_queued_and_listed(client, conn, settings, film):
    for _ in range(2):  # the same file twice is one video and one job
        reply = client.post("/api/videos", params={"name": "../../a.mp4"}, content=film)
        assert reply.status_code == 202
    (video,) = client.get("/api/videos").json()
    assert (video["name"], video["status"]) == ("a.mp4", "queued")
    assert conn.execute("SELECT count(*) FROM jobs").fetchone() == (1,)
    assert len(list((settings.data_dir / "videos").iterdir())) == 1


def test_bad_uploads_are_refused_and_leave_no_files(client, settings, film):
    def send(name, body):
        return client.post("/api/videos", params={"name": name}, content=body).status_code

    assert send("a.exe", film) == 415
    assert send("a.mp4", b"not a video") == 422
    settings.max_upload_gb = 1e-9
    assert send("a.mp4", film) == 413
    assert list((settings.data_dir / "videos").iterdir()) == []


def test_the_browser_can_ask_for_part_of_a_video(client, video_id):
    reply = client.get(f"/api/videos/{video_id}/file", headers={"Range": "bytes=100-199"})
    assert reply.status_code == 206
    assert len(reply.content) == 100


def test_thumbnails_are_served_and_nothing_else(client, video_id, settings):
    found = client.post("/api/ask", json={"question": "red"}).json()
    assert client.get(found["moments"][0]["thumb_url"]).status_code == 200
    video = next((settings.data_dir / "videos").iterdir()).name
    for path in (f"videos/{video}", f"thumbs/%2e%2e/videos/{video}", "%2e%2e/film.mp4"):
        assert client.get(f"/api/thumbs/{path}").status_code == 404


def test_search_finds_a_look_and_refuses_what_is_not_there(client, video_id):
    red = client.post("/api/ask", json={"question": "red"}).json()
    assert red["found"] and 10 <= red["moments"][0]["t"] < 14
    blue = client.post("/api/ask", json={"question": "blue"}).json()
    assert not blue["found"] and blue["moments"] == [] and blue["closest"]


def test_zones_can_be_drawn_redrawn_and_removed(client, video_id):
    camera = client.get(f"/api/videos/{video_id}").json()["camera_id"]
    zone = {"name": "door", "polygon": [[0, 0], [0.5, 0], [0.5, 1]]}
    first = client.post(f"/api/cameras/{camera}/zones", json=zone).json()
    assert client.post(f"/api/cameras/{camera}/zones", json=zone).json() == first
    outside = zone | {"polygon": [[0, 0], [5, 0], [5, 1]]}
    assert client.post(f"/api/cameras/{camera}/zones", json=outside).status_code == 422
    assert client.delete(f"/api/zones/{first['id']}").status_code == 204
    assert client.get(f"/api/cameras/{camera}/zones").json() == []


class ColourWithWords(ColourEmbedder):
    def embed_text(self, text):
        return super().embed_text("red")


def test_without_a_language_model_order_questions_fall_back_to_search(settings, video_id):
    with TestClient(create_app(settings, ColourWithWords())) as client:
        body = {"question": "what happened before the bag was left?", "video_id": video_id}
        reply = client.post("/api/ask", json=body).json()
    assert reply["mode"] == "search"
    assert "not available" in reply["note"]


def agent(conn, settings, *turns):
    """An agent whose language model says exactly these tool calls, one per turn."""
    asked, script = [], iter(turns)

    def respond(request):
        asked.append(json.loads(request.content)["messages"])
        name, args = next(script)
        call = {"function": {"name": name, "arguments": args}}
        return httpx.Response(
            200, json={"message": {"role": "assistant", "content": "", "tool_calls": [call]}}
        )

    client = httpx.Client(transport=httpx.MockTransport(respond), base_url="http://model")
    return Agent(conn, ColourEmbedder(), settings, client), asked


def test_agent_answers_from_records(conn, settings, video_id):
    (person,) = conn.execute("SELECT id FROM events WHERE type = 'person_appeared'").fetchone()
    (bag,) = conn.execute("SELECT id FROM events WHERE type = 'object_left'").fetchone()
    model, asked = agent(
        conn,
        settings,
        ("list_events", {"type": "object_left"}),
        ("events_around", {"ref": f"E{bag}", "direction": "before"}),
        ("give_answer", {"found": True, "answer": "Someone came in.", "refs": [f"E{person}"]}),
    )
    answer = model.ask("what happened before the bag was left?", video_id)
    assert [m.t for m in answer.moments] == [3]
    assert "came into view" in asked[2][-1]["content"]
    assert "backpack" not in asked[2][-1]["content"]


def test_agent_cannot_cite_a_record_it_never_saw(conn, settings, video_id):
    invented = ("give_answer", {"found": True, "answer": "A thief.", "refs": ["E999"]})
    model, asked = agent(conn, settings, *[invented] * 6)
    with pytest.raises(AgentUnavailable):
        model.ask("what happened before the bag was left?", video_id)
    assert "look something up first" in asked[1][-1]["content"]


def test_an_answer_written_as_text_must_also_name_real_records(conn, settings, video_id):
    (person,) = conn.execute("SELECT id FROM events WHERE type = 'person_appeared'").fetchone()
    replies = iter(
        [
            {"tool_calls": [{"function": {"name": "list_events", "arguments": {}}}]},
            {"content": "Someone came in. Refs: E999"},
            {"content": f"Someone came in (E{person})."},
        ]
    )
    transport = httpx.MockTransport(
        lambda _: httpx.Response(200, json={"message": {"role": "assistant"} | next(replies)})
    )
    client = httpx.Client(transport=transport, base_url="http://model")
    answer = Agent(conn, ColourEmbedder(), settings, client).ask("what came first?", video_id)
    assert answer.text == "Someone came in."
    assert [m.t for m in answer.moments] == [3]
