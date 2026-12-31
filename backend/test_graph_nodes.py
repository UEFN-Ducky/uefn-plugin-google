from __future__ import annotations

import json
from pathlib import Path


def test_plugin_declares_nodes():
    data = json.loads((Path(__file__).resolve().parent.parent / "plugin.json").read_text(encoding="utf-8"))
    ids = {n["id"] for n in data["contributes"]["automations"]["nodes"]}
    assert ids == {"google.complete", "google.image"}


def _picture(b64: str) -> dict:
    return {"candidates": [{"content": {"parts": [{"text": "ok"}, {"inlineData": {"data": b64}}]}}]}


def _gone(model: str):
    import io
    import urllib.error

    body = json.dumps({"error": {"message": f"models/{model} is not found for API version v1beta"}}).encode()
    return urllib.error.HTTPError("https://x", 404, "Not Found", {}, io.BytesIO(body))


def test_image_writes_png(tmp_path, monkeypatch):
    from backend import graph_nodes

    png = b"\x89PNG\r\n\x1a\n"
    monkeypatch.setattr(graph_nodes, "_gemini_http",
                        lambda model, body, key: _picture(__import__("base64").b64encode(png).decode()))
    monkeypatch.setattr(graph_nodes, "_secret", lambda *_a, **_k: "g-test")

    def _save(raw, **kw):
        dest = tmp_path / "out.png"
        dest.write_bytes(raw)
        return {"ok": True, "path": str(dest), "name": "out.png"}

    monkeypatch.setattr(graph_nodes, "_persist", _save)
    out = graph_nodes.handle_image({"config": {"prompt": "a duck"}, "payload": {}})
    assert out["ok"] is True
    assert Path(out["path"]).is_file()
    assert "brainrot" not in Path(graph_nodes.__file__).read_text(encoding="utf-8")


def test_image_node_takes_a_reference_picture(tmp_path, monkeypatch):
    import base64

    from backend import graph_nodes

    data = json.loads((Path(__file__).resolve().parent.parent / "plugin.json").read_text(encoding="utf-8"))
    node = next(n for n in data["contributes"]["automations"]["nodes"] if n["id"] == "google.image")
    assert node["accepts_image"] is True  # core lists it on Edit Image
    assert any(f["id"] == "image" for f in node["config_fields"])
    offered = [o["id"] for f in node["config_fields"] if f["id"] == "model" for o in f["options"]]
    assert offered and set(offered) <= set(graph_nodes.IMAGE_FALLBACKS)  # only models that made pictures live

    png = b"\x89PNG\r\n\x1a\n"
    b64 = base64.b64encode(png).decode()
    calls = []
    monkeypatch.setattr(graph_nodes, "_gemini_http", lambda model, body, key: calls.append(("gemini", model, body))
                        or _picture(b64))
    monkeypatch.setattr(graph_nodes, "_secret", lambda *_a, **_k: "g-test")
    monkeypatch.setattr(graph_nodes, "_persist", lambda raw, **kw: {"path": str(tmp_path / "out.png")})
    front = tmp_path / "front.png"
    front.write_bytes(png)

    assert graph_nodes.handle_image({"config": {"prompt": "side view", "image": str(front)}})["ok"] is True
    kind, model, body = calls[-1]
    assert (kind, model) == ("gemini", "gemini-2.5-flash-image")
    assert body["contents"][0]["parts"] == [{"text": "side view"}, {"inline_data": {"mime_type": "image/png", "data": b64}}]
    graph_nodes.handle_image({"config": {"prompt": "side view"}, "payload": {"image": {"path": str(front)}}})
    assert calls[-1][0] == "gemini"
    # No picture and no model picked: the Gemini image model (Imagen's old default is a 404).
    assert graph_nodes.handle_image({"config": {"prompt": "a duck"}})["ok"] is True
    assert calls[-1][:2] == ("gemini", "gemini-2.5-flash-image")
    assert calls[-1][2]["contents"][0]["parts"] == [{"text": "a duck"}]
    missing = graph_nodes.handle_image({"config": {"prompt": "x", "image": str(tmp_path / "nope.png")}})
    assert missing["ok"] is False and "not found" in missing["error"]
    assert len(calls) == 3


def test_a_model_google_retired_moves_on_to_one_that_makes_pictures(tmp_path, monkeypatch):
    """Nov 11 2026: imagen-4.0-generate-001, the default and what saved workflows hold, is a 404."""
    from backend import graph_nodes

    tried = []

    def imagen(model, prompt, key):
        tried.append(model)
        raise _gone(model)

    def gemini(model, body, key):
        tried.append(model)
        if model == "gemini-2.5-flash-image":
            raise _gone(model)
        return _picture("iVBORw==")

    monkeypatch.setattr(graph_nodes, "_imagen_http", imagen)
    monkeypatch.setattr(graph_nodes, "_gemini_http", gemini)
    monkeypatch.setattr(graph_nodes, "_secret", lambda *_a: "g-test")
    saved = {}
    monkeypatch.setattr(graph_nodes, "_persist", lambda raw, **kw: saved.update(kw) or {"path": str(tmp_path / "x.png")})
    out = graph_nodes.handle_image({"config": {"prompt": "a duck", "model": "imagen-4.0-generate-001"}})
    assert out["ok"] is True
    assert tried == ["imagen-4.0-generate-001", "gemini-2.5-flash-image", "gemini-3.1-flash-image"]
    assert saved["model"] == "gemini-3.1-flash-image"  # the model that really made it

    monkeypatch.setattr(graph_nodes, "_gemini_http", lambda model, body, key: (_ for _ in ()).throw(_gone(model)))
    out = graph_nodes.handle_image({"config": {"prompt": "a duck"}})
    assert out["ok"] is False and "is not found for API version" in out["error"]  # Google's own sentence


def test_a_refusal_says_googles_reason(monkeypatch):
    import io
    import urllib.error

    from backend import graph_nodes

    body = json.dumps({"error": {"message": "Quota exceeded for quota metric 'Generate Content API requests'"}}).encode()
    monkeypatch.setattr(graph_nodes, "_secret", lambda *_a: "g-test")
    monkeypatch.setattr(graph_nodes, "_gemini_http", lambda model, b, key: (_ for _ in ()).throw(
        urllib.error.HTTPError("https://x", 429, "Too Many", {}, io.BytesIO(body))))
    out = graph_nodes.handle_image({"config": {"prompt": "a duck"}})
    assert out == {"ok": False, "error": "Google refused the picture (429): Quota exceeded for quota metric "
                                         "'Generate Content API requests'"}


def test_the_key_is_the_picked_key_account(monkeypatch):
    """Keys added since accounts are key accounts: the plain lookup said 'Google key required'."""
    import sys
    import types

    import backend.agent as agent_pkg
    from backend import graph_nodes

    fake = types.SimpleNamespace(pick_account=lambda p: "ed86", account_key=lambda p, a: f"KEY-{a}")
    monkeypatch.setattr(agent_pkg, "accounts", fake, raising=False)
    monkeypatch.setitem(sys.modules, "backend.agent.accounts", fake)
    assert graph_nodes._secret("gemini") == "KEY-ed86"


def _app(monkeypatch, stored, picked="default"):
    """The app's backend.plugin_api with keys as saved now; its accounts.account_key still
    answers from the copy made at the process's first read."""
    import sys
    import types

    api = types.ModuleType("backend.plugin_api")
    api.accounts = types.SimpleNamespace(pick_account=lambda p: picked, account_key=lambda p, a: "copy-from-start")
    api.get_key_fresh = stored.get
    monkeypatch.setitem(sys.modules, "backend.plugin_api", api)


def test_a_key_changed_in_settings_is_the_one_used(monkeypatch):
    """Dec 10 2026: Settings saves keys from the app's Rust side; pictures kept the old key."""
    from backend import graph_nodes

    _app(monkeypatch, {"gemini": "g-saved-now"})
    assert graph_nodes._secret("gemini") == "g-saved-now"
    _app(monkeypatch, {"gemini": "g-default", "gemini@ed86": "g-key-2"}, picked="ed86")
    assert graph_nodes._secret("gemini") == "g-key-2"
    _app(monkeypatch, {"gemini": "g-default"}, picked="ed86")  # Key 2 holds no key: Default's
    assert graph_nodes._secret("gemini") == "g-default"
    _app(monkeypatch, {})
    assert graph_nodes._secret("gemini") == ""


class _ToolApi:
    def __init__(self, takes_visible=True):
        self.tools, self.visible, self.takes_visible = {}, {}, takes_visible

    def tool(self, *, name, intent=None, **kw):
        if kw and not self.takes_visible:
            raise TypeError("unexpected keyword argument 'visible'")
        self.visible[name] = kw.get("visible")
        return lambda fn: self.tools.setdefault(name, fn) and fn


def test_the_plugin_gives_every_ducky_a_gemini_picture_tool(tmp_path, monkeypatch):
    """An agent had to script the plugin by hand to make a Gemini picture: there was no tool."""
    import pytest

    from backend import graph_nodes

    api = _ToolApi()
    graph_nodes.register_tools(api)
    assert set(api.tools) == _TOOLS
    seen = {}
    monkeypatch.setattr(graph_nodes, "_secret", lambda *_a: "g-test")
    monkeypatch.setattr(graph_nodes, "image_models", lambda key: ["gemini-3-pro-image", "gemini-2.5-flash-image"])
    monkeypatch.setattr(graph_nodes, "_gemini_http", lambda model, body, key: seen.update(model=model, body=body)
                        or _picture("iVBORw=="))
    monkeypatch.setattr(graph_nodes, "_persist", lambda raw, **kw: {
        "path": str(tmp_path / "duck.png"), "media_url": "/generated/duck.png"})
    (tmp_path / "duck.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    make = api.tools["gemini_generate_image"]
    out = make("a duck", model="gemini-3-pro-image", confirm_spend=True)
    info = json.loads(out[0] if isinstance(out, list) else out)
    assert info["media_url"] == "/generated/duck.png" and info["model"] == "gemini-3-pro-image"  # the chat card shows it
    assert info["path"].endswith("duck.png") and info["made"] is True
    assert seen["model"] == "gemini-3-pro-image" and seen["body"]["contents"][0]["parts"] == [{"text": "a duck"}]
    # Ducky's own picture tool and workflows call it with output_dir: plain JSON naming the file.
    flow = make("a duck", model="auto", confirm_spend=True, wait=True, output_dir=str(tmp_path))
    assert json.loads(flow)["downloaded"] == [str(tmp_path / "duck.png")] and seen["model"] == "gemini-2.5-flash-image"
    with pytest.raises(ValueError, match="what the picture shows"):
        make("  ")
    assert api.visible["gemini_generate_image"]() is True
    monkeypatch.setattr(graph_nodes, "_secret", lambda *_a: "")
    assert api.visible["gemini_generate_image"]() is False  # no key: no ducky is offered it
    with pytest.raises(ValueError, match="Add a Google API key"):
        make("a duck")

    old = _ToolApi(takes_visible=False)  # a host from before visible=
    graph_nodes.register_tools(old)
    assert set(old.tools) == _TOOLS


_TOOLS = {"gemini_generate_image", "gemini_generate_video", "gemini_video_status", "gemini_image_models",
          "gemini_video_models"}


def test_nothing_is_made_or_billed_until_the_person_said_yes(monkeypatch):
    """Pictures and video are billed to the person's key: a call without their yes answers
    with what is available and what it costs, and reaches Google for nothing but the listing."""
    from backend import graph_nodes

    api = _ToolApi()
    graph_nodes.register_tools(api)
    spent = []
    monkeypatch.setattr(graph_nodes, "_secret", lambda *_a: "g-test")
    monkeypatch.setattr(graph_nodes, "image_models", lambda key: ["gemini-3-pro-image", "gemini-2.5-flash-image"])
    monkeypatch.setattr(graph_nodes, "video_models", lambda key: ["veo-9-new", "gemini-omni-1.2-flash"])
    monkeypatch.setattr(graph_nodes, "_omni_video", lambda *a: spent.append("video") or b"")
    monkeypatch.setattr(graph_nodes, "handle_image", lambda ctx: spent.append("picture") or {"ok": False})
    monkeypatch.setattr(graph_nodes, "_veo_start", lambda *a: spent.append("video") or "x")
    for tool, kind, calls in (("gemini_generate_image", "picture", ({}, {"model": "gemini-3-pro-image"},
                                                                    {"confirm_spend": True})),
                              ("gemini_generate_video", "video", ({}, {"model": "veo-9-new"}, {"confirm_spend": True}))):
        for kwargs in calls:  # no yes, a model but no yes, a yes but no model picked
            answer = json.loads(api.tools[tool]("a duck", **kwargs))
            assert answer["made"] is False and answer["billed"] is False
            assert "ducky_ask_user" in answer["ask_the_person"] and "confirm_spend=true" in answer["ask_the_person"]
            assert graph_nodes.PRICING_URL in answer["cost"] and len(answer["models"]) == 2, (tool, kind)
    assert spent == []
    picture = json.loads(api.tools["gemini_generate_image"]("a duck"))
    assert picture["default"] == "gemini-2.5-flash-image"
    assert {"id": "gemini-3-pro-image", "about": graph_nodes.MODEL_NOTES["gemini-3-pro-image"]} in picture["models"]
    assert json.loads(api.tools["gemini_video_models"]())["default"] == "gemini-omni-1.2-flash"
    monkeypatch.setattr(graph_nodes, "video_models", lambda key: ["veo-9-new"])
    assert json.loads(api.tools["gemini_video_models"]())["default"] == "veo-9-new"  # the usual one is not on this key
    monkeypatch.setattr(graph_nodes, "video_models", lambda key: (_ for _ in ()).throw(OSError("offline")))
    # A key that lists no video model (or a listing that failed) is told so: no guessed name is
    # ever offered as available (the first version offered a Veo name Google answered 404 to).
    for kwargs in ({}, {"model": "auto", "confirm_spend": True}):
        none = json.loads(api.tools["gemini_generate_video"]("a duck", **kwargs))
        assert none["models"] == [] and none["made"] is False and "lists no video models" in none["tell_the_person"]
    assert json.loads(api.tools["gemini_video_models"]()) == {"default": "", "models": []}
    assert spent == []


def test_a_video_is_started_waited_for_and_kept_with_the_chat(tmp_path, monkeypatch):
    import sys
    import types

    import pytest

    from backend import graph_nodes

    api = _ToolApi()
    graph_nodes.register_tools(api)
    started, checks, saved = [], [], {}
    monkeypatch.setattr(graph_nodes, "_secret", lambda *_a: "g-test")
    monkeypatch.setattr(graph_nodes, "_veo_start", lambda model, prompt, key, image, seconds, ratio:
                        started.append((model, prompt, seconds, ratio)) or f"models/{model}/operations/op1")
    states = [{}, {"uri": "https://files/clip"}]
    monkeypatch.setattr(graph_nodes, "_veo_check", lambda op, key: checks.append(op) or states.pop(0))
    monkeypatch.setattr(graph_nodes, "_veo_download", lambda uri, key: b"MP4" + uri.encode())
    monkeypatch.setattr(graph_nodes, "video_models", lambda key: ["veo-3.0-fast-generate-001"])
    monkeypatch.setattr("time.sleep", lambda _s: None)
    monkeypatch.setattr(graph_nodes, "_persist_video", lambda raw, **kw: saved.update(raw=raw, **kw) or {
        "path": str(tmp_path / "clip.mp4"), "media_url": "/generated/clip.mp4"})

    out = json.loads(api.tools["gemini_generate_video"]("a duck swims", model="veo-3.0-fast-generate-001",
                                                        seconds=6, aspect_ratio="9:16", confirm_spend=True))
    assert started == [("veo-3.0-fast-generate-001", "a duck swims", 6, "9:16")] and len(checks) == 2
    assert out["made"] is True and out["media_url"] == "/generated/clip.mp4" and out["path"].endswith(".mp4")
    assert saved["prompt"] == "a duck swims" and saved["raw"].startswith(b"MP4")

    # Still being made when the wait ends: the operation goes back, and the status tool finishes it.
    monkeypatch.setattr(graph_nodes, "VIDEO_WAIT_S", 0.0)
    states[:] = [{}, {"uri": "https://files/clip2"}]
    running = json.loads(api.tools["gemini_generate_video"]("a duck", model="auto", confirm_spend=True))
    assert running["made"] is False and running["status"] == "running" and "/operations/" in running["operation"]
    done = json.loads(api.tools["gemini_video_status"](running["operation"]))
    assert done["made"] is True and done["model"] == "veo-3.0-fast-generate-001"
    states[:] = [{"error": "blocked by safety filters"}]
    with pytest.raises(ValueError, match="blocked by safety filters"):
        api.tools["gemini_video_status"](running["operation"])
    with pytest.raises(ValueError, match="Pass the operation"):
        api.tools["gemini_video_status"]("nonsense")


def test_veo_request_and_answer_shapes(monkeypatch):
    """The Gemini API's Veo calls: predictLongRunning to start, the operation to poll."""
    import io

    from backend import graph_nodes

    sent = {}

    def fake(req, timeout=0):
        url = req if isinstance(req, str) else req.full_url
        if ":predictLongRunning" in url:
            sent.update(url=url, body=json.loads(req.data))
            return io.BytesIO(json.dumps({"name": "models/veo-x/operations/abc"}).encode())
        return io.BytesIO(json.dumps(sent["poll"]).encode())

    monkeypatch.setattr(graph_nodes.urllib.request, "urlopen", fake)
    assert graph_nodes._veo_start("veo-x", "a duck", "K", None, 0, "") == "models/veo-x/operations/abc"
    assert "/models/veo-x:predictLongRunning?key=K" in sent["url"]
    assert sent["body"] == {"instances": [{"prompt": "a duck"}]}  # the model's own defaults when nothing is asked
    graph_nodes._veo_start("veo-x", "a duck", "K", None, 6, "9:16")
    assert sent["body"]["parameters"] == {"durationSeconds": 6, "aspectRatio": "9:16"}
    sent["poll"] = {"done": False}
    assert graph_nodes._veo_check("models/veo-x/operations/abc", "K") == {}
    sent["poll"] = {"done": True, "response": {"generateVideoResponse": {"generatedSamples": [{"video": {"uri": "U"}}]}}}
    assert graph_nodes._veo_check("models/veo-x/operations/abc", "K") == {"uri": "U"}
    sent["poll"] = {"done": True, "error": {"message": "quota"}}
    assert graph_nodes._veo_check("models/veo-x/operations/abc", "K") == {"error": "quota"}
    sent["poll"] = {"done": True, "response": {"generateVideoResponse": {"raiMediaFilteredReasons": ["unsafe"]}}}
    assert graph_nodes._veo_check("models/veo-x/operations/abc", "K") == {"error": "unsafe"}


def test_the_picture_maker_is_declared_so_duckys_own_picture_tool_asks_first():
    """contributes.automations.image_generators with paid: Ducky's ducky_generate_image names
    the maker and its cost and waits for the person's yes before it passes confirm_spend."""
    data = json.loads((Path(__file__).resolve().parent.parent / "plugin.json").read_text(encoding="utf-8"))
    row = data["contributes"]["automations"]["image_generators"][0]
    assert row["tool"] == "gemini_generate_image" and row["paid"] is True and row["args"] == {"model": "auto"}
    assert row["image_arg"] == "image" and "Google API key" in row["cost"]


def test_model_listings_keep_only_their_kind_and_drop_preview_twins(monkeypatch):
    import io

    from backend import graph_nodes

    body = json.dumps({"models": [{"name": "models/gemini-3.8-flash"}, {"name": "models/gemini-2.5-flash-image"},
                                  {"name": "models/gemini-3-pro-image"}, {"name": "models/gemini-3-pro-image-preview"},
                                  {"name": "models/veo-3.0-fast-generate-001"}, {"name": "models/veo-3.1-generate-preview"},
                                  {"name": "models/gemini-omni-1.2-flash"}]}).encode()
    monkeypatch.setattr(graph_nodes.urllib.request, "urlopen", lambda url, timeout=0: io.BytesIO(body))
    assert graph_nodes.image_models("k") == ["gemini-3-pro-image", "gemini-2.5-flash-image"]
    assert graph_nodes.video_models("k") == ["veo-3.1-generate-preview", "veo-3.0-fast-generate-001",
                                             "gemini-omni-1.2-flash"]


def test_gemini_omni_video_goes_through_the_interactions_api(tmp_path, monkeypatch):
    """Nov 11 2026: a real key listed no Veo model, only gemini-omni ones. Google's cookbook:
    client.interactions.create(model, input, response_format={"type": "video", ...})."""
    import base64
    import sys
    import types

    import pytest

    from backend import graph_nodes

    import io

    asked = {}

    def fake(req, timeout=0):  # the answer's shape as Google sent it live: steps[].content[]
        asked.update(url=req.full_url, body=json.loads(req.data))
        return io.BytesIO(json.dumps({"id": "v1_x", "status": "completed", "steps": [
            {"type": "thought", "signature": "sig"},
            {"type": "model", "content": [{"type": "video", "mime_type": "video/mp4",
                                           "data": base64.b64encode(b"MP4DATA").decode()}]}]}).encode())

    monkeypatch.setattr(graph_nodes.urllib.request, "urlopen", fake)
    assert graph_nodes._omni_video("gemini-omni-1.2-flash", "a duck", "K", 6, "9:16") == b"MP4DATA"
    assert asked["url"].endswith("/v1beta/interactions?key=K")
    assert asked["body"] == {"model": "gemini-omni-1.2-flash", "input": "a duck",
                             "response_format": {"type": "video", "aspect_ratio": "9:16", "duration": "6s"}}
    graph_nodes._omni_video("gemini-omni-1.2-flash", "a duck", "K", 0, "")
    assert asked["body"]["response_format"] == {"type": "video"}  # the model's own defaults

    api = _ToolApi()
    graph_nodes.register_tools(api)
    saved = {}
    monkeypatch.setattr(graph_nodes, "_secret", lambda *_a: "g-test")
    monkeypatch.setattr(graph_nodes, "_persist_video", lambda raw, **kw: saved.update(raw=raw, **kw) or {
        "path": str(tmp_path / "clip.mp4"), "media_url": "/generated/clip.mp4"})
    out = json.loads(api.tools["gemini_generate_video"]("a duck", model="gemini-omni-1.2-flash", confirm_spend=True))
    assert out["made"] is True and out["media_url"] == "/generated/clip.mp4" and out["maker"] == "Google Gemini Omni"
    assert saved["raw"] == b"MP4DATA" and saved["model"] == "gemini-omni-1.2-flash"

    def refused(req, timeout=0):
        import urllib.error

        body = json.dumps({"error": {"message": "Model 'gemini-omni-9' not found."}}).encode()
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO(body))

    monkeypatch.setattr(graph_nodes.urllib.request, "urlopen", refused)
    with pytest.raises(ValueError, match=r"Google refused it \(404\): Model 'gemini-omni-9' not found"):
        api.tools["gemini_generate_video"]("a duck", model="gemini-omni-9", confirm_spend=True)
    del sys, types


def test_gemini_omni_video_starts_from_a_picture_and_can_end_on_one(tmp_path, monkeypatch):
    """Google's omni guide: the pictures come first in ``input``, the words last and say what
    each picture is for; a start and an end picture allow 10 seconds at most."""
    import base64
    import io

    import pytest

    from backend import graph_nodes

    first, last = tmp_path / "first.png", tmp_path / "last.jpg"
    first.write_bytes(b"ONE")
    last.write_bytes(b"TWO")
    asked = []

    def fake(req, timeout=0):
        asked.append(json.loads(req.data))
        return io.BytesIO(json.dumps({"steps": [{"content": [
            {"type": "video", "mime_type": "video/mp4", "data": base64.b64encode(b"MP4").decode()}]}]}).encode())

    api = _ToolApi()
    graph_nodes.register_tools(api)
    monkeypatch.setattr(graph_nodes.urllib.request, "urlopen", fake)
    monkeypatch.setattr(graph_nodes, "_secret", lambda *_a: "g-test")
    monkeypatch.setattr(graph_nodes, "_persist_video", lambda raw, **kw: {"path": "clip.mp4", "media_url": "/clip.mp4"})
    make = lambda **kw: json.loads(api.tools["gemini_generate_video"](
        "the duck types", **{"model": "gemini-omni-1.2-flash", "confirm_spend": True, **kw}))

    assert make(image=str(first), seconds=5, resolution="720p")["made"] is True
    assert asked[-1]["input"] == [{"type": "image", "mime_type": "image/png", "data": base64.b64encode(b"ONE").decode()},
                                  {"type": "text", "text": "the duck types Use this image as the starting frame."}]
    assert asked[-1]["response_format"] == {"type": "video", "resolution": "720p", "duration": "5s"}
    make(image=str(first), last_image=str(last), seconds=10)
    assert [p.get("mime_type") for p in asked[-1]["input"]] == ["image/png", "image/jpeg", None]
    assert "second image as the final frame" in asked[-1]["input"][-1]["text"]

    sent = len(asked)  # every refusal below comes before Google is asked, so nothing is billed
    for kw, why in (({"last_image": str(last)}, "needs image"), ({"image": str(tmp_path / "no.png")}, "not found"),
                    ({"image": str(first), "last_image": str(last), "seconds": 12}, "3 to 10 seconds"),
                    ({"resolution": "8k"}, "resolution is one of"),
                    ({"model": "veo-3.0-fast-generate-001", "resolution": "720p"}, "Omni models only")):
        with pytest.raises(ValueError, match=why):
            make(**kw)
    assert len(asked) == sent


def test_registers_gemini_media_generator(tmp_path, monkeypatch):
    import pytest

    from backend import graph_nodes, register
    from backend.test_registration import _RecordingApi

    class _Api(_RecordingApi):
        def register_media_generator(self, kind, fn, describe=None):
            self.media = {kind: (fn, describe)}

    api = _Api()
    register(api)
    gen, desc = api.media["image"]
    assert desc == {"label": "Google Gemini", "secret_key": "gemini"}

    seen = {}
    monkeypatch.setattr(graph_nodes, "_secret", lambda *_a: "g-test")
    monkeypatch.setattr(graph_nodes, "_gemini_http",
                        lambda model, body, key: seen.update(model=model) or _picture("iVBORw=="))
    monkeypatch.setattr(graph_nodes, "_persist", lambda raw, **kw: {"path": str(tmp_path / "x.png")})
    assert gen("a duck") == {"path": str(tmp_path / "x.png"), "mime": "image/png"}
    assert seen["model"] == "gemini-2.5-flash-image"
    gen("a duck", model="gemini-3-pro-image")
    assert seen["model"] == "gemini-3-pro-image"

    monkeypatch.setattr(graph_nodes, "_secret", lambda *_a: "")
    with pytest.raises(RuntimeError, match="Add a Google API key"):
        gen("a duck")

    old = _RecordingApi()  # an older host has no register_media_generator
    register(old)
    assert not hasattr(old, "media")
