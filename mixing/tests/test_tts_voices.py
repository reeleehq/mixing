"""Which URL a voice id gives, and which voice ``add_shared_voice`` takes as already there (no network)."""

import io
import json

import pytest

from mixing.dubbing import tts


@pytest.fixture
def api(monkeypatch):
    """A fake ElevenLabs: records each request; the account holds ``api.voices``."""

    class Api:
        voices = []
        requests = []

        def urlopen(self, req, timeout=None):
            self.requests.append(req)
            if req.get_method() == "GET":
                return io.BytesIO(json.dumps({"voices": self.voices}).encode())
            return io.BytesIO(json.dumps({"voice_id": "added"}).encode())

    api = Api()
    api.requests = []
    monkeypatch.setattr(tts.urllib.request, "urlopen", api.urlopen)
    return api


def _add(name):
    return tts.add_shared_voice("owner", "shared", name, api_key="k")


@pytest.mark.parametrize(
    "other",
    [
        {"voice_id": "v1", "name": "Zorbil", "labels": {"accent": "Canadian"}},
        {"voice_id": "v1", "name": "Anastasia", "labels": {}},
        {"voice_id": "v1", "labels": {}},
    ],
)
def test_a_voice_that_only_resembles_the_name_is_not_taken_for_it(api, other):
    api.voices = [other]
    assert _add("Ana") == "added"
    assert json.loads(api.requests[-1].data) == {"new_name": "Ana"}


def test_a_voice_of_that_name_is_not_added_twice(api):
    api.voices = [
        {"voice_id": "v1", "name": "Anastasia"},
        {"voice_id": "v2", "name": "Ana"},
    ]
    assert _add("Ana") == "v2"
    assert [r.get_method() for r in api.requests] == ["GET"]


def test_an_id_is_one_segment_of_the_url(api):
    tts.text_to_speech("hi", "a/b?c", api_key="k", cache=False)
    assert "/text-to-speech/a%2Fb%3Fc?output_format=" in api.requests[-1].full_url
    tts.add_shared_voice("o/w", "a/b", "New", api_key="k")
    assert api.requests[-1].full_url.endswith("/o%2Fw/a%2Fb")


def test_find_voice_still_searches_names_and_labels():
    voices = [{"voice_id": "v1", "name": "Zorbil", "labels": {"accent": "Canadian"}}]
    assert tts.find_voice("ana", voices=voices)["voice_id"] == "v1"
