"""Новые маршруты: исключительно fake transport, сеть и рабочий .env запрещены."""

import json
from dataclasses import replace

import pytest
import requests
import test_provider as wire

from alexlarin_parser import control_reports, provider
from alexlarin_parser.content_cache import read_response, write_response
from alexlarin_parser.model_response import ModelResponse
from alexlarin_parser.provider_diagnostics import check_model

ACCOUNT = "a" * 32
REQUESTY_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.setattr(provider.os, "environ", {})
    monkeypatch.setattr(
        requests.sessions.Session,
        "request",
        lambda *a, **k: pytest.fail("Real HTTP forbidden"),
    )


class Session(wire.FakeSession):
    def __init__(self, *outcomes, catalog=None):
        super().__init__(*outcomes)
        self.gets = []
        self.adapters = {}
        self.catalog = (
            catalog
            if catalog is not None
            else {"data": [{"id": REQUESTY_MODEL, "input_price": 0, "output_price": 0}]}
        )

    def mount(self, prefix, adapter):
        self.adapters[prefix] = adapter

    def get(self, url, **kwargs):
        self.gets.append({"url": url, **kwargs})
        if isinstance(self.catalog, Exception):
            raise self.catalog
        return wire.FakeResponse(data=self.catalog)


def settings(monkeypatch, tmp_path, **extra):
    for key, value in {
        "REQUESTY_API_KEY": wire.TEST_KEY,
        "CLOUDFLARE_API_TOKEN": "test-cf-token",
        "CLOUDFLARE_ACCOUNT_ID": ACCOUNT,
        "CLOUDFLARE_FREE_PLAN_CONFIRMED": "true",
        **extra,
    }.items():
        monkeypatch.setenv(key, value)
    return provider.DeepSeekSettings.from_env(tmp_path, free_only=True)


def test_configuration_endpoints_and_stage_routes(tmp_path, monkeypatch):
    s = settings(
        monkeypatch,
        tmp_path,
        REQUESTY_OCR_MODEL="do-not-use",
        CLOUDFLARE_OCR_MODEL="do-not-use",
    )
    assert [p.name for p in s.free_providers] == ["requesty", "cloudflare"]
    assert not any(p.ocr_model for p in s.free_providers)
    assert s.free_providers[0].classification_model == REQUESTY_MODEL
    assert (
        s.free_providers[1].base_url
        == f"https://api.cloudflare.com/client/v4/accounts/{ACCOUNT}/ai/v1"
    )
    assert s.free_only and s.cloudflare_free_plan_confirmed
    assert "test-cf-token" not in repr(s)


@pytest.mark.parametrize(
    "missing", ["REQUESTY_API_KEY", "CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID"]
)
def test_missing_credentials_do_not_send_http(tmp_path, monkeypatch, missing):
    s = settings(monkeypatch, tmp_path, **{missing: ""})
    name = "requesty" if missing.startswith("REQUESTY") else "cloudflare"
    assert name not in {p.name for p in s.free_providers}
    assert any(
        p == name and missing in reason for p, stage, reason in s.configuration_issues
    )


def test_account_id_rejects_url_injection(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="ACCOUNT_ID"):
        settings(
            monkeypatch, tmp_path, CLOUDFLARE_ACCOUNT_ID="../../other?token=hidden"
        )


@pytest.mark.parametrize("prefix", ["REQUESTY", "CLOUDFLARE"])
def test_empty_model_disables_route(tmp_path, monkeypatch, prefix):
    s = settings(monkeypatch, tmp_path, **{f"{prefix}_CLASSIFICATION_MODEL": ""})
    assert prefix.lower() not in {p.name for p in s.free_providers}


@pytest.mark.parametrize("prefix", ["REQUESTY", "CLOUDFLARE", "OPENROUTER"])
def test_paid_or_unknown_model_rejected(tmp_path, monkeypatch, prefix):
    with pytest.raises(ValueError):
        settings(
            monkeypatch,
            tmp_path,
            **{
                f"{prefix}_API_KEY": "test",
                f"{prefix}_CLASSIFICATION_MODEL": "paid/model",
            },
        )


def test_requesty_profile_content_and_metadata_cache(tmp_path, monkeypatch):
    s = settings(monkeypatch, tmp_path)
    body = wire.body(content='```json\n{"tasks": []}\n```')
    body["choices"][0]["message"]["reasoning_content"] = "not a result"
    body["usage"].update(cost=0, completion_tokens_details={"reasoning_tokens": 7})
    session = Session(wire.FakeResponse(data=body), wire.FakeResponse(data=body))
    c = provider.DeepSeekClient(s, session=session)
    for _ in range(2):
        result = c.request_json(
            wire.MESSAGES, stage="classification", debug_dir=tmp_path
        )
        assert result == {"tasks": []} and result.provenance["provider"] == "requesty"
    assert len(session.gets) == 1 and c.counter.total == len(session.calls) == 2
    for call in session.calls:
        assert call["json"]["reasoning_effort"] == "none"
        assert "response_format" not in call["json"]
        assert call["timeout"] == (15, 120) and not call["allow_redirects"]
    assert c.attempts[0]["usage"]["reasoning_tokens"] == 7
    assert c.attempts[0]["cost"] == 0
    assert wire.TEST_KEY not in "".join(p.read_text() for p in tmp_path.glob("*.json"))


@pytest.mark.parametrize(
    "catalog",
    [
        {"data": []},
        {"data": [{"id": REQUESTY_MODEL, "input_price": 0}]},
        {"data": [{"id": REQUESTY_MODEL, "input_price": 0, "output_price": 0.1}]},
        requests.Timeout("secret"),
        {"data": [{"id": REQUESTY_MODEL, "input_price": False, "output_price": 0}]},
    ],
)
def test_unknown_or_paid_price_blocks_inference(tmp_path, monkeypatch, catalog):
    s = settings(
        monkeypatch,
        tmp_path,
        CLOUDFLARE_FREE_PLAN_CONFIRMED="false",
        DEEPSEEK_API_KEY=wire.TEST_KEY,
    )
    session = Session(catalog=catalog)
    c = provider.DeepSeekClient(s, session=session)
    with pytest.raises(provider.ProviderError):
        c.request_json(wire.MESSAGES, stage="classification", debug_dir=tmp_path)
    assert not session.calls and c.counter.total == 0


@pytest.mark.parametrize("content", ["", "{bad", 'prefix {"tasks": []}', "null"])
def test_invalid_content_never_replaced_by_reasoning(tmp_path, monkeypatch, content):
    s = settings(monkeypatch, tmp_path)
    b = wire.body(content=content)
    b["choices"][0]["message"]["reasoning_content"] = '{"tasks": []}'
    session = Session(wire.FakeResponse(data=b), wire.FakeResponse())
    c = provider.DeepSeekClient(s, session=session)
    result = c.request_json(wire.MESSAGES, stage="classification", debug_dir=tmp_path)
    assert result.provenance["provider"] == "cloudflare"
    assert c.attempts[0]["status"] == "FAILED"


def test_full_fallback_order_to_cloudflare_and_no_ocr_route(tmp_path, monkeypatch):
    s = settings(
        monkeypatch,
        tmp_path,
        GEMINI_API_KEY=wire.TEST_KEY,
        GEMINI_CLASSIFICATION_MODEL="test",
        NVIDIA_API_KEY=wire.TEST_KEY,
        GROQ_API_KEY=wire.TEST_KEY,
        OPENROUTER_API_KEY=wire.TEST_KEY,
        DEEPSEEK_API_KEY=wire.TEST_KEY,
    )
    session = Session(
        *[wire.FakeResponse(status=503) for _ in range(5)], wire.FakeResponse()
    )
    c = provider.DeepSeekClient(s, session=session)
    result = c.request_json(wire.MESSAGES, stage="classification", debug_dir=tmp_path)
    assert result.provenance["provider"] == "cloudflare"
    assert [a["provider"] for a in c.attempts] == [
        "gemini",
        "nvidia-nim",
        "groq",
        "openrouter",
        "requesty",
        "cloudflare",
    ]
    assert c.provider_diagnostics[-1]["kind"] == "not_needed"
    assert c.attempts[2]["transport"] == "curl"
    session = Session(*[wire.FakeResponse(status=503) for _ in range(3)])
    c = provider.DeepSeekClient(
        replace(s, rate_limit_path=tmp_path / "ocr_quotas.json"), session=session
    )
    with pytest.raises(provider.ProviderError):
        c.request_json(wire.MESSAGES, stage="ocr", debug_dir=tmp_path / "ocr")
    assert [a["provider"] for a in c.attempts] == ["nvidia-nim", "groq", "openrouter"]
    assert not session.gets


def test_cloudflare_usage_neurons_and_errors(tmp_path, monkeypatch):
    s = settings(monkeypatch, tmp_path, REQUESTY_API_KEY="")
    b = wire.body()
    b["usage"].update(neurons=12.1, completion_tokens_details={"reasoning_tokens": 2})
    b["choices"][0]["message"].update(reasoning="same", reasoning_content="same")
    session = Session(wire.FakeResponse(data=b))
    c = provider.DeepSeekClient(s, session=session)
    c.request_json(wire.MESSAGES, stage="classification", debug_dir=tmp_path)
    a = c.attempts[0]
    assert a["neurons"] == 12.1 and a["cost"] is None
    assert a["usage"]["reasoning_tokens"] == 2
    assert session.calls[0]["json"]["reasoning_effort"] == "low"
    assert provider.usage_summary(c.attempts)["neurons"] == 12.1
    assert provider.usage_summary(c.attempts)["cost"] is None


@pytest.mark.parametrize(
    "bad",
    [{"success": False, "errors": [{"code": 1}]}, {"errors": [{"message": "blocked"}]}],
)
def test_cloudflare_json_error_is_not_success(tmp_path, monkeypatch, bad):
    s = settings(monkeypatch, tmp_path, REQUESTY_API_KEY="")
    c = provider.DeepSeekClient(
        s, session=Session(wire.FakeResponse(data={**wire.body(), **bad}))
    )
    with pytest.raises(provider.ProviderError):
        c.request_json(wire.MESSAGES, stage="classification", debug_dir=tmp_path)
    assert c.attempts[0]["error_kind"] == "api"


@pytest.mark.parametrize(
    "outcome",
    [
        wire.FakeResponse(status=403),
        wire.FakeResponse(status=429, headers={"Retry-After": "60"}),
        wire.FakeResponse(status=503),
        requests.ReadTimeout(),
    ],
)
def test_requesty_errors_fall_back_once_and_keep_model_scope(
    tmp_path, monkeypatch, outcome
):
    c = provider.DeepSeekClient(
        settings(monkeypatch, tmp_path), session=Session(outcome, wire.FakeResponse())
    )
    c.request_json(wire.MESSAGES, stage="classification", debug_dir=tmp_path)
    assert c.counter.total == 2 and [a["provider"] for a in c.attempts] == [
        "requesty",
        "cloudflare",
    ]
    if getattr(outcome, "status_code", None) == 403:
        assert "requesty" not in c._disabled
        assert ("requesty", REQUESTY_MODEL) in c._disabled_models
    else:
        assert "requesty" in c._cooldown_until


def test_no_ai_blocks_metadata_and_inference(tmp_path, monkeypatch):
    s = replace(settings(monkeypatch, tmp_path), no_ai=True)
    session = Session()
    c = provider.DeepSeekClient(s, session=session)
    with pytest.raises(provider.ProviderError, match="no-ai"):
        c.request_json(wire.MESSAGES, stage="classification", debug_dir=tmp_path)
    assert not session.calls and not session.gets


def test_cache_expansion_key_independence_and_ocr_identity(tmp_path, monkeypatch):
    before = provider.DeepSeekSettings.from_env(tmp_path)
    after = settings(monkeypatch, tmp_path)
    assert before.identity("ocr") == after.identity("ocr")
    path = tmp_path / "content.json"
    old = ModelResponse({"tasks": []}, {"provider": "deepseek-direct"})
    write_response(
        path,
        {"provider": before.identity("classification"), "fingerprint": "unchanged"},
        old,
    )
    response = read_response(
        path,
        {"provider": after.identity("classification"), "fingerprint": "unchanged"},
        lambda d: None,
    )
    assert response.provenance == old.provenance
    monkeypatch.setenv("REQUESTY_API_KEY", "")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "")
    unkeyed = provider.DeepSeekSettings.from_env(tmp_path)
    assert unkeyed.identity("classification") == after.identity("classification")
    changed = replace(unkeyed, max_tokens=5)
    assert (
        read_response(
            path,
            {
                "provider": changed.identity("classification"),
                "fingerprint": "unchanged",
            },
            lambda d: None,
        )
        is None
    )


def test_new_statistics_and_deduplication(tmp_path):
    root = tmp_path / "reports" / "test"
    root.mkdir(parents=True)
    a = {
        "attempt": 1,
        "stage": "classification",
        "provider": "cloudflare",
        "model": "test",
        "started_at": "2026-12-10T12:00:00Z",
        "status": "RECEIVED",
        "usage": {"reasoning_tokens": 5},
        "neurons": 12.1,
        "cost": None,
        "transport": "requests",
    }
    (root / "attempt_001_classification.json").write_text(json.dumps(a))
    (root / "manifest.json").write_text(json.dumps({"variants": [{"attempts": [a]}]}))
    stats, _ = control_reports.provider_statistics(tmp_path)
    assert (
        stats["cloudflare"]["attempts"] == 1 and stats["cloudflare"]["neurons"] == 12.1
    )
    assert (
        stats["cloudflare"]["reasoning_tokens"] == 5
        and stats["cloudflare"]["cost"] is None
    )
    assert stats["cloudflare"]["transports"] == {"requests": 1}


def test_diagnostic_uses_production_requesty_profile(tmp_path, monkeypatch):
    settings(monkeypatch, tmp_path)
    session = Session(
        wire.FakeResponse(data=wire.body(content='{"topic":"Уравнения"}'))
    )
    report = check_model(tmp_path, "requesty", session=session)
    assert report["status"] == "SUCCESS" and report["transport"] == "requests"
    assert session.calls[0]["json"]["max_tokens"] == 16384
    assert "response_format" not in session.calls[0]["json"]
    with pytest.raises(ValueError):
        check_model(tmp_path, "deepseek-direct", session=session)


def test_groq_tpm_guard_prevents_known_impossible_request(tmp_path, monkeypatch):
    s = settings(
        monkeypatch,
        tmp_path,
        GROQ_API_KEY=wire.TEST_KEY,
        GROQ_TPM="8000",
        REQUESTY_API_KEY="",
        CLOUDFLARE_API_TOKEN="",
    )
    session = Session()
    c = provider.DeepSeekClient(s, session=session)
    with pytest.raises(provider.ProviderError, match="BLOCKED_BY_TPM"):
        c.request_json(
            [{"role": "user", "content": "x" * 100000}],
            stage="classification",
            debug_dir=tmp_path,
        )
    assert not session.calls and c.counter.total == 0
    assert "GROQ_TPM" not in str(s.identity("classification"))


def test_quoted_dotenv_comment_and_special_symbols(tmp_path):
    env = tmp_path / ".env"
    env.write_text('VALUE="a#b $()" # trailing\nOTHER=plain # comment\n')
    provider.load_env(env)
    assert provider.os.environ["VALUE"] == "a#b $()"
    assert provider.os.environ["OTHER"] == "plain"


@pytest.mark.parametrize(
    "bad_env",
    [
        {"AI_FREE_ONLY": "invalid"},
        {"CLOUDFLARE_FREE_PLAN_CONFIRMED": "invalid"},
        {"GROQ_TPM": "0"},
    ],
)
def test_invalid_budget_configuration_rejected(tmp_path, monkeypatch, bad_env):
    with pytest.raises(ValueError):
        settings(monkeypatch, tmp_path, **bad_env)


@pytest.mark.parametrize("first_provider", ["requesty", "cloudflare"])
def test_real_pipeline_new_provider_validation_and_cached_resume(
    tmp_path, monkeypatch, first_provider
):
    import test_pipeline as fixtures

    from alexlarin_parser import pipeline

    base, contexts, _ = fixtures.project.__wrapped__(tmp_path, monkeypatch)
    settings(
        monkeypatch,
        base,
        NVIDIA_API_KEY=wire.TEST_KEY,
        NVIDIA_CLASSIFICATION_MODEL="",
        OCR_DPI="72",
        REQUESTY_API_KEY=wire.TEST_KEY if first_provider == "requesty" else "",
    )
    reference = fixtures.FakeClient()
    session = Session()

    def post(url, **kwargs):
        session.calls.append({"url": url, **kwargs})
        stage = (
            "ocr"
            if isinstance(kwargs["json"]["messages"][0]["content"], list)
            else "classification"
        )
        response = reference.request_json(
            kwargs["json"]["messages"], stage=stage, debug_dir=contexts[0].debug_dir
        )
        if "requesty" in url:
            # Wrong E/T namespace must fail production validation and fall through.
            response["tasks"][0]["topics_id"] = "E001"
        return fixtures.completion(response)

    session.post = post
    monkeypatch.setattr(provider.requests, "Session", lambda: session)
    report = pipeline.run_batch(base, contexts[:1], local_only=True, free_only=True)
    state = report["variants"][0]
    assert state["error"] is None
    assert state["ocr_provenance"]["provider"] == "nvidia-nim"
    assert state["classification_provenance"]["provider"] == "cloudflare"
    assert (
        len(session.calls)
        == report["ocr_calls"] + report["classification_calls"]
        == (4 if first_provider == "requesty" else 3)
    )
    if first_provider == "requesty":
        assert state["attempts"][-2]["error_kind"] == "validation"
        assert state["metadata_attempts"][0]["http_status"] == 200
    before = len(session.calls)
    repeat = pipeline.run_batch(
        base, contexts[:1], local_only=True, no_ai=True, free_only=True
    )
    assert (
        repeat["ocr_calls"] == repeat["classification_calls"] == 0
        and len(session.calls) == before
    )


@pytest.mark.parametrize("name", ["requesty", "cloudflare"])
def test_new_provider_quota_and_cooldown_survive_client_restart(
    tmp_path, monkeypatch, name
):
    s = settings(
        monkeypatch,
        tmp_path,
        **{
            ("REQUESTY_API_KEY" if name == "cloudflare" else "CLOUDFLARE_API_TOKEN"): ""
        },
    )
    session = Session(wire.FakeResponse(status=429, headers={"Retry-After": "60"}))
    c = provider.DeepSeekClient(s, session=session)
    with pytest.raises(provider.ProviderError):
        c.request_json(
            wire.MESSAGES, stage="classification", debug_dir=tmp_path / "one"
        )
    second = provider.DeepSeekClient(s, session=Session())
    with pytest.raises(provider.ProviderError):
        second.request_json(
            wire.MESSAGES, stage="classification", debug_dir=tmp_path / "two"
        )
    assert not second.session.calls and second.counter.total == 0
    assert any(
        d["provider"] == name and d["kind"] == "cooldown"
        for d in second.provider_diagnostics
    )


def test_price_tiers_cannot_hide_a_paid_context_route(tmp_path, monkeypatch):
    s = settings(monkeypatch, tmp_path, CLOUDFLARE_API_TOKEN="")
    session = Session(
        catalog={
            "data": [
                {
                    "id": REQUESTY_MODEL,
                    "input_price": 0,
                    "output_price": 0,
                    "pricing": [{"input_price": 0.1, "output_price": 0}],
                }
            ]
        }
    )
    c = provider.DeepSeekClient(s, session=session)
    with pytest.raises(provider.ProviderError):
        c.request_json(wire.MESSAGES, stage="classification", debug_dir=tmp_path)
    assert not session.calls


def test_unknown_token_measurements_do_not_become_zero():
    summary = provider.usage_summary([{"usage": None, "cost": None}])
    assert (
        summary["prompt_tokens"]
        is summary["completion_tokens"]
        is summary["total_tokens"]
        is None
    )
    assert summary["cost"] is None
    assert provider.usage_summary([])["total_tokens"] == 0


def test_programmatic_profiles_cannot_put_new_routes_into_ocr(tmp_path, monkeypatch):
    s = settings(monkeypatch, tmp_path)
    profiles = tuple(replace(p, ocr_model="do-not-use") for p in s.free_providers)
    changed = replace(s, free_providers=profiles, cache_providers=profiles)
    assert "free_providers" not in changed.identity("ocr")


def test_groq_tpm_text_estimate_does_not_count_base64_images(tmp_path, monkeypatch):
    s = settings(
        monkeypatch,
        tmp_path,
        GROQ_API_KEY=wire.TEST_KEY,
        GROQ_TPM="8000",
        REQUESTY_API_KEY="",
        CLOUDFLARE_API_TOKEN="",
    )
    session = Session(wire.FakeResponse())
    c = provider.DeepSeekClient(s, session=session)
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64," + "a" * 100000},
                }
            ],
        }
    ]
    c.request_json(messages, stage="ocr", debug_dir=tmp_path)
    assert len(session.calls) == c.counter.ocr == 1


def test_partial_zero_cost_is_not_a_known_total_cost():
    summary = provider.usage_summary([{"cost": 0}, {"cost": None}])
    assert summary["cost"] is None
    assert summary["known_cost"] == 0
    assert summary["unknown_cost_attempts"] == 1
    assert provider.usage_summary([{"cost": 0}])["cost"] == 0
