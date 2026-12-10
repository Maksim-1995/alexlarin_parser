"""Кэши прежней цепочки читаются без ключей; запрет AI действует до HTTP."""

from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

import control
from alexlarin_parser import cli, provider
from alexlarin_parser.content_cache import compatible_identity
from alexlarin_parser.io import file_sha256
from alexlarin_parser.model_response import ModelResponse
from test_pipeline import FakeClient, make_source_pdf, project  # noqa: F401


@pytest.fixture
def settings_env(monkeypatch):
    for prefix in ('DEEPSEEK', 'GEMINI', 'NVIDIA', 'GROQ', 'OPENROUTER', 'OPEN_ROUTER'):
        monkeypatch.setenv(f'{prefix}_API_KEY', '')
    for prefix in ('GEMINI', 'NVIDIA', 'GROQ', 'OPENROUTER'):
        for stage in ('OCR', 'CLASSIFICATION'):
            monkeypatch.setenv(f'{prefix}_{stage}_MODEL', '')
    monkeypatch.setenv('GEMINI_OCR_MODEL', 'fixture-vision')
    monkeypatch.setenv('GEMINI_CLASSIFICATION_MODEL', 'fixture-text')
    monkeypatch.setenv('OCR_DPI', '72')
    monkeypatch.setenv('DEEPSEEK_MODEL', 'deepseek-flash')
    monkeypatch.setenv('DEEPSEEK_MAX_TOKENS', '16384')
    monkeypatch.setenv('DEEPSEEK_CLASSIFICATION_THINKING', 'disabled')
    monkeypatch.setenv('DEEPSEEK_BASE_URL', 'https://api.deepseek.com')


def seed(base, context):
    from alexlarin_parser.pipeline import run_batch
    fake = FakeClient()
    fake.settings = replace(fake.settings, free_providers=(provider._FreeProvider(
        'gemini', provider._FREE_ENDPOINTS[0][2], 'fixture-only', 'fixture-vision', 'fixture-text'),))
    request = fake.request_json

    def respond(*args, **kwargs):
        return ModelResponse(request(*args, **kwargs), {
            'provider': 'gemini', 'model': fake.settings.free_providers[0].model_for(kwargs['stage']),
            'base_url': provider._FREE_ENDPOINTS[0][2],
        })

    fake.request_json = respond
    result = run_batch(base, [context], client=fake)
    assert result['status'] == 'NEEDS_REVIEW'
    return result


@pytest.mark.parametrize('shared', [False, True])
@pytest.mark.parametrize('with_keys', [False, True])
def test_old_fallback_caches_without_http(project, settings_env, monkeypatch, shared, with_keys):
    from alexlarin_parser.pipeline import run_batch
    base, contexts, _ = project
    context = contexts[0]
    seed(base, context)
    before = {p: p.read_bytes() for p in context.cache_dir.rglob('*.json')}
    if shared:
        (context.cache_dir / 'ocr').rename(base / 'saved-ocr')
        (context.cache_dir / 'classification.json').rename(base / 'saved-classification.json')
    if with_keys:
        for prefix in ('DEEPSEEK', 'GEMINI', 'NVIDIA', 'GROQ', 'OPENROUTER', 'OPEN_ROUTER'):
            monkeypatch.setenv(f'{prefix}_API_KEY', 'fixture-only')
    session = Mock()
    session.post.side_effect = AssertionError('HTTP запрещён')
    settings = provider.DeepSeekSettings.from_env(base, no_ai=with_keys)
    client = provider.DeepSeekClient(settings, session=session)
    result = run_batch(base, [context], client=client, no_ai=with_keys, local_only=True)
    state = result['variants'][0]
    assert state['status'] == 'NEEDS_REVIEW'
    assert result['ocr_calls'] == result['classification_calls'] == 0
    assert client.attempts == []
    session.post.assert_not_called()
    assert state['ocr_provenance']['provider'] == 'gemini'
    assert state['classification_provenance']['provider'] == 'gemini'
    if not shared:
        assert all(p.read_bytes() == data for p, data in before.items())


@pytest.mark.parametrize('stage', ['ocr', 'classification'])
def test_no_ai_blocks_both_request_layers_before_quota(tmp_path, settings_env, stage):
    session = Mock()
    limiter = Mock()
    settings = replace(provider.DeepSeekSettings.from_env(tmp_path), api_key='fixture-only', no_ai=True)
    client = provider.DeepSeekClient(settings, session=session, rate_limiter=limiter)
    with pytest.raises(provider.ProviderError, match='--no-ai'):
        client.request_json([], stage=stage, debug_dir=tmp_path)
    with pytest.raises(provider.ProviderError, match='--no-ai'):
        client._request_once([], stage=stage, debug_dir=tmp_path, provider='deepseek-direct',
                             base_url=settings.base_url, model=settings.model,
                             api_key=settings.api_key, validate=None)
    assert client.counter.ocr == client.counter.classification == 0
    assert client.attempts == []
    session.post.assert_not_called()
    limiter.reserve.assert_not_called()


def test_failed_no_ai_resume_preserves_excel_zip_and_client_settings(project, settings_env):
    from alexlarin_parser.pipeline import run_batch
    base, contexts, _ = project
    context = contexts[0]
    previous = seed(base, context)
    output = {p: file_sha256(p) for p in context.output_dir.rglob('*') if p.is_file()}
    output[context.archive_path] = file_sha256(context.archive_path)
    make_source_pdf(context.pdf_path, context.number, note='Changed PDF')
    session = Mock()
    client = provider.DeepSeekClient(provider.DeepSeekSettings.from_env(base), session=session)
    result = run_batch(base, [context], client=client, no_ai=True, local_only=True,
                       resume_from=previous['manifest_path'])
    assert result['status'] == 'FAILED'
    assert result['ocr_calls'] == result['classification_calls'] == 0
    assert '--no-ai' in json.dumps(result, ensure_ascii=False)
    assert all(file_sha256(p) == digest for p, digest in output.items())
    assert client.settings.no_ai is False
    session.post.assert_not_called()


@pytest.mark.parametrize('change', ['model', 'thinking', 'max_tokens', 'reasoning', 'schema', 'prompt', 'source'])
def test_compatibility_keeps_significant_checks(change):
    saved = {'provider': {'model': 'same', 'thinking': 'disabled', 'max_tokens': 100,
                          'free_providers': [{'provider': 'gemini', 'model': 'vision', 'reasoning': 'none'}]},
             'schema': 1, 'prompt': 'hash', 'source': 'hash'}
    current = json.loads(json.dumps(saved))
    if change in ('schema', 'prompt', 'source'):
        current[change] = 'changed'
    elif change == 'reasoning':
        current['provider']['free_providers'][0]['reasoning'] = 'low'
    else:
        current['provider'][change] = 'changed'
    assert not compatible_identity(saved, current)


def test_cli_resume_passes_no_ai_before_run(project, monkeypatch):
    import alexlarin_parser.pipeline as pipeline
    base, contexts, _ = project
    monkeypatch.setattr(cli, 'BASE_DIR', base)
    monkeypatch.setattr(pipeline, 'selected_contexts', Mock(return_value=contexts[:1]))
    run = Mock(return_value={'status': 'NEEDS_REVIEW'})
    monkeypatch.setattr(pipeline, 'run_batch', run)
    manifest = base / 'manifest.json'
    assert cli.cli(['--resume', str(manifest), '--local-only', '--no-ai']) == 2
    assert run.call_args.kwargs['no_ai'] is True
    assert run.call_args.kwargs['resume_from'] == manifest
    run.reset_mock()
    assert cli.cli(['--batch', '51-51', '--fresh-ai', '--no-ai']) == 1
    run.assert_not_called()


def feed(monkeypatch, values):
    answers = iter(values)
    monkeypatch.setattr('builtins.input', lambda prompt: next(answers))


@pytest.mark.parametrize(('choice', 'values', 'expected'), [
    ('1', ['51'], ['--batch', '51-51', '--max-variants', '1']),
    ('2', ['46', '50'], ['--batch', '46-50', '--max-variants', '5']),
    ('3', ['51', '51'], ['--batch', '51-51', '--max-variants', '1', '--plan']),
    ('4', ['51', '51'], ['--batch', '51-51', '--max-variants', '1', '--local-only', '--no-ai']),
])
def test_control_menu_arguments(monkeypatch, choice, values, expected):
    run = Mock()
    monkeypatch.setattr(control, 'run_parser', run)
    feed(monkeypatch, [choice, *values, '0'])
    control.main()
    run.assert_called_once_with(*expected)


def test_control_empty_invalid_and_oversized_input(monkeypatch):
    run = Mock()
    monkeypatch.setattr(control, 'run_parser', run)
    feed(monkeypatch, ['', 'oops', '1', 'abc', '1', '0', '2', '1', '11', '5', '', '0'])
    control.main()
    run.assert_not_called()


@pytest.mark.parametrize('error', [KeyboardInterrupt, EOFError])
def test_control_interrupt_and_eof(monkeypatch, error):
    def interrupted(prompt):
        raise error
    monkeypatch.setattr('builtins.input', interrupted)
    control.main()


@pytest.mark.parametrize('code', [0, 1, 2, 130])
def test_control_subprocess_uses_current_python_and_exact_exit_code(monkeypatch, code):
    run = Mock(return_value=Mock(returncode=code))
    monkeypatch.setattr(control.subprocess, 'run', run)
    assert control.run_parser('--local-only', '--no-ai') == code
    args, kwargs = run.call_args
    assert args[0] == [control.sys.executable, '-u', str(control.ROOT / 'main.py'), '--local-only', '--no-ai']
    assert kwargs == {'cwd': control.ROOT, 'check': False}


@pytest.mark.parametrize('damage', ['missing', 'fingerprint', 'model', 'response'])
def test_no_ai_rejects_bad_classification_cache_and_preserves_results(project, settings_env, damage):
    from alexlarin_parser.pipeline import run_batch
    base, contexts, _ = project
    context = contexts[0]
    seed(base, context)
    (base / 'input/cache/model_responses').rename(base / 'saved-shared')
    path = context.cache_dir / 'classification.json'
    record = json.loads(path.read_text())
    if damage == 'missing':
        path.rename(base / 'saved-local.json')
    else:
        if damage == 'fingerprint':
            record['fingerprint'] = 'bad'
        elif damage == 'model':
            record['identity']['provider_settings']['free_providers'][0]['model'] = 'changed'
            from alexlarin_parser.io import fingerprint
            record['fingerprint'] = fingerprint(record['identity'])
        else:
            record['response']['tasks'].pop()
        path.write_text(json.dumps(record))
    before = {p: p.read_bytes() for p in (context.output_dir / 'tasks.xlsx', context.archive_path)}
    session = Mock()
    client = provider.DeepSeekClient(provider.DeepSeekSettings.from_env(base), session=session)
    result = run_batch(base, [context], client=client, no_ai=True)
    assert result['status'] == 'FAILED'
    assert result['ocr_calls'] == result['classification_calls'] == 0
    assert 'classification: AI-запросы запрещены' in json.dumps(result, ensure_ascii=False)
    assert all(p.read_bytes() == data for p, data in before.items())
    session.post.assert_not_called()


def test_cache_identity_is_independent_of_all_api_keys(tmp_path, settings_env, monkeypatch):
    before = provider.DeepSeekSettings.from_env(tmp_path)
    for prefix in ('GEMINI', 'NVIDIA', 'GROQ', 'OPENROUTER', 'OPEN_ROUTER', 'DEEPSEEK'):
        monkeypatch.setenv(f'{prefix}_API_KEY', 'fixture-only')
    after = provider.DeepSeekSettings.from_env(tmp_path)
    assert not before.free_providers and after.free_providers
    for stage in ('ocr', 'classification'):
        assert before.identity(stage) == after.identity(stage)


def test_control_resume_arguments(tmp_path, monkeypatch):
    manifest = tmp_path / 'manifest.json'
    manifest.write_text('{}')
    run = Mock()
    monkeypatch.setattr(control, 'run_parser', run)
    feed(monkeypatch, ['5', str(manifest), '0'])
    control.main()
    run.assert_called_once_with('--resume', str(manifest), '--max-variants', '10')
