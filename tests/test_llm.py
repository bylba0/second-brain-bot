"""Тесты диспетчера LLM-провайдеров: парсинг ответов, RAG, устойчивость к
кривым ответам моделей (это реальные баги, которые ловили в проде).
"""
import base64

import llm as llm_module


def test_parse_response_valid_object():
    result = llm_module._parse_response('{"summary": "ок", "tags": ["a", "b"]}', "фоллбэк")
    assert result == {"summary": "ок", "tags": ["a", "b"]}


def test_parse_response_strips_markdown_fence():
    result = llm_module._parse_response('```json\n{"summary": "ок", "tags": []}\n```', "фоллбэк")
    assert result == {"summary": "ок", "tags": []}


def test_parse_response_invalid_json_falls_back():
    result = llm_module._parse_response("это не json вообще", "исходный текст")
    assert result == {"summary": "исходный текст", "tags": []}


def test_parse_response_valid_json_but_not_object_falls_back():
    """Реальный баг из прода: модель вернула валидный JSON-строку (не объект) —
    json.loads не бросает исключение, но .get() на строке падает с AttributeError.
    """
    result = llm_module._parse_response('"просто строка в кавычках"', "фоллбэк")
    assert result == {"summary": "фоллбэк", "tags": []}


def test_parse_response_json_list_falls_back():
    result = llm_module._parse_response('["не", "объект"]', "фоллбэк")
    assert result == {"summary": "фоллбэк", "tags": []}


def test_classify_intent_question(monkeypatch, fresh_db):
    monkeypatch.setitem(
        llm_module._PROVIDERS, "ollama", lambda p, pr: '{"intent": "question", "query": "дроны"}'
    )
    intent, query = llm_module.classify_intent("помню был пост про дроны")
    assert (intent, query) == ("question", "дроны")


def test_classify_intent_article(monkeypatch, fresh_db):
    monkeypatch.setitem(
        llm_module._PROVIDERS, "ollama", lambda p, pr: '{"intent": "article", "query": "видеокарты"}'
    )
    intent, query = llm_module.classify_intent("напиши статью про видеокарты")
    assert (intent, query) == ("article", "видеокарты")


def test_classify_intent_defaults_to_save_on_garbage(monkeypatch, fresh_db):
    monkeypatch.setitem(llm_module._PROVIDERS, "ollama", lambda p, pr: "не json вообще")
    intent, query = llm_module.classify_intent("любой текст")
    assert (intent, query) == ("save", "")


def test_classify_intent_defaults_to_save_on_non_object_json(monkeypatch, fresh_db):
    monkeypatch.setitem(llm_module._PROVIDERS, "ollama", lambda p, pr: '"просто строка"')
    intent, query = llm_module.classify_intent("любой текст")
    assert (intent, query) == ("save", "")


def test_answer_from_notes_empty_list_skips_llm_call(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("не должно было вызваться — нечего анализировать")

    monkeypatch.setitem(llm_module._PROVIDERS, "ollama", boom)
    result = llm_module.answer_from_notes("вопрос", [])
    assert result == "Не нашёл ничего похожего в сохранённом."


def test_answer_from_notes_uses_retrieved_notes(monkeypatch, fresh_db):
    captured = {}

    def fake_call(prompt, provider):
        captured["prompt"] = prompt
        return "  Пост был про дронов на руднике.  "

    monkeypatch.setitem(llm_module._PROVIDERS, "ollama", fake_call)
    notes = [{"summary": "Boston Dynamics роботы на руднике", "tags": ["роботы"]}]
    answer = llm_module.answer_from_notes("что там было про дронов", notes)

    assert answer == "Пост был про дронов на руднике."  # обрезаны пробелы
    assert "что там было про дронов" in captured["prompt"]
    assert "Boston Dynamics" in captured["prompt"]


def test_generate_article_empty_notes():
    result = llm_module.generate_article("тема", [])
    assert "не из чего писать" in result


def test_generate_article_uses_notes(monkeypatch, fresh_db):
    captured = {}

    def fake_call(prompt, provider):
        captured["prompt"] = prompt
        return "Готовая статья..."

    monkeypatch.setitem(llm_module._PROVIDERS, "ollama", fake_call)
    notes = [{"summary": "видеокарты дорожают"}, {"summary": "GDDR7 в новых чипах"}]
    article = llm_module.generate_article("видеокарты", notes)

    assert article == "Готовая статья..."
    assert "видеокарты" in captured["prompt"] and "GDDR7" in captured["prompt"]


def test_call_ollama_request_shape(monkeypatch):
    captured = {}

    class FakeResp:
        ok = True

        def json(self):
            return {"response": "ok"}

    def fake_post(url, json, timeout):
        captured["url"] = url
        captured["json"] = json
        return FakeResp()

    monkeypatch.setattr("requests.post", fake_post)
    out = llm_module._call_ollama("мой промпт", "ollama")

    assert out == "ok"
    assert captured["url"] == f"{llm_module.OLLAMA_HOST}/api/generate"
    assert captured["json"]["prompt"] == "мой промпт"
    assert captured["json"]["stream"] is False


def test_call_ollama_vision_sends_base64_image(monkeypatch):
    captured = {}

    class FakeResp:
        ok = True

        def json(self):
            return {"response": "vision-ok"}

    def fake_post(url, json, timeout):
        captured["json"] = json
        return FakeResp()

    monkeypatch.setattr("requests.post", fake_post)
    image_bytes = b"\x89PNG-fake-bytes"
    out = llm_module._call_ollama_vision(image_bytes, "промпт", "ollama")

    assert out == "vision-ok"
    assert captured["json"]["images"] == [base64.b64encode(image_bytes).decode()]


def test_call_ollama_raises_with_response_body_on_error(monkeypatch):
    class FakeResp:
        ok = False
        status_code = 404
        text = '{"error": "model not found"}'

    monkeypatch.setattr("requests.post", lambda *a, **k: FakeResp())
    try:
        llm_module._call_ollama("промпт", "ollama")
        assert False, "должно было бросить исключение"
    except RuntimeError as e:
        assert "model not found" in str(e)


def test_get_active_provider_defaults_and_switches(fresh_db):
    assert llm_module.get_active_provider() == llm_module.DEFAULT_PROVIDER
    if "openai" in llm_module.PROVIDER_KEYS and llm_module.PROVIDER_KEYS.get("ollama"):
        llm_module.set_active_provider("ollama")
        assert llm_module.get_active_provider() == "ollama"


def test_set_active_provider_rejects_provider_without_key(fresh_db):
    try:
        llm_module.set_active_provider("anthropic")
        assert False, "anthropic без ключа не должен приниматься"
    except ValueError:
        pass


def test_available_providers_only_lists_ones_with_keys():
    available = llm_module.available_providers()
    assert "ollama" in available  # ollama всегда доступна ("local"), без ключа
    assert "anthropic" not in available  # ключ не задан в тестовом окружении


def test_call_codex_vision_writes_image_to_temp_file_and_uses_dash_i(monkeypatch, tmp_path):
    """Проверка механики вызова (не живой codex — его тут нет). -i должен
    указывать на реальный временный файл с картинкой, а не куда-то ещё."""
    captured = {}

    class FakeResult:
        returncode = 0
        stderr = ""

    def fake_run(cmd, input, capture_output, text, timeout, env):
        captured["cmd"] = cmd
        i_index = cmd.index("-i")
        image_path = cmd[i_index + 1]
        with open(image_path, "rb") as f:
            captured["image_bytes_on_disk"] = f.read()
        out_index = cmd.index("-o")
        with open(cmd[out_index + 1], "w") as f:
            f.write('{"summary": "ок", "tags": ["t"]}')
        return FakeResult()

    monkeypatch.setattr("subprocess.run", fake_run)
    fake_image = b"\xff\xd8\xff\xe0real-looking-jpeg-bytes"
    raw = llm_module._call_codex_vision(fake_image, "промпт", "codex")

    assert "-i" in captured["cmd"]
    assert captured["image_bytes_on_disk"] == fake_image
    assert raw == '{"summary": "ок", "tags": ["t"]}'


def test_vision_providers_includes_codex():
    """Реальный баг из прода: провайдер codex не был в _VISION_PROVIDERS —
    любое фото при активном codex падало с KeyError, ловилось как общая
    ошибка."""
    assert "codex" in llm_module._VISION_PROVIDERS


def test_analyze_image_and_tag_works_with_codex_provider(monkeypatch, fresh_db):
    """End-to-end: раньше это падало с KeyError('codex') — теперь работает."""
    fresh_db.set_setting("llm_provider", "codex")

    def fake_codex_vision(image_bytes, prompt, provider):
        return '{"summary": "матрица Адамара", "tags": ["математика"]}'

    monkeypatch.setitem(llm_module._VISION_PROVIDERS, "codex", fake_codex_vision)
    result = llm_module.analyze_image_and_tag(b"fake-image", "текст про гипотезу Адамара")
    assert result == {"summary": "матрица Адамара", "tags": ["математика"]}
