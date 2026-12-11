import importlib
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest
from pandas import Timestamp

from weclone.data.models import Message, QaPair


def _load_data_processor(monkeypatch):
    pii_module = ModuleType("weclone.core.PII.pii_detector")
    pii_module.ChinesePIIDetector = object
    pii_module.PIIDetector = object
    monkeypatch.setitem(sys.modules, "weclone.core.PII.pii_detector", pii_module)

    cleaning_module = ModuleType("weclone.data.clean.strategies")
    cleaning_module.LLMCleaningStrategy = object
    cleaning_module.OlineLLMCleaningStrategy = object
    monkeypatch.setitem(sys.modules, "weclone.data.clean.strategies", cleaning_module)
    monkeypatch.delitem(sys.modules, "weclone.data.qa_generator", raising=False)

    return importlib.import_module("weclone.data.qa_generator").DataProcessor


def test_save_result_updates_configured_dataset_file(tmp_path, monkeypatch):
    DataProcessor = _load_data_processor(monkeypatch)
    dataset_dir = tmp_path / "custom-dataset"
    dataset_dir.mkdir()
    dataset_path = dataset_dir / "current-chat.json"
    dataset_path.write_text('[{"messages": [{"content": "stale data"}]}]', encoding="utf-8")
    (dataset_dir / "dataset_info.json").write_text(
        json.dumps({"custom-chat": {"file_name": "current-chat.json"}}),
        encoding="utf-8",
    )

    processor = DataProcessor.__new__(DataProcessor)
    processor.c = SimpleNamespace(dataset="custom-chat", dataset_dir=str(dataset_dir))
    qa_pair = QaPair(
        id=1,
        time=Timestamp("2026-08-26T00:00:00"),
        score=0,
        messages=[Message(role="user", content="fresh data")],
        images=[],
        system="",
    )
    monkeypatch.chdir(tmp_path)

    output_path = processor.save_result([qa_pair])

    saved_data = json.loads(dataset_path.read_text(encoding="utf-8"))
    assert saved_data[0]["messages"][0]["content"] == "fresh data"
    assert output_path == str(dataset_path)
    assert not (tmp_path / "dataset/res_csv/sft/sft-my.json").exists()


def test_save_result_rejects_non_object_dataset_entry(tmp_path, monkeypatch):
    DataProcessor = _load_data_processor(monkeypatch)
    dataset_dir = tmp_path / "custom-dataset"
    dataset_dir.mkdir()
    (dataset_dir / "dataset_info.json").write_text(
        json.dumps({"custom-chat": None}),
        encoding="utf-8",
    )

    processor = DataProcessor.__new__(DataProcessor)
    processor.c = SimpleNamespace(dataset="custom-chat", dataset_dir=str(dataset_dir))

    with pytest.raises(ValueError, match="must define file_name"):
        processor.save_result([])


def test_preview_skips_vllm_cleaner_dependency(monkeypatch):
    DataProcessor = _load_data_processor(monkeypatch)
    from weclone.utils.config_models import LanguageType, PlatformType

    config = SimpleNamespace(
        csv_folder="./dataset/csv",
        default_system="system",
        clean_dataset=SimpleNamespace(enable_clean=True, clean_strategy="llm"),
        online_llm_clear=False,
        platform=PlatformType.CHAT,
        include_type=[],
        blocked_words=[],
        privacy_args=SimpleNamespace(consent_file=None, require_confirmation=False),
        single_combine_strategy="none",
        qa_match_strategy="none",
        language=LanguageType.ZH,
        vision_api=SimpleNamespace(enable=False, api_key=None),
    )
    module = importlib.import_module("weclone.data.qa_generator")
    monkeypatch.setattr(module, "load_config", lambda arg_type: config)

    processor = DataProcessor(preview=True)

    assert processor.preview
    assert not hasattr(processor, "clean_strategy")
