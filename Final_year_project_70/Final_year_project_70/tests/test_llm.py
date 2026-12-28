"""Tests for LLM prompt formatting and response parsing."""

from __future__ import annotations

import pandas as pd

from src.llm.prompt_templates import (
    build_classification_prompt,
    sample_few_shot_examples,
    select_text_features,
)
from src.llm.response_parser import parse_llm_response


def test_parse_valid_json_response():
    raw = '{"classification": "ATTACK", "confidence": 0.91, "explanation": "SYN flood pattern."}'
    parsed = parse_llm_response(raw)
    assert parsed["valid"] is True
    assert parsed["classification"] == "ATTACK"
    assert parsed["y_pred"] == 1
    assert parsed["confidence"] == 0.91
    assert parsed["parse_method"] == "json"


def test_parse_fenced_json_response():
    raw = '```json\n{"classification": "benign", "confidence": 85, "explanation": "Normal HTTPS."}\n```'
    parsed = parse_llm_response(raw)
    assert parsed["valid"] is True
    assert parsed["classification"] == "BENIGN"
    assert parsed["y_pred"] == 0
    assert parsed["confidence"] == 0.85


def test_parse_invalid_response():
    parsed = parse_llm_response("I am unsure whether this is benign or an attack.")
    assert parsed["valid"] is False
    assert parsed["classification"] == "INVALID"
    assert parsed["y_pred"] is None


def test_few_shot_prompt_generation():
    train_pool = pd.DataFrame(
        {
            "dst_port": [80, 443, 22, 8080, 53, 21],
            "flow_duration": [100, 200, 300, 400, 500, 600],
            "__label__": [0, 0, 1, 1, 0, 1],
            "__raw_label__": ["Benign", "Benign", "SSH-BruteForce", "DoS", "Benign", "FTP-BruteForce"],
        }
    )
    feats = select_text_features(list(train_pool.columns), max_features=5)
    examples = sample_few_shot_examples(train_pool, n_shots=3)
    assert len(examples) == 3
    prompt = build_classification_prompt({"dst_port": 80, "flow_duration": 9999}, feats, examples)
    assert "Example 1:" in prompt
    assert "Example 3:" in prompt
    assert "dst_port: 80" in prompt
