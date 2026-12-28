"""Robust parser and validator for structured LLM intrusion detection outputs."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional


def _clamp_confidence(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        num = float(val)
        if num > 1.0 and num <= 100.0:
            num = num / 100.0
        return round(max(0.0, min(1.0, num)), 4)
    except (TypeError, ValueError):
        return None


def parse_llm_response(raw_text: str) -> Dict[str, Any]:
    """Parse an LLM response into validated structured prediction fields.

    Returns:
        {
            "valid": bool,
            "classification": "BENIGN" | "ATTACK" | "INVALID",
            "y_pred": 0 | 1 | None,
            "confidence": float | None,
            "explanation": str,
            "raw_response": str,
            "parse_method": "json" | "regex" | "failed",
        }
    """
    text = (raw_text or "").strip()
    if not text:
        return {
            "valid": False,
            "classification": "INVALID",
            "y_pred": None,
            "confidence": None,
            "explanation": "Empty response received from LLM.",
            "raw_response": "",
            "parse_method": "failed",
        }

    # 1. Try direct JSON or fenced JSON block extraction
    json_candidates = [text]
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    json_candidates.extend(fenced)
    brace_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if brace_match:
        json_candidates.append(brace_match.group(0))

    for candidate in json_candidates:
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                raw_cls = str(obj.get("classification", obj.get("label", ""))).strip().upper()
                if "ATTACK" in raw_cls or raw_cls == "1":
                    cls_norm, y_pred = "ATTACK", 1
                elif "BENIGN" in raw_cls or "NORMAL" in raw_cls or raw_cls == "0":
                    cls_norm, y_pred = "BENIGN", 0
                else:
                    continue
                conf = _clamp_confidence(obj.get("confidence"))
                exp = str(obj.get("explanation", "")).strip() or "No explanation provided."
                return {
                    "valid": True,
                    "classification": cls_norm,
                    "y_pred": y_pred,
                    "confidence": conf,
                    "explanation": exp,
                    "raw_response": text,
                    "parse_method": "json",
                }
        except (json.JSONDecodeError, TypeError):
            continue

    # 2. Fallback regex extraction
    cls_match = re.search(
        r"(?:classification|prediction|label)\s*[:=]\s*['\"]?(ATTACK|BENIGN|NORMAL)['\"]?",
        text,
        flags=re.IGNORECASE,
    )
    if cls_match:
        token = cls_match.group(1).upper()
        cls_norm = "ATTACK" if token == "ATTACK" else "BENIGN"
        conf_match = re.search(r"confidence\s*[:=]\s*([0-9]*\.?[0-9]+)", text, flags=re.IGNORECASE)
        conf = _clamp_confidence(conf_match.group(1)) if conf_match else None
        return {
            "valid": True,
            "classification": cls_norm,
            "y_pred": 1 if cls_norm == "ATTACK" else 0,
            "confidence": conf,
            "explanation": text[:280],
            "raw_response": text,
            "parse_method": "regex",
        }

    # 3. Last-resort unambiguous keyword match
    upper = text.upper()
    has_attack = bool(re.search(r"\bATTACK\b", upper))
    has_benign = bool(re.search(r"\bBENIGN\b", upper))
    if has_attack ^ has_benign:
        cls_norm = "ATTACK" if has_attack else "BENIGN"
        return {
            "valid": True,
            "classification": cls_norm,
            "y_pred": 1 if cls_norm == "ATTACK" else 0,
            "confidence": None,
            "explanation": text[:280],
            "raw_response": text,
            "parse_method": "regex",
        }

    return {
        "valid": False,
        "classification": "INVALID",
        "y_pred": None,
        "confidence": None,
        "explanation": "Could not reliably extract BENIGN/ATTACK classification from model output.",
        "raw_response": text,
        "parse_method": "failed",
    }
