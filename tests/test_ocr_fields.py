from app.ocr.plate_ocr_engine import PlateOCREngine, is_valid_turkish_plate, normalize_turkish_plate


def test_turkish_normalization_does_not_claim_correctness():
    assert normalize_turkish_plate(" 34-abc 123 ") == "34ABC123"
    assert is_valid_turkish_plate("34ABC123")
    assert not is_valid_turkish_plate("99ABC123")


def test_character_and_region_confidence_are_separate():
    engine = object.__new__(PlateOCREngine)
    text, character, region = engine._parse_raw_result(
        {"text": "34ABC123", "char_probs": [0.8, 1.0], "region_prob": 0.35}
    )
    assert text == "34ABC123"
    assert character == 0.9
    assert region == 0.35
