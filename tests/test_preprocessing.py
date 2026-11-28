from src.preprocessing import normalise_bg


def test_normalise_bg():
    text = "много   добър   филм!"
    result = normalise_bg(text)
    assert result == "много добър филм!"