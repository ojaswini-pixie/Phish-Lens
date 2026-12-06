from src.feature_engineering import validate_url

def test_valid_urls():
    assert validate_url("https://example.com")[0]
    assert validate_url("example.com/path")[0]

def test_invalid_urls():
    assert not validate_url("")[0]
    assert not validate_url("javascript:alert(1)")[0]
    assert not validate_url("https://")[0]
    assert not validate_url("https://bad host.com")[0]
