from src.feature_engineering import extract_url_features

def test_feature_extraction_counts():
    f = extract_url_features("https://secure-login.example.com/a?x=1&y=2")
    assert f["url_length"] > 0
    assert f["uses_https"] == 1
    assert f["num_query_params"] == 2
    assert f["term_login"] == 1

def test_ip_detection():
    f = extract_url_features("http://192.0.2.10/login")
    assert f["has_ip_address"] == 1
