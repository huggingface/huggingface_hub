pytest_plugins = ["pytester"]

FAKE_TOKEN = "hf_" + "a1B2c3D4e5" * 4


def test_token_redacted_in_failure_report(pytester, monkeypatch):
    """Tokens in locals (`--showlocals`) and captured output are redacted from the report."""
    monkeypatch.setenv("HF_TOKEN", "custom-format-token")
    pytester.makepyfile(
        f"""
        def test_fails():
            headers = {{"authorization": "Bearer {FAKE_TOKEN}"}}
            print("token:", "custom-format-token")
            assert False
        """
    )
    result = pytester.runpytest("--showlocals", "-p", "huggingface_hub")
    result.assert_outcomes(failed=1)
    output = result.stdout.str()
    assert FAKE_TOKEN not in output
    assert "custom-format-token" not in output
    assert "'Bearer hf_***'" in output
