"""Core invariant tests (expanded in Milestones 1-4)."""


def test_package_import() -> None:
    import voiceaudit

    assert voiceaudit.__version__ == "0.1.0"
