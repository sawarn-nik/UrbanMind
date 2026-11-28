def pytest_configure(config):
    config.addinivalue_line("markers", "slow: trains the T-HAN (deselect with -m 'not slow')")
