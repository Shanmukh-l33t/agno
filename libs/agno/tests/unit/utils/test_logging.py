import logging
from unittest.mock import Mock

from agno.utils import log as log_module
from agno.utils.log import AgnoLogger, configure_agno_logging


class _RecordListHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def _logger_with_records(name: str):
    logger = AgnoLogger(name)
    logger.setLevel(logging.DEBUG)
    handler = _RecordListHandler()
    logger.addHandler(handler)
    return logger, handler.messages


def test_configure_agno_logging_sets_global_logger():
    """Test that configure_agno_logging can set the global logger."""
    mock_logger = Mock()
    original_logger = log_module.logger

    try:
        # Configure Agno to use the custom logger and assert it works
        configure_agno_logging(custom_default_logger=mock_logger)
        assert log_module.logger is mock_logger

        # Import our general log_info, call it and assert it used our custom logger
        from agno.utils.log import log_info

        log_info("Test message")

        mock_logger.info.assert_called_once_with("Test message")

    finally:
        log_module.logger = original_logger


def test_configure_agno_logging_sets_specialized_loggers():
    """Test that configure_agno_logging can set agent_logger, team_logger, and workflow_logger."""
    mock_agent_logger = Mock()
    mock_team_logger = Mock()
    mock_workflow_logger = Mock()

    original_agent_logger = log_module.agent_logger
    original_team_logger = log_module.team_logger
    original_workflow_logger = log_module.workflow_logger

    try:
        configure_agno_logging(
            custom_agent_logger=mock_agent_logger,
            custom_team_logger=mock_team_logger,
            custom_workflow_logger=mock_workflow_logger,
        )
        assert log_module.agent_logger is mock_agent_logger
        assert log_module.team_logger is mock_team_logger
        assert log_module.workflow_logger is mock_workflow_logger

    finally:
        log_module.agent_logger = original_agent_logger
        log_module.team_logger = original_team_logger
        log_module.workflow_logger = original_workflow_logger


def test_agno_logger_formats_positional_args():
    logger, messages = _logger_with_records("test-agno-logger-format")

    logger.info("hello %s", "world")
    logger.debug("n=%d", 1)

    assert messages == ["hello world", "n=1"]


def test_module_logging_formats_positional_args(monkeypatch):
    logger, messages = _logger_with_records("test-module-format")
    monkeypatch.setattr(log_module, "logger", logger)
    monkeypatch.setattr(log_module, "debug_on", True)
    monkeypatch.setattr(log_module, "debug_level", 1)

    log_module.log_info("hello %s", "world")
    log_module.log_debug("n=%d", 1)

    assert messages == ["hello world", "n=1"]


def test_center_and_symbol_keyword_args_are_preserved(monkeypatch):
    monkeypatch.setattr(log_module, "center_header", lambda message, symbol="*": f"{symbol}{message}{symbol}")
    logger, messages = _logger_with_records("test-center-keyword")
    monkeypatch.setattr(log_module, "logger", logger)
    monkeypatch.setattr(log_module, "debug_on", True)
    monkeypatch.setattr(log_module, "debug_level", 1)

    logger.info("title", center=True, symbol="=")
    logger.debug("subtitle", center=True, symbol="-")
    log_module.log_info("heading", center=True, symbol="=")
    log_module.log_debug("section", center=True, symbol="-")

    assert messages == [
        "=title=",
        "-subtitle-",
        "=heading=",
        "-section-",
    ]
