from abc import ABC, abstractmethod
import logging


class BaseLogger(ABC):
    """
    Abstract base class for logger configuration.
    """

    @abstractmethod
    def get_logger(self) -> logging.Logger:
        """
        Returns a configured logger instance.
        """
        pass


class FileLogger(BaseLogger):
    """
    Concrete implementation for file-based logging.
    """

    def __init__(
        self,
        name: str,
        log_file: str,
        level: int = logging.INFO
    ):
        self.name = name
        self.log_file = log_file
        self.level = level

    def get_logger(self) -> logging.Logger:

        logger = logging.getLogger(self.name)

        # Prevent duplicate handlers
        if not logger.handlers:

            logger.setLevel(self.level)

            handler = logging.FileHandler(self.log_file)

            formatter = logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            )

            handler.setFormatter(formatter)

            logger.addHandler(handler)

        return logger