"""
Abstract base class for all agents.
"""
from abc import ABC, abstractmethod
from typing import Any
import logging

from .message import Message, MessageType

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    def __init__(self, name: str, verbose: bool = True):
        self.name = name
        self.verbose = verbose
        self._state: dict = {}

    def send(self, recipient: str, content: Any, msg_type: MessageType = MessageType.RESPONSE) -> Message:
        msg = Message(sender=self.name, recipient=recipient, msg_type=msg_type, content=content)
        if self.verbose:
            logger.debug(f"[{self.name}] → {recipient}")
        return msg

    @abstractmethod
    def run(self, data: Any, **kwargs) -> Any:
        """Execute the agent's core task and return results."""
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}')"
