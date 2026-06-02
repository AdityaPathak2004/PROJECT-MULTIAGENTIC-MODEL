"""
Inter-agent message types.
"""
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class MessageType(Enum):
    REQUEST = "request"
    RESPONSE = "response"
    STATUS = "status"
    ERROR = "error"


@dataclass
class Message:
    sender: str
    recipient: str
    msg_type: MessageType
    content: Any
    timestamp: datetime = field(default_factory=datetime.utcnow)
    metadata: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        return f"Message({self.sender} → {self.recipient}: {self.msg_type.value})"
