"""Email-driven action agent for the supplied interview exercise."""

from .application.agent import EmailActionAgent
from .domain.models import ProcessOutcome

__all__ = ["EmailActionAgent", "ProcessOutcome"]
