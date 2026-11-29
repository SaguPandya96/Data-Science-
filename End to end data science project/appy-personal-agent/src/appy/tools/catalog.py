"""Every tool the agent gets, in one list."""

from __future__ import annotations

from appy.tools.builtin import builtin_tools
from appy.tools.calendar_tools import calendar_tools
from appy.tools.chat_tools import chat_tools
from appy.tools.docs_tools import docs_tools
from appy.tools.expense_tools import expense_tools
from appy.tools.followup_tools import followup_tools
from appy.tools.mail_tools import mail_tools
from appy.tools.registry import Tool
from appy.tools.style_tools import style_tools
from appy.tools.travel_tools import travel_tools
from appy.tools.triage_tools import triage_tools


def all_tools() -> list[Tool]:
    return [
        *builtin_tools(),
        *mail_tools(),
        *calendar_tools(),
        *followup_tools(),
        *triage_tools(),
        *expense_tools(),
        *travel_tools(),
        *style_tools(),
        *docs_tools(),
        *chat_tools(),
    ]
