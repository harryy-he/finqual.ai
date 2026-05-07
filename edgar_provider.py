from __future__ import annotations


class EdgarProvider:
    """
    Placeholder provider wrapper for EDGAR connectivity.
    """

    def __init__(self, user_agent: str):
        self.user_agent = user_agent
        self.headers = {"User-Agent": user_agent}
