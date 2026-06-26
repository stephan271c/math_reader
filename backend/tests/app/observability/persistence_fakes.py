from __future__ import annotations


class BrokenSessionFactory:
    def __call__(self):
        raise RuntimeError("database unavailable")
