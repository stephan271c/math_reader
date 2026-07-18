from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import sqlalchemy as sa
from sqlalchemy import create_engine
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.orm import Session

from app.chat.models import ChatMessage, ChatThread
from app.chat.enums import ChatMessageRole
from app.db.base import Base
from app.projects.models import Project
from app.db.sanitization import strip_nul_chars, strip_nul_chars_from_string
from app.db.types import NulStrippingIntegerList, NulStrippingStringList


def test_strip_nul_chars_removes_nested_string_nuls() -> None:
    payload = {
        "bad\x00key": [
            "a\x00b",
            {"nested": "c\x00d"},
            3,
            None,
        ],
        "unchanged": False,
    }

    assert strip_nul_chars(payload) == {
        "badkey": [
            "ab",
            {"nested": "cd"},
            3,
            None,
        ],
        "unchanged": False,
    }


def test_strip_nul_chars_from_string_preserves_non_nul_content() -> None:
    assert strip_nul_chars_from_string(" alpha\x00 beta ") == " alpha beta "


def test_string_text_and_json_types_strip_nul_chars_on_persist(
    tmp_path: Path,
) -> None:
    engine = create_engine(f"sqlite:///{tmp_path / 'nul-stripping.sqlite3'}")
    Base.metadata.create_all(
        engine,
        tables=[Project.__table__, ChatThread.__table__, ChatMessage.__table__],
    )
    project_id = uuid4()
    thread_id = uuid4()
    message_id = uuid4()

    with Session(engine) as session:
        project = Project(id=project_id, name="Pro\x00ject")
        thread = ChatThread(
            id=thread_id,
            project_id=project_id,
            title="Thread\x00 title",
        )
        message = ChatMessage(
            id=message_id,
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content="Hello\x00 chat",
            metadata_json={
                "tool\x00": {
                    "nested\x00key": [
                        "meta\x00data",
                        {"inner\x00key": "inner\x00value"},
                    ]
                },
                "unchanged": 1,
            },
        )
        session.add_all([project, thread, message])
        session.commit()

    with Session(engine) as session:
        project = session.get(Project, project_id)
        thread = session.get(ChatThread, thread_id)
        message = session.get(ChatMessage, message_id)

        assert project is not None
        assert thread is not None
        assert message is not None
        assert project.name == "Project"
        assert thread.title == "Thread title"
        assert message.content == "Hello chat"
        assert message.metadata_json == {
            "tool": {
                "nestedkey": [
                    "metadata",
                    {"innerkey": "innervalue"},
                ]
            },
            "unchanged": 1,
        }


def test_string_list_type_strips_nul_chars_on_bind() -> None:
    value = ["E\x00=mc", "x\x00+y"]

    assert NulStrippingStringList().process_bind_param(value, sqlite.dialect()) == [
        "E=mc",
        "x+y",
    ]


def test_integer_list_type_preserves_integer_values_on_bind() -> None:
    value = [1, 2]

    assert NulStrippingIntegerList().process_bind_param(value, sqlite.dialect()) == [
        1,
        2,
    ]


def test_list_types_use_json_for_sqlite_and_arrays_for_postgres() -> None:
    sqlite_dialect = sqlite.dialect()
    postgres_dialect = postgresql.dialect()

    string_list = NulStrippingStringList()
    integer_list = NulStrippingIntegerList()

    assert isinstance(string_list.load_dialect_impl(sqlite_dialect), sa.JSON)
    assert isinstance(integer_list.load_dialect_impl(sqlite_dialect), sa.JSON)

    postgres_string_type = string_list.load_dialect_impl(postgres_dialect)
    assert isinstance(postgres_string_type, ARRAY)
    assert isinstance(postgres_string_type.item_type, sa.Text)

    postgres_integer_type = integer_list.load_dialect_impl(postgres_dialect)
    assert isinstance(postgres_integer_type, ARRAY)
    assert isinstance(postgres_integer_type.item_type, sa.Integer)
