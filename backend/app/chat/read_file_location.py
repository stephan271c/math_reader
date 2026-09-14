"""Immutable location schemas shared by chat payloads and source readers."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr

from app.chat.tool_contract import READ_FILE_LOCATION_DESCRIPTIONS


class PdfPageLocation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["page"] = Field(
        description=READ_FILE_LOCATION_DESCRIPTIONS["page_kind"]
    )
    page: Annotated[
        StrictInt,
        Field(ge=1, description=READ_FILE_LOCATION_DESCRIPTIONS["page"]),
    ]


class DocumentHeadingLocation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["chapter", "section"] = Field(
        description=READ_FILE_LOCATION_DESCRIPTIONS["heading_kind"]
    )
    heading: Annotated[
        StrictStr,
        Field(min_length=1, description=READ_FILE_LOCATION_DESCRIPTIONS["heading"]),
    ]


class CurrentReadingLocation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["current"] = Field(
        description=READ_FILE_LOCATION_DESCRIPTIONS["current_kind"]
    )


ReadFileLocation = Annotated[
    PdfPageLocation | DocumentHeadingLocation | CurrentReadingLocation,
    Field(discriminator="kind"),
]
