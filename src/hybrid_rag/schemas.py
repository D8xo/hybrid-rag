"""Records retained from the original page through the final ranking."""

from datetime import date
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False, strict=True)


class Document(Record):
    document_id: Text
    source: Text
    version: Text
    url: str = Field(pattern=r"^https://[^/\s]+/\S+$")
    title: Text
    retrieved: date
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class Chunk(Record):
    chunk_id: Text
    document: Document
    section: Text
    anchor: str
    position: int = Field(ge=0)
    text: Text
    token_count: int = Field(gt=0)

    @property
    def link(self) -> str:
        return self.document.url + (f"#{self.anchor}" if self.anchor else "")


class SearchResult(Record):
    chunk: Chunk
    score: float
