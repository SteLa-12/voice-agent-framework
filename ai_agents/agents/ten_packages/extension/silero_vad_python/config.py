#
# This file is part of TEN Framework, an open source project.
# Licensed under the Apache License, Version 2.0.
#
from typing import Literal

from pydantic import BaseModel, Field


class SileroVADConfig(BaseModel):
    prefix_padding_ms: int = Field(default=120, ge=0)
    silence_duration_ms: int = Field(default=1000, ge=0)
    vad_threshold: float = Field(default=0.5, ge=0, le=1)
    hop_size_ms: Literal[32] = 32
    dump: bool = False
    dump_path: str = ""
