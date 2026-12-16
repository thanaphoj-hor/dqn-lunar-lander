from typing import Annotated

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field


class Settings(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True, allow_inf_nan=False
    )


Probability = Annotated[float, Field(ge=0, le=1)]
YamlSequence = BeforeValidator(lambda v: tuple(v) if isinstance(v, list) else v)
