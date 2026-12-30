from typing import Literal, Optional

from pydantic import BaseModel, Field


class PredictionInput(BaseModel):
    race_type: Literal["road", "trail"] = "road"
    km_wk_4w: float = Field(gt=0)
    pace_4w: float = Field(gt=0)
    elev_4w: float = Field(ge=0)
    n_4w: float = Field(gt=0)
    longest_4w: float = Field(gt=0)
    race_distance_km: float = Field(gt=0)
    race_elev_m: float = Field(default=0, ge=0)
    cot_minutes: Optional[float] = Field(default=None, gt=0)


class ActualFinishInput(BaseModel):
    actual_time_min: float = Field(gt=0)


class LegacyActualFinishInput(BaseModel):
    actual_finish_minutes: float = Field(gt=0)
