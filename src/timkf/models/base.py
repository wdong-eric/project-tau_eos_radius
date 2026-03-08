from pydantic import BaseModel, Field, field_validator, model_validator
from typing import Optional, ClassVar


class ModelConfig(BaseModel):
    """Base configuration model with validation"""

    AVAILABLE_NUMERIC_IMPLS: ClassVar[list[str]] = ["numpy", "jax"]
    numeric_impl: str = Field("numpy", frozen=True)

    subtract_linear_trend: bool = Field(default=True)
    """Residualisation options"""
    Omega_ref: Optional[float] = Field(default=None)
    subtract_quadratic_trend: bool = Field(default=True)
    Omega_dot_ref: Optional[float] = Field(default=None)
    # whether the data is the residuals
    IS_RESIDUAL: bool = Field(default=False)

    @field_validator("numeric_impl")
    @classmethod
    def check_numeric_impl(cls, v):
        if v not in cls.AVAILABLE_NUMERIC_IMPLS:
            raise ValueError("numeric_impl must be either 'numpy' or 'jax'")
        return v

    @model_validator(mode="after")
    def check_omega_ref_omega_dot_ref(self):
        if self.IS_RESIDUAL:
            print("Data is residualised. Checking if used parameters are given.")
            if self.Omega_ref is None or self.Omega_dot_ref is None:
                raise ValueError(
                    "Both Omega_ref and Omega_dot_ref must be provided if IS_RESIDUAL is True"
                )
        if self.subtract_linear_trend:
            if self.Omega_ref is None:
                raise ValueError(
                    "Omega_ref must be provided if subtract_linear_trend is True"
                )
        if self.subtract_quadratic_trend:
            if self.Omega_ref is None or self.Omega_dot_ref is None:
                raise ValueError(
                    "Omega_ref and Omega_dot_ref must be provided if subtract_quadratic_trend is True"
                )
        return self
