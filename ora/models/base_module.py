"""Portable configuration shared by checkpoint adapters."""

from typing import ClassVar, Literal

from pydantic import ConfigDict

from ora.utils.class_path import ClassPathDispatchMixin

NormType = Literal["zscore", "quantile", "quantile_regularize"]


class BaseModuleCfg(ClassPathDispatchMixin):
    """Validate the adapter configuration serialized alongside inference weights."""

    model_config = ConfigDict(extra="forbid", strict=True, validate_assignment=True)
    adapter_cls: ClassVar[type]
    arch_source: str
    pretrained: str | None = None
