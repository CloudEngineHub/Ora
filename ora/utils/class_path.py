"""Class-path helpers + mixin for polymorphic pydantic cfg dispatch.

``ClassPathDispatchMixin`` is inherited by every polymorphic cfg
root ([BaseModuleCfg][ora.models.base_module.BaseModuleCfg], ``BaseVLADatasetCfg``,
``BaseVLMDatasetCfg``) so dumped cfgs carry a ``class_path``
(``"module:QualName"``) tag and re-validation dispatches back to the
concrete subclass via ``resolve_class``. No central registry — new
subclasses register nowhere.
"""

from __future__ import annotations

import importlib

from pydantic import BaseModel, model_serializer, model_validator


def class_path_of(obj: object) -> str:
    """Return the import path for ``type(obj)`` in the ``"module:qualname"`` form."""
    cls = type(obj)
    return f"{cls.__module__}:{cls.__qualname__}"


def canonical_class_path(path: str) -> str:
    """Translate the package prefix in class tags from pre-Ora checkpoints."""
    if path.startswith("one_model."):
        return "ora." + path.removeprefix("one_model.")
    return path


def resolve_class(path: str) -> type:
    """Look up a class by its ``"module:qualname"`` import path.

    Raises:
        ValueError: The path does not contain the expected ``:`` separator.
        ModuleNotFoundError: The module component does not import.
        AttributeError: The module imports but the qualname is missing.
    """
    mod_name, sep, qualname = canonical_class_path(path).partition(":")
    if not sep or not qualname:
        raise ValueError(f"Expected class_path in 'module:QualName' form, got {path!r}. The ':' separator is required.")
    module = importlib.import_module(mod_name)
    obj = module
    for part in qualname.split("."):
        obj = getattr(obj, part)
    if not isinstance(obj, type):
        raise TypeError(f"class_path {path!r} resolved to {obj!r}, expected a class.")
    return obj


class UnsetClsVar:
    """Descriptor that raises NotImplementedError until a subclass overrides.

    Declared on a dispatch-cfg root for a ``*_cls`` ClassVar (``module_cls``,
    ``adapter_cls``, ``tokenizer_cls``) so a forgotten override surfaces loudly
    at first access rather than dispatching to a wrong (or missing) target.
    Non-data descriptor — a subclass's class-level assignment shadows it.

    (``base_module`` and ``base_dataset_cfg`` predate this shared home and carry
    their own private copies; new dispatch roots should use this one.)
    """

    def __init__(self, name: str) -> None:
        self._name = name

    def __get__(self, instance, owner):
        raise NotImplementedError(f"{owner.__name__} must override ClassVar {self._name!r} with the target class.")


class ClassPathDispatchMixin(BaseModel):
    """Round-trip a polymorphic pydantic root via a ``class_path`` tag.

    Mixed into a pydantic root (``BaseXxxCfg``); concrete subclasses
    inherit the behavior automatically. ``model_dump`` tags the output
    with the fully-qualified class path; ``model_validate`` called on the
    root (or on any intermediate base) dispatches to the concrete
    subclass resolved by ``resolve_class``. When ``model_validate``
    is called directly on the concrete subclass, the validator passes
    through after popping the tag so ``extra="forbid"`` accepts the input.
    Resolved tags must name a subclass of the validating config type.
    """

    @model_validator(mode="wrap")
    @classmethod
    def _dispatch_class_path(cls, data, handler):
        if isinstance(data, dict) and "class_path" in data:
            data = dict(data)
            target = resolve_class(data.pop("class_path"))
            if not issubclass(target, cls):
                raise TypeError(f"class_path resolves to {target.__name__}, expected a subclass of {cls.__name__}.")
            if target is not cls:
                return target.model_validate(data)
        return handler(data)

    @model_serializer(mode="wrap")
    def _emit_class_path(self, handler):
        data = handler(self)
        data["class_path"] = class_path_of(self)
        return data
