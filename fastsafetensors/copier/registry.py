# SPDX-License-Identifier: Apache-2.0

import functools
import platform
from typing import Any, Callable, Dict, Optional, Type

from ..common import SafeTensorsMetadata, staging_enabled
from ..frameworks import FrameworkOpBase
from ..st_types import Device, DeviceType
from .base import CopierInterface

CopierType = str
CopierConstructFunc = Callable[
    [SafeTensorsMetadata, Device, FrameworkOpBase], CopierInterface
]
CopierConstructorFactory = Callable[..., CopierConstructFunc]

_copier_registry: Dict[CopierType, CopierConstructorFactory] = {}
_copier_class_registry: Dict[CopierType, Type[CopierInterface]] = {}
_copier_init_checks: Dict[CopierType, Callable[..., bool]] = {}
_copier_library_loaders: Dict[CopierType, Callable[..., Optional[bool]]] = {}
_staging_copier_types: set[CopierType] = set()


def register_copier_constructor(
    copier_type: CopierType,
    copier_class: Optional[Type[CopierInterface]] = None,
    *,
    load_library: Optional[Callable[..., Optional[bool]]] = None,
    init_and_check: Optional[Callable[..., bool]] = None,
    staging: bool = False,
):
    """Register a factory for *copier_type*.

    *copier_class* is the ``CopierInterface`` subclass the factory builds.
    Registering it lets callers reach the copier's class-level policy (e.g.
    ``chunk_transient_multiplier``) before any instance exists; see
    ``copier_class_of``.

    ``load_library`` runs before ``init_and_check`` and may return False when
    backend libraries are unavailable. None/True means loading succeeded.
    ``init_and_check`` optionally initializes and checks the requested device/options.
    It must not choose or construct a replacement backend.
    The registered factory only constructs the selected backend. Callers must
    run ``select_copier`` first to load, initialize and resolve the backend.
    A ``staging`` registration remains opt-in even after its module was loaded.
    """

    def decorator(factory_func: CopierConstructorFactory) -> CopierConstructorFactory:
        @functools.wraps(factory_func)
        def factory(*args: Any, **kwargs: Any) -> CopierConstructFunc:
            construct = factory_func(*args, **kwargs)
            # Preserve the actual copier tag if the constructor already has one.
            if getattr(construct, "copier_class", None) is None:
                try:
                    construct.copier_class = copier_class  # type: ignore[attr-defined]
                except AttributeError:
                    pass  # exotic callable that rejects attributes; tag is optional
            return construct

        _copier_registry[copier_type] = factory
        if staging:
            _staging_copier_types.add(copier_type)
        else:
            _staging_copier_types.discard(copier_type)
        if load_library is not None:
            _copier_library_loaders[copier_type] = load_library
        else:
            _copier_library_loaders.pop(copier_type, None)
        if init_and_check is not None:
            _copier_init_checks[copier_type] = init_and_check
        else:
            _copier_init_checks.pop(copier_type, None)
        if copier_class is not None:
            _copier_class_registry[copier_type] = copier_class
        return factory

    return decorator


def _get_staging_copier_hooks():
    if not staging_enabled():
        return None
    try:
        import fastsafetensors.staging.copier as copier
    except ModuleNotFoundError as exc:
        # Release builds may not ship staging; don't hide broken dependencies.
        if exc.name not in (
            "fastsafetensors.staging",
            "fastsafetensors.staging.copier",
        ):
            raise
        return None
    return copier


def _copier_enabled(copier_type: CopierType) -> bool:
    hooks = _get_staging_copier_hooks()
    if hooks is not None:
        hooks.register_staging_copiers()
        return True
    return copier_type not in _staging_copier_types


def resolve_copier_type(
    device: Device,
    requested: Optional[CopierType],
    *,
    nogds: bool = False,
    use_fgds: bool = False,
    framework: Optional[FrameworkOpBase] = None,
) -> CopierType:
    """Determine which backend to request; leave probing to ``select_copier``."""
    if device.type not in (DeviceType.CPU, DeviceType.CUDA, DeviceType.GPU):
        if not staging_enabled():
            raise ValueError(
                f"Device '{device.as_str()}' requires FASTSAFETENSORS_ENABLE_STAGING=1"
            )
        hooks = _get_staging_copier_hooks()
        required = (
            hooks.get_staging_copier_policy(device) if hooks is not None else None
        )
        if required is None:
            raise ValueError(f"No staging copier policy for device '{device.as_str()}'")
        if requested is not None and requested != required:
            raise ValueError(f"Device '{device.as_str()}' requires copier '{required}'")
        return required

    if requested is not None:
        return requested
    if nogds:
        from .unified import is_unified_memory_system

        if device.type != DeviceType.CPU and is_unified_memory_system(framework):
            return "unified"
        return "nogds"
    if use_fgds:
        return "fgds"
    if platform.system() == "Windows":
        return "dstorage"
    return "gds"


def _require_copier_enabled(copier_type: CopierType) -> None:
    if not _copier_enabled(copier_type):
        raise ValueError(
            f"Copier '{copier_type}' requires FASTSAFETENSORS_ENABLE_STAGING=1"
        )


def get_copier_class(copier_type: CopierType) -> Type[CopierInterface]:
    """The ``CopierInterface`` subclass registered for *copier_type*.

    This is the statically requested copier. When a constructor is already in
    hand, prefer ``copier_class_of`` -- a factory may have fallen back to a
    different copier than the type name suggests.

    Falls back to ``CopierInterface`` itself when a factory was registered
    without its class, so class-level policy hits the interface defaults
    (which raise ``NotImplementedError``) rather than a wrong guess.
    """
    if not _copier_enabled(copier_type):
        return CopierInterface
    return _copier_class_registry.get(copier_type, CopierInterface)


def copier_class_of(construct: CopierConstructFunc) -> Type[CopierInterface]:
    """The ``CopierInterface`` subclass *construct* will actually build.

    Reads the tag applied by ``register_copier_constructor``, so it survives a
    factory delegating to another copier's factory. Unregistered constructors
    fall back to ``CopierInterface`` (whose class-level policy refuses).
    """
    return getattr(construct, "copier_class", None) or CopierInterface


def load_and_init_and_check_copier(
    copier_type: CopierType, device: Device, **kwargs
) -> bool:
    """Load backend libraries, then initialize/check without constructing a reader.

    Backend probes may initialize runtime libraries/drivers. Configuration and
    unexpected initialization errors propagate rather than triggering fallback.
    Registered backends without a probe are assumed available.
    """
    _require_copier_enabled(copier_type)
    if copier_type not in _copier_registry:
        raise KeyError(f"Copier type '{copier_type}' is not registered")
    loader = _copier_library_loaders.get(copier_type)
    if loader is not None and loader(device, **kwargs) is False:
        return False
    probe = _copier_init_checks.get(copier_type)
    return probe(device, **kwargs) if probe is not None else True


def select_copier(copier_type: CopierType, device: Device, **kwargs) -> CopierType:
    """Resolve the final backend before constructing any copier resources."""
    if load_and_init_and_check_copier(copier_type, device, **kwargs):
        return copier_type
    if copier_type == "gds":
        from .unified import is_unified_memory_system

        if device.type != DeviceType.CPU and is_unified_memory_system(
            kwargs.get("framework")
        ):
            copier_type = "unified"
        else:
            copier_type = "nogds"
    elif copier_type in ("fgds", "dstorage"):
        copier_type = "nogds"
    else:
        raise RuntimeError(f"Copier '{copier_type}' is unavailable")
    if not load_and_init_and_check_copier(copier_type, device, **kwargs):
        raise RuntimeError(f"Copier '{copier_type}' is unavailable")
    return copier_type


def create_copier_constructor(
    copier_type: CopierType, device: Device, **kwargs
) -> CopierConstructFunc:
    """Construct an already selected and initialized backend without fallback."""
    _require_copier_enabled(copier_type)
    if copier_type not in _copier_registry:
        raise KeyError(
            f"Copier type '{copier_type}' is not registered. "
            f"Available types: {list(_copier_registry.keys())}"
        )

    factory_func = _copier_registry[copier_type]
    return factory_func(device, **kwargs)
