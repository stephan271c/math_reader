"""Statement verification compatibility facade."""

__all__ = [
    "ParseabilityError",
    "ThresholdConfig",
    "VerifierConfig",
    "Verifier",
    "verify_paper",
]

_LAZY_EXPORTS = {
    "ParseabilityError": (".types", "ParseabilityError"),
    "ThresholdConfig": (".types", "ThresholdConfig"),
    "VerifierConfig": (".types", "VerifierConfig"),
    "Verifier": (".engine", "Verifier"),
    "verify_paper": (".engine", "verify_paper"),
}


def __getattr__(name: str):
    try:
        module_name, symbol_name = _LAZY_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc

    from importlib import import_module

    value = getattr(import_module(module_name, __name__), symbol_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
