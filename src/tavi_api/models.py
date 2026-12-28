"""Map public Tavi model names to the wire IDs expected by clients and local weights."""

THREAD_ID = "xallbi-nam"
DABL_ID = "xallbi-ion"
FIMNO_ID = "xallmi-lem"
AUTO_ID = "xall-auto"

PUBLIC_MODELS = {
    THREAD_ID: "Thread 1",
    DABL_ID: "Dabl 1",
    FIMNO_ID: "Fimno 1",
}
CATALOG_NAMES = {**PUBLIC_MODELS, AUTO_ID: "Tavi Auto"}
_FAMILIES = {
    THREAD_ID: ("nam", "xall-nam", "xallbi-nam-73b"),
    DABL_ID: ("ion", "xall-ion"),
    FIMNO_ID: ("lem", "xall-lem"),
}
_MODEL_IDS = {alias: mid for mid, aliases in _FAMILIES.items() for alias in (mid, *aliases)}
for _mid, _name in PUBLIC_MODELS.items():
    _MODEL_IDS[_name.lower()] = _mid
    _MODEL_IDS[_name.lower().replace(" ", "-")] = _mid

FAST_IDS = {"tavi-fast", "xall-fast"}
AUTO_IDS = {"tavi-auto", "tavi auto", AUTO_ID, "auto", "", *FAST_IDS}


def base_id(model_name: str) -> str:
    return model_name.partition("#")[0].strip().lower().removesuffix(":latest")


def local_model_id(model_name: str) -> str | None:
    """Match whole model IDs and aliases only, never substrings in third-party IDs."""
    return _MODEL_IDS.get(base_id(model_name))


def is_supported_model(model_name: str) -> bool:
    """Restrict only the built-in ID namespace, leaving vendor paths and custom IDs untouched."""
    base = base_id(model_name)
    if "/" in base or not base.startswith(("tavi-", "xallmi-", "xallbi-", "xall-")):
        return True
    return base in _MODEL_IDS or base in AUTO_IDS


def catalog_model_id(model_name: str) -> str | None:
    """Resolve catalog aliases while keeping the separate fast mode intact."""
    base = base_id(model_name)
    if base in {"tavi-auto", "tavi auto", "auto", AUTO_ID}:
        return AUTO_ID
    return _MODEL_IDS.get(base)
