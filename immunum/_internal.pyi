__version__: str

class Error(ValueError):
    """immunum was set up or called wrongly, such as with an unknown chain name."""

    kind: str
    """What went wrong, as a stable code: ``"invalid_chain"``, ``"invalid_scheme"``,
    ``"unsupported_chain"`` or ``"invalid_min_confidence"``."""

class _Annotator:
    def __init__(
        self,
        chains: list[str],
        scheme: str,
        min_confidence: float | None = None,
        method: str = "alignment",
    ) -> None:
        """Create an _Annotator for the given chains and numbering scheme.

        Args:
            chains: Chain types to consider during auto-detection.
                Antibody: ``"H"`` (heavy), ``"K"`` (kappa), ``"L"`` (lambda).
                TCR: ``"A"``, ``"B"``, ``"G"``, ``"D"``.
                Pass multiple to enable auto-detection across them.
            scheme: Numbering scheme. Supported: ``"imgt"``, ``"kabat"``,
                ``"chothia"``, ``"martin"``, ``"aho"``. Only ``"imgt"`` supports
                TCR chains.
            min_confidence: Minimum confidence score (0.0–1.0) below which
                sequences are treated as unrecognized.
            method: Numbering backend: ``"alignment"``, the ``"anarcii_*"`` methods (ANARCII's
            rules after the model) or the ``"burn_*"`` methods (the model as a plain aligner),
            each with antibody, TCR and VNAR variants. ``"anarcii"``/``"anarcii_legacy"``
            alias ``"anarcii_antibody"`` and ``"burn"`` aliases ``"burn_antibody"``.
            ``"nat"`` is the single-pass model, on the CPU like ``"nat:cpu"``; ``"nat:gpu"`` runs it on the GPU.
        """
        ...
    def number(self, sequence: str): ...
    def number_many(self, sequences: list[str]): ...
    def number_domains(self, sequence: str): ...
    def segment(self, sequence: str): ...
    def segment_domains(self, sequence: str): ...

def _regions_for(scheme: str, chain: str) -> dict[str, tuple[int, int]]: ...
def _scheme_supports_chain(scheme: str, chain: str) -> bool: ...
def _run_cli() -> int: ...
