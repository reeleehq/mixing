"""General utilities for mixing video, audio, etc."""

from typing import Literal, Optional
import importlib
import importlib.util
import logging
import os
import shutil

logger = logging.getLogger(__name__)

TimeUnit = Literal["seconds", "frames", "milliseconds"]
AudioTimeUnit = Literal["seconds", "samples", "milliseconds"]


# --- decibels ---------------------------------------------------------------
# Amplitude (a gain, a peak, an RMS) is 20 log10; power (a mean square, an
# energy ratio) is 10 log10. Each call site names which it means, and the
# arithmetic lives here once. Exponentials work on floats and numpy arrays
# alike; the logs import numpy on first call (``mixing.util`` stays pure).


def db_to_gain(db):
    """Amplitude gain of ``db`` decibels: ``10 ** (db / 20)``.

    >>> db_to_gain(-6.0)  # doctest: +ELLIPSIS
    0.501...
    """
    return 10.0 ** (db / 20.0)


def gain_to_db(gain):
    """Decibels of an amplitude ``gain`` (or peak, RMS): ``20 log10(gain)``.

    >>> float(gain_to_db(10.0))
    20.0
    """
    import numpy as np

    return 20.0 * np.log10(gain)


def db_to_power(db):
    """Power ratio of ``db`` decibels: ``10 ** (db / 10)``.

    >>> db_to_power(20.0)
    100.0
    """
    return 10.0 ** (db / 10.0)


def power_to_db(power):
    """Decibels of a power ratio (a mean square, an energy share): ``10 log10``.

    >>> float(power_to_db(100.0))
    20.0
    """
    import numpy as np

    return 10.0 * np.log10(power)


def has_ffmpeg() -> bool:
    """Return True if the ``ffmpeg`` binary is available on ``PATH``.

    Most real video work in ``mixing`` (concatenation, trim/pad, dimension
    normalization, audio replacement) shells out to ffmpeg via moviepy.
    Without it, some operations degrade silently — producing wrong-duration
    or lower-quality output instead of failing. Callers should check this at
    startup and refuse to run rather than emit broken media.

    >>> isinstance(has_ffmpeg(), bool)
    True
    """
    return shutil.which("ffmpeg") is not None


#: Environment variable naming the ffmpeg :func:`ffmpeg_exe` returns, before any lookup.
FFMPEG_ENV_VAR = "MIXING_FFMPEG"


def ffmpeg_exe() -> str:
    """Resolve an ffmpeg executable: ``$MIXING_FFMPEG``, else the one on ``PATH``,
    else the pip-bundled build.

    ``PATH`` comes before the bundled binary so that ffmpeg and ffprobe, which
    :mod:`mixing.probe` pairs, come from one install wherever a system ffmpeg
    exists (the bundled build ships no ffprobe, and builds disagree on codec
    priming and on some containers, #136, #145). The fallback is
    ``imageio-ffmpeg`` (which itself honors ``IMAGEIO_FFMPEG_EXE``), a moviepy
    dependency and so present wherever mixing's video stack is: this is what lets
    subprocess-ffmpeg features work on a machine where only ``pip install`` ran.

    Raises:
        RuntimeError: when no ffmpeg executable can be found, naming both
            remedies (installing a system ffmpeg or ``imageio-ffmpeg``).

    >>> isinstance(ffmpeg_exe(), str)  # doctest: +SKIP
    True
    """
    named = os.environ.get(FFMPEG_ENV_VAR)
    if named:
        return named
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        raise RuntimeError(
            "No ffmpeg executable found. Install a system ffmpeg "
            "(https://ffmpeg.org/) and ensure it is on PATH, or the pip-bundled "
            "binary (`pip install imageio-ffmpeg`)."
        ) from None


#: The distribution whose extras the install hints name.
PACKAGE_NAME = "mixing"

MEDIA_EXTRA = "media"
ML_EXTRA = "ml"
BEATS_EXTRA = "beats"
LOUDNESS_EXTRA = "loudness"
AUDIO_EXTRA = "audio"
WIDGET_EXTRA = "widget"
GEN_EXTRA = "gen"
LLM_EXTRA = "llm"
CLIPBOARD_EXTRA = "clipboard"
SEPARATION_EXTRA = "separation"
DEMUCS_EXTRA = "demucs"
VOXY_EXTRA = "voxy"

# Import names (top-level) that the ``media`` extra provides, per media area.
AUDIO_IMPORT_NAMES = ("numpy", "pydub", "scipy")
VIDEO_IMPORT_NAMES = ("numpy", "moviepy", "cv2", "PIL", "burns", "looks")
MEDIA_IMPORT_NAMES = tuple(dict.fromkeys(AUDIO_IMPORT_NAMES + VIDEO_IMPORT_NAMES))
# ``ml``: pretrained models (the AudioSet tagger behind the "audioset"
# segmentation strategy), imported lazily inside the functions that need them.
ML_IMPORT_NAMES = ("torch", "transformers")
BEATS_IMPORT_NAMES = ("librosa",)
LOUDNESS_IMPORT_NAMES = ("numpy", "scipy")
# ``separation``: the runtime dependencies of the default speech/music separator
# (mixing.audio.separation's MossFormer2-SE-48K adapter): exactly the modules its
# import path into clearvoice 0.1.2 imports, unpinned. clearvoice itself is NOT
# here: its pins (numpy<2, opencv-python, librosa==0.10.2.post1, ...) would
# downgrade numpy and add a second cv2, so it is installed with
# ``pip install --no-deps 'clearvoice==0.1.2'`` and checked by the adapter.
# ``demucs``: the htdemucs strategy ("instrumental beds only").
# Both sit at the end of ``EXTRAS`` so modules they share with earlier extras
# (torch, librosa, soundfile) keep hinting those.
SEPARATION_IMPORT_NAMES = (
    "torch",
    "torchaudio",
    "huggingface_hub",
    "librosa",
    "soundfile",
    "einops",
    "rotary_embedding_torch",
    "yamlargparse",
    "tqdm",
    "torchinfo",
    "joblib",
)
DEMUCS_IMPORT_NAMES = ("demucs",)
# ``voxy``: voxy runs Demucs out of process, in its own environment, so this
# extra brings no torch (the "voxy_htdemucs_ft" separator).
VOXY_IMPORT_NAMES = ("voxy",)

#: The one table of mixing's extras: ``{extra: import names it supplies}``,
#: each declared by the same-named extra in ``pyproject.toml`` (a test holds the
#: two equal). A name may be dotted (``google.genai``: ``google`` is a shared
#: namespace). A module in several extras (numpy) maps to the first, so the
#: broadest install wins; a caller that knows better names its extra
#: (``require_package("scipy.signal", extra=LOUDNESS_EXTRA)``). ``extra_for`` /
#: ``install_hint`` are public so a caller can map a missing module
#: (``ImportError.name``) to its install line.
EXTRAS: dict[str, tuple[str, ...]] = {
    MEDIA_EXTRA: MEDIA_IMPORT_NAMES,
    ML_EXTRA: ML_IMPORT_NAMES,
    BEATS_EXTRA: BEATS_IMPORT_NAMES,
    LOUDNESS_EXTRA: LOUDNESS_IMPORT_NAMES,
    WIDGET_EXTRA: ("ipywidgets", "soundfile", "IPython"),
    GEN_EXTRA: ("google.genai",),
    LLM_EXTRA: ("aix",),
    CLIPBOARD_EXTRA: ("pyclip",),
    SEPARATION_EXTRA: SEPARATION_IMPORT_NAMES,
    DEMUCS_EXTRA: DEMUCS_IMPORT_NAMES,
    VOXY_EXTRA: VOXY_IMPORT_NAMES,
    # an alias (media + soundfile), last so that no module's hint names it
    AUDIO_EXTRA: (*MEDIA_IMPORT_NAMES, "soundfile"),
}


def install_hint(extra: str) -> str:
    """The pip line that installs ``extra``.

    >>> install_hint("media")
    "pip install 'mixing[media]'"
    """
    if extra not in EXTRAS:
        raise ValueError(f"unknown extra {extra!r}; one of {sorted(EXTRAS)}")
    return f"pip install '{PACKAGE_NAME}[{extra}]'"


def _supplies(name: str, module: str) -> bool:
    """True if import name ``name`` is ``module`` or one of its parent packages."""
    return module == name or module.startswith(name + ".")


def extra_for(module: str) -> Optional[str]:
    """The extra that supplies ``module`` (or a parent package of it), or ``None``.

    >>> extra_for("scipy.signal"), extra_for("librosa"), extra_for("google.genai.types")
    ('media', 'beats', 'gen')
    >>> extra_for("requests"), extra_for("google.protobuf")
    (None, None)
    """
    return next(
        (
            extra
            for extra, names in EXTRAS.items()
            if any(_supplies(name, module) for name in names)
        ),
        None,
    )


MEDIA_INSTALL_HINT = install_hint(MEDIA_EXTRA)
ML_INSTALL_HINT = install_hint(ML_EXTRA)
BEATS_INSTALL_HINT = install_hint(BEATS_EXTRA)


def _is_importable(name: str) -> bool:
    """True if module ``name`` can be found, without importing it (a dotted
    name's parent packages are imported, as ``find_spec`` must)."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def require_extra(
    feature: str, extra: str, *, modules: Optional[tuple[str, ...]] = None
) -> None:
    """Raise an informative ``ImportError`` if ``extra`` is not installed.

    Checks ``modules`` (default: every module the extra supplies) without
    importing them; the error names the extra's install line, and its
    ``name`` is the first missing module.

    >>> require_extra("demo", "ml", modules=("math",))
    >>> require_extra("demo", "ml", modules=("no_such_module_xyz",))
    Traceback (most recent call last):
      ...
    ImportError: demo requires the 'ml' extra ...
    """
    hint = install_hint(extra)
    modules = EXTRAS[extra] if modules is None else modules
    missing = [name for name in modules if not _is_importable(name)]
    if missing:
        raise ImportError(
            f"{feature} requires the {extra!r} extra "
            f"(missing: {', '.join(missing)}). Install it with {hint}.",
            name=missing[0],
        )


def require_media_extra(feature: str, *, modules: tuple[str, ...] = MEDIA_IMPORT_NAMES):
    """:func:`require_extra` for ``media``: the moviepy / opencv / scipy / pydub
    backends that the base ``pip install mixing`` (pure modules only) lacks.

    >>> require_media_extra("demo", modules=("no_such_module_xyz",))
    Traceback (most recent call last):
      ...
    ImportError: demo requires the 'media' extra ...
    """
    require_extra(feature, MEDIA_EXTRA, modules=modules)


def require_ml_extra(feature: str, *, modules: tuple[str, ...] = ML_IMPORT_NAMES):
    """:func:`require_extra` for ``ml`` (``torch`` / ``transformers``)."""
    require_extra(feature, ML_EXTRA, modules=modules)


def require_package(package_name: str, *, extra: Optional[str] = None):
    """
    Import a package, raising an informative error if not installed.

    The hint names ``extra`` when given (the extra the caller belongs to: in
    ``mixing.loudness``, scipy comes from ``loudness``, not ``media``), else the
    extra ``EXTRAS`` maps ``package_name`` to, else the package's own pip line.
    The error is a ``ModuleNotFoundError`` whose ``name`` is ``package_name``,
    so a caller can map it to its own install hint. An installed package whose
    own imports fail re-raises that error unchanged, rather than claiming the
    package is missing: that absent-vs-broken rule is the fleet's shared one,
    ``i2.optional.optional_import`` (imported here, on first call, so that
    ``import mixing`` does not pay for ``i2``).

    >>> math = require_package('math')  # doctest: +SKIP
    >>> math.pi  # doctest: +SKIP
    3.141592653589793
    """
    from i2.optional import optional_import

    if extra is not None:
        install_hint(extra)  # an unknown extra is the caller's bug: fail now
    return optional_import(
        package_name, package=PACKAGE_NAME, extra=extra or extra_for(package_name)
    )


def require_llm_chat(feature: str, *, alternative: str):
    """``aix.chat``, the LLM call behind ``feature``, or an ``ImportError`` naming
    the ``llm`` extra and the ``alternative`` that needs no LLM.

    >>> require_llm_chat("demo", alternative="segment_fn")  # doctest: +SKIP
    """
    try:
        return require_package("aix", extra=LLM_EXTRA).chat
    except ImportError as e:
        raise ImportError(
            f"{feature} needs an LLM. {e} Or pass your own {alternative}.",
            name=e.name,
        ) from e


def to_seconds(value: float, *, unit: TimeUnit | AudioTimeUnit, rate: float) -> float:
    """
    Convert time value to seconds based on unit.

    Args:
        value: Time value to convert
        unit: Unit of the value ('seconds', 'frames', 'milliseconds', 'samples')
        rate: Frame rate (fps) for 'frames' or sample rate (Hz) for 'samples'

    Returns:
        Time in seconds

    Examples:
        >>> to_seconds(10, unit="seconds", rate=24)  # doctest: +SKIP
        10.0
        >>> to_seconds(240, unit="frames", rate=24)  # doctest: +SKIP
        10.0
        >>> to_seconds(10000, unit="milliseconds", rate=24)  # doctest: +SKIP
        10.0
    """
    if unit == "seconds":
        return value
    elif unit in ("frames", "samples"):
        return value / rate
    elif unit == "milliseconds":
        return value / 1000.0
    else:
        raise ValueError(f"Invalid time unit: {unit}")


def get_path_from_clipboard() -> str:
    """
    Get file path from clipboard and validate it.

    Intelligently extracts file paths from various clipboard contents including:
    - Direct file paths
    - File paths within error messages or tracebacks
    - Quoted paths
    """
    import os
    import re

    logger.info("Getting file path from clipboard...")
    clipboard_content = require_package("pyclip").paste()

    # Validate it's text, not binary data
    if isinstance(clipboard_content, bytes):
        try:
            file_path = clipboard_content.decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError(
                "Clipboard contains binary data that cannot be decoded as text. "
                "Expected a file path string."
            )
    elif isinstance(clipboard_content, str):
        file_path = clipboard_content
    else:
        raise ValueError(
            f"Clipboard content is not a valid string or bytes. "
            f"Got {type(clipboard_content).__name__}"
        )

    # Clean up the path
    file_path = os.path.expanduser(file_path.strip())

    # Try the path as-is first
    if os.path.isfile(file_path):
        logger.info("... File path: %s", file_path)
        return file_path

    # If that didn't work, try to extract paths from the text
    # Look for quoted paths or paths in error messages
    patterns = [
        r"'([^']+\.(?:mp4|mov|avi|mkv|m4v|webm|flv|wmv|mpg|mpeg))'",  # Single quoted paths
        r'"([^"]+\.(?:mp4|mov|avi|mkv|m4v|webm|flv|wmv|mpg|mpeg))"',  # Double quoted paths
        r"([/~][^\s'\"]+\.(?:mp4|mov|avi|mkv|m4v|webm|flv|wmv|mpg|mpeg))",  # Unquoted absolute paths
    ]

    for pattern in patterns:
        matches = re.findall(pattern, file_path, re.IGNORECASE)
        for match in matches:
            candidate = os.path.expanduser(match.strip())
            if os.path.isfile(candidate):
                logger.info(
                    "... Extracted file path from clipboard text: %s", candidate
                )
                return candidate

    # If still not found, give helpful error
    # Truncate long strings to avoid printing huge binary garbage
    display_content = file_path if len(file_path) < 100 else file_path[:100] + "..."
    raise ValueError(
        f"Clipboard content is not a valid (existing) file path: {display_content}\n"
        f"Tip: Copy the file path directly, not an error message containing it."
    )


def copy_to_clipboard(data: bytes | str) -> None:
    """
    Copy data to system clipboard.

    Args:
        data: Bytes (for binary data like images) or string to copy
    """
    pyclip = require_package("pyclip")
    pyclip.copy(data)
