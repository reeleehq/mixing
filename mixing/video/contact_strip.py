"""Contact strip: frames of a clip at a fixed step, each labelled with its time.

The quickest way for a person or an agent to find a window in a video by eye.
The labels are drawn with PIL, so no ffmpeg text filter (``drawtext``, absent
from builds without libfreetype) is needed; frames come from
:func:`mixing.video.thumbnail.grab_frames`.

>>> contact_strip_times(10.0, every_s=2.5)
[0.0, 2.5, 5.0, 7.5]
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Union

from mixing.egress import Output, deliver
from mixing.probe import probe_duration
from mixing.video.shot_boundaries import (
    CONTACT_SHEET_THUMB_WIDTH,
    _clock,
    _label,
)

#: ``label=`` value that writes each tile's time (``m:ss.s``).
LABEL_TIME = "time"
#: Fraction of a step kept clear of the end: a frame at the very last instant
#: is often past the last decodable frame.
END_MARGIN_S = 1e-3

Label = Union[str, None, Callable[[float], str]]


@dataclass(frozen=True)
class ContactStrip:
    """The strip image and the time (s) of each tile, row-major."""

    image: object  # PIL.Image.Image
    times: list[float]
    columns: int

    def time_at(self, row: int, column: int) -> float:
        """The time of the tile at ``(row, column)`` (both from 0)."""
        return self.times[row * self.columns + column]


def contact_strip_times(
    duration: float, *, every_s: float, start: float = 0.0, end: Optional[float] = None
) -> list[float]:
    """The sample times in ``[start, end)``, ``every_s`` apart (``end`` default: ``duration``)."""
    if not every_s > 0:
        raise ValueError(f"every_s must be > 0, got {every_s}")
    stop = min(duration if end is None else end, duration) - END_MARGIN_S
    if start < 0 or start > stop:
        raise ValueError(f"start {start} is outside the clip (0 to {duration})")
    count = math.floor((stop - start) / every_s) + 1
    return [round(start + i * every_s, 6) for i in range(count)]


def contact_strip(
    video,
    *,
    every_s: float,
    start: float = 0.0,
    end: Optional[float] = None,
    columns: Optional[int] = None,
    label: Label = LABEL_TIME,
    thumb_width: int = CONTACT_SHEET_THUMB_WIDTH,
    method: str = "auto",
    output: Output = None,
):
    """One image of ``video``'s frames every ``every_s`` seconds, each labelled.

    Args:
        video: path to a video file.
        every_s: step between frames (s).
        start, end: the window sampled (s); ``end=None`` is the video's end.
        columns: tiles per row; ``None`` makes a roughly square sheet.
        label: ``"time"`` writes each tile's ``m:ss.s``; ``None`` no label;
            a callable ``t -> str`` your own text.
        thumb_width: tile width in pixels.
        method: how frames are read (:func:`mixing.video.thumbnail.grab_frames`).
        output: ``None`` returns a :class:`ContactStrip` (``.image``, ``.times``
            to map a tile back to a time); a path or directory saves a PNG and
            returns the ``Path``; a callable receives the :class:`ContactStrip`.
    """
    from PIL import Image

    from mixing.video.thumbnail import grab_frames

    duration = probe_duration(video)
    if not duration:
        raise ValueError(f"could not read the duration of {video!s}")
    times = contact_strip_times(duration, every_s=every_s, start=start, end=end)
    thumbs = grab_frames(
        video, times, width=thumb_width, method=method, duration_s=duration
    )
    if label is not None:
        text = _clock if label == LABEL_TIME else label
        for thumb, t in zip(thumbs, times):
            _label(thumb, text(t))
    columns = min(columns or math.ceil(math.sqrt(len(thumbs))), len(thumbs))
    cell_w, cell_h = thumbs[0].size
    rows = -(-len(thumbs) // columns)
    sheet = Image.new("RGB", (columns * cell_w, rows * cell_h))
    for i, thumb in enumerate(thumbs):
        sheet.paste(thumb, ((i % columns) * cell_w, (i // columns) * cell_h))
    strip = ContactStrip(sheet, times, columns)

    def write(result: ContactStrip, path: Path):
        result.image.save(path)

    return deliver(
        strip,
        output,
        write=write,
        default_name=f"{Path(str(video)).stem}_contact_strip.png",
    )
