"""
Video cropping via slicing interface.

Provides a lazy view into video segments without copying the underlying file.

This module provides:
- `Video`: A sliceable video interface using `video[start:end]` or `video[idx]` notation
- `crop_video()`: Convenience function for direct cropping operations
- Flexible time units: seconds, frames, or milliseconds
- Integration with moviepy and cv2 for further processing
- Frame extraction via integer indexing

Examples:
    >>> video = Video("my_video.mp4")  # doctest: +SKIP
    >>> segment = video[10:20]  # Lazy view, no copying  # doctest: +SKIP
    >>> segment.save("clip.mp4")  # Only then does it process  # doctest: +SKIP

    >>> # Extract single frame
    >>> frame = video[100]  # Returns numpy array (frame 100)  # doctest: +SKIP
    >>> # Or as a video segment
    >>> frame_video = video[10.5:10.5]  # Single frame at 10.5s  # doctest: +SKIP

    >>> # Use frame numbers instead
    >>> video = Video("movie.mp4", time_unit="frames")  # doctest: +SKIP
    >>> segment = video[100:500]  # Use frame numbers  # doctest: +SKIP

    >>> # Get a clip for further processing
    >>> with video[5:15].to_clip() as clip:  # doctest: +SKIP
    ...     reversed = clip.fx(mp.vfx.time_mirror)  # doctest: +SKIP
    ...     reversed.write_videofile("output.mp4")  # doctest: +SKIP

Design principles:
- Lazy evaluation: Slicing creates views, not copies
- Facade pattern: Clean interface over moviepy/cv2 complexity
- Standard library interfaces: Uses Python's slice notation
- Dependency injection: Configurable time units and codecs
- Open-closed: Extensible via keyword arguments
- Single source of truth: One class handles both time ranges and frames
"""

from typing import Optional, TYPE_CHECKING, Union
from pathlib import Path
from collections.abc import Callable, Iterator, Mapping, Sequence
import io
import logging
import math
import os
import tempfile
import numpy as np
import cv2
import moviepy as mp

from ..util import require_package, TimeUnit, to_seconds
from ..egress import Output, write_egress, is_path_output
from ._helpers import (
    _auto_video_path,
    _auto_frame_path,
    _is_video_file,
    _set_default_codecs,
    _validated_crop_box,
)

logger = logging.getLogger(__name__)


if TYPE_CHECKING:  # `mixing.audio` (pydub) is imported lazily, inside functions
    from ..audio import Audio


def _to_seconds(value: float, *, unit: TimeUnit, fps: float) -> float:
    """Convert time value to seconds based on unit (wraps util.to_seconds with fps as rate)."""
    return to_seconds(value, unit=unit, rate=fps)


def _get_video_path_from_clipboard() -> str:
    """Get video file path from clipboard and validate it."""
    from ..util import get_path_from_clipboard

    return get_path_from_clipboard()


def _copy_frame_to_clipboard(frame: np.ndarray) -> None:
    """
    Copy a cv2 frame (numpy array) to system clipboard as pasteable image.

    Requires: pillow, pyclip
    """
    from ..util import copy_to_clipboard

    PIL_Image = require_package("PIL.Image")

    # Convert BGR (OpenCV) to RGB (PIL)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = PIL_Image.fromarray(rgb_frame)

    # Convert PIL Image to bytes for clipboard
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    image_bytes = buffer.getvalue()

    copy_to_clipboard(image_bytes)


class VideoFrames(Mapping[int, np.ndarray]):
    """
    Mapping interface to access video frames by index.

    Provides dictionary-like access to video frames with support for negative
    indexing and slicing. Frames are returned as numpy arrays (BGR format).

    Args:
        video_src: Path to the video file
        start_frame: Starting frame index (for segments)
        end_frame: Ending frame index (for segments)

    Examples:
        >>> vf = VideoFrames("test_video.mp4")  # doctest: +SKIP
        >>> frame = vf[0]  # Get first frame  # doctest: +SKIP
        >>> last_frame = vf[-1]  # Get last frame  # doctest: +SKIP
        >>> frames = list(vf[10:20])  # Get frames 10-19  # doctest: +SKIP
    """

    def __init__(
        self, video_src: str, start_frame: int = 0, end_frame: int | None = None
    ):
        self.video_src = video_src
        self._cap = cv2.VideoCapture(video_src)
        if not self._cap.isOpened():
            raise ValueError(f"Cannot open video file: {video_src}")
        total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._cap.release()

        self.start_frame = start_frame
        self.end_frame = end_frame if end_frame is not None else total_frames
        self._frame_count = self.end_frame - self.start_frame

    def __len__(self) -> int:
        """Return number of frames in this view."""
        return self._frame_count

    def __iter__(self) -> Iterator[int]:
        """Iterate over frame indices in this view."""
        return iter(range(self.start_frame, self.end_frame))

    def _normalize_index(self, idx: int) -> int:
        """Convert negative indices to positive, relative to this view."""
        if idx < 0:
            idx = self._frame_count + idx
        if idx < 0 or idx >= self._frame_count:
            raise IndexError(f"Frame index {idx} out of range [0, {self._frame_count})")
        return self.start_frame + idx

    def _read_frame_at_index(self, idx: int) -> np.ndarray:
        """Read a single frame at the given absolute index."""
        cap = cv2.VideoCapture(self.video_src)
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                raise ValueError(f"Failed to read frame at index {idx}")
            return frame
        finally:
            cap.release()

    def _iterate_frames(
        self, start: int, stop: int, step: int = 1
    ) -> Iterator[np.ndarray]:
        """Iterate over frames in the given range."""
        # Normalize indices relative to this view
        if start < 0:
            start = max(0, self._frame_count + start)
        if stop < 0:
            stop = max(0, self._frame_count + stop)

        start = max(0, min(start, self._frame_count))
        stop = max(0, min(stop, self._frame_count))

        # Convert to absolute frame indices
        abs_start = self.start_frame + start
        abs_stop = self.start_frame + stop

        if step == 1:
            # Efficient sequential reading
            cap = cv2.VideoCapture(self.video_src)
            try:
                cap.set(cv2.CAP_PROP_POS_FRAMES, abs_start)
                for _ in range(abs_start, abs_stop):
                    ret, frame = cap.read()
                    if not ret:
                        break
                    yield frame
            finally:
                cap.release()
        else:
            # Random access for non-sequential steps
            for idx in range(abs_start, abs_stop, step):
                yield self._read_frame_at_index(idx)

    def __getitem__(self, key: int | slice) -> np.ndarray | Iterator[np.ndarray]:
        """
        Get frame(s) by index or slice.

        Args:
            key: Integer index or slice object (relative to this view)

        Returns:
            Single frame (np.ndarray) for integer index,
            or iterator of frames for slice
        """
        if isinstance(key, slice):
            start, stop, step = key.indices(self._frame_count)
            return self._iterate_frames(start, stop, step or 1)
        elif isinstance(key, int):
            abs_idx = self._normalize_index(key)
            return self._read_frame_at_index(abs_idx)
        else:
            raise TypeError(
                f"Indices must be integers or slices, not {type(key).__name__}"
            )


class Video:
    """
    Sliceable interface for videos supporting both time ranges and frame extraction.

    Provides lazy views into video segments using slice notation, and direct frame
    access using integer indexing. Slicing returns new Video instances
    (not copies), enabling chained operations.

    Args:
        video_src: Path to source video file
        time_unit: Unit for slice indices ('seconds', 'frames', 'milliseconds')
        start_time: Start time in seconds (for creating sub-views)
        end_time: End time in seconds (for creating sub-views)

    Examples:
        >>> video = Video("movie.mp4")  # doctest: +SKIP
        >>>
        >>> # Get segment from 10s to 20s (returns Video)
        >>> segment = video[10:20]  # doctest: +SKIP
        >>> segment.save("clip.mp4")  # doctest: +SKIP
        >>>
        >>> # Extract single frame (returns numpy array)
        >>> frame = video[100]  # Frame at 100 seconds  # doctest: +SKIP
        >>>
        >>> # Use frame numbers as unit
        >>> video_frames = Video("movie.mp4", time_unit="frames")  # doctest: +SKIP
        >>> segment = video_frames[100:500]  # Frames 100-500  # doctest: +SKIP
        >>> single_frame = video_frames[250]  # Single frame  # doctest: +SKIP
        >>>
        >>> # Get last 30 seconds
        >>> ending = video[-30:]  # doctest: +SKIP
        >>>
        >>> # Chain operations with moviepy
        >>> with video[5:15].to_clip() as clip:  # doctest: +SKIP
        ...     reversed_clip = clip.fx(mp.vfx.time_mirror)  # doctest: +SKIP
        ...     reversed_clip.write_videofile("reversed.mp4")  # doctest: +SKIP
    """

    def __init__(
        self,
        video_src: str,
        *,
        time_unit: TimeUnit = "seconds",
        start_time: float | None = None,
        end_time: float | None = None,
    ):
        self.video_src = str(video_src)
        self.time_unit = time_unit
        self._start_time = start_time  # None means start of video
        self._end_time = end_time  # None means end of video
        self._duration = None
        self._fps = None
        self._frame_count = None

    @property
    def start_time(self) -> float:
        """Start time in seconds (0.0 if not set)."""
        return self._start_time if self._start_time is not None else 0.0

    @property
    def end_time(self) -> float:
        """End time in seconds (video duration if not set)."""
        return self._end_time if self._end_time is not None else self.full_duration

    @property
    def full_duration(self) -> float:
        """Duration of the source video in seconds."""
        if self._duration is None:
            with mp.VideoFileClip(self.video_src) as clip:
                self._duration = clip.duration
        return self._duration

    @property
    def duration(self) -> float:
        """Duration of this video/segment in seconds."""
        return self.end_time - self.start_time

    @property
    def fps(self) -> float:
        """Frames per second of video."""
        if self._fps is None:
            with mp.VideoFileClip(self.video_src) as clip:
                self._fps = clip.fps
        return self._fps

    @property
    def frame_count(self) -> int:
        """Total number of frames in source video."""
        if self._frame_count is None:
            cap = cv2.VideoCapture(self.video_src)
            self._frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
        return self._frame_count

    def _find_last_readable_frame(self) -> int:
        """Find the last actually readable frame index (some videos have corrupted end frames)."""
        cap = cv2.VideoCapture(self.video_src)
        try:
            reported_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            # Binary search for last readable frame
            left, right = 0, reported_count - 1
            last_readable = 0

            while left <= right:
                mid = (left + right) // 2
                cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
                ret, _ = cap.read()

                if ret:
                    last_readable = mid
                    left = mid + 1
                else:
                    right = mid - 1

            return last_readable
        finally:
            cap.release()

    def _resolve_time(self, idx: int | float | None, *, is_start: bool) -> float:
        """
        Convert index to absolute time in seconds, handling negative indices.

        Centralizes time/index resolution logic used throughout the class.

        Args:
            idx: Time/frame index (can be negative for end-relative)
            is_start: True if this is a start index, False for end

        Returns:
            Absolute time in seconds, clamped to segment bounds
        """
        if idx is None:
            return self.start_time if is_start else self.end_time

        # Convert to seconds based on time_unit
        idx_seconds = _to_seconds(idx, unit=self.time_unit, fps=self.fps)

        # Handle negative indices (from end of this segment)
        if idx_seconds < 0:
            idx_seconds = self.end_time + idx_seconds
        else:
            # Positive indices are relative to segment start
            idx_seconds = self.start_time + idx_seconds

        # Clamp to segment's valid range
        return max(self.start_time, min(idx_seconds, self.end_time))

    def _get_frame_at_time(self, time_seconds: float) -> np.ndarray:
        """Extract a single frame at the given time in seconds."""
        # Convert time to absolute frame index
        frame_idx = int(time_seconds * self.fps)
        frame_idx = max(0, min(frame_idx, self.frame_count - 1))

        cap = cv2.VideoCapture(self.video_src)
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()

            # Handle corrupted/unreadable frames at end of video
            if not ret:
                # Find last readable frame
                last_readable = self._find_last_readable_frame()

                if frame_idx > last_readable:
                    # Requested frame is beyond readable range, use last readable
                    cap.set(cv2.CAP_PROP_POS_FRAMES, last_readable)
                    ret, frame = cap.read()
                    if ret:
                        return frame

                # Still failed - raise error
                raise ValueError(
                    f"Failed to read frame at time {time_seconds}s (frame {frame_idx}). "
                    f"Last readable frame: {last_readable}"
                )

            return frame
        finally:
            cap.release()

    def __getitem__(self, key: int | float | slice) -> Union["Video", np.ndarray]:
        """
        Get a video segment or single frame using slice/index notation.

        Args:
            key: Integer/float index for single frame, or slice for time range

        Returns:
            Video for slice, numpy array (frame) for integer/float

        Examples:
            >>> video = Video("test.mp4")  # doctest: +SKIP
            >>> segment = video[10:20]  # 10s to 20s (Video)  # doctest: +SKIP
            >>> frame = video[15]  # Frame at 15 seconds (np.ndarray)  # doctest: +SKIP
            >>> ending = video[-30:]  # Last 30 seconds  # doctest: +SKIP
        """
        if isinstance(key, slice):
            if key.step is not None:
                raise ValueError("Step is not supported for video cropping")

            start = self._resolve_time(key.start, is_start=True)
            end = self._resolve_time(key.stop, is_start=False)

            if start >= end:
                raise ValueError(
                    f"Invalid time range: start ({start}s) must be before end ({end}s)"
                )

            # Return new Video instance
            return Video(
                self.video_src,
                time_unit=self.time_unit,
                start_time=start,
                end_time=end,
            )

        elif isinstance(key, (int, float)):
            # Single frame extraction
            # Convert index to absolute time
            idx_seconds = _to_seconds(key, unit=self.time_unit, fps=self.fps)

            # Handle negative indices
            if idx_seconds < 0:
                time_seconds = self.end_time + idx_seconds
            else:
                time_seconds = self.start_time + idx_seconds

            # Clamp to valid range
            time_seconds = max(self.start_time, min(time_seconds, self.end_time))

            return self._get_frame_at_time(time_seconds)

        else:
            raise TypeError(
                f"Video indexing requires int/float or slice, got {type(key).__name__}"
            )

    def save(
        self,
        output: Output = None,
        *,
        codec: str = "libx264",
        audio_codec: str = "aac",
        crop_box: tuple[int, int, int, int] | None = None,
        **write_kwargs,
    ) -> Path:
        """
        Save this video/segment to a new video file.

        Args:
            output: Where to put the result — None (save beside the input with
                an auto-derived name), a file path, a directory (auto-named), or
                a callable sink. See mixing.egress.
            codec: Video codec to use
            audio_codec: Audio codec to use
            crop_box: Optional spatial crop as ``(x, y, w, h)`` pixels from the
                top-left, applied in the same encode pass as the temporal
                slice. Width/height are floored to even values (libx264
                rejects odd dimensions); an out-of-bounds box raises
                ``ValueError``.
            **write_kwargs: Additional arguments for write_videofile

        Returns:
            Path to saved file
        """
        suffix = f"{int(self.start_time)}_{int(self.end_time)}"
        if crop_box is not None:
            suffix += "_crop"
        default_path = _auto_video_path(self.video_src, suffix)

        def _write(path: Path) -> None:
            with mp.VideoFileClip(self.video_src) as clip:
                subclip = clip.subclipped(self.start_time, self.end_time)
                if crop_box is not None:
                    x, y, w, h = _validated_crop_box(crop_box, clip.size)
                    subclip = subclip.cropped(x1=x, y1=y, x2=x + w, y2=y + h)
                subclip.write_videofile(
                    str(path), codec=codec, audio_codec=audio_codec, **write_kwargs
                )

        return write_egress(output, default_path=default_path, write=_write)

    def save_frame(
        self,
        time_or_frame: float | None = None,
        output: Output | bool = None,
        *,
        image_format: str = "png",
        copy_to_clipboard: bool = False,
    ) -> Path | None:
        """
        Save a single frame as an image and/or copy to clipboard.

        Args:
            time_or_frame: Time/frame index (None = start of segment)
            output: Where to put the frame — None (save beside the input with an
                auto-derived name), a file path, a directory (auto-named), or a
                callable sink. ``False`` means "don't save to file" (clipboard
                only). See mixing.egress.
            image_format: Image format (png, jpg, etc.)
            copy_to_clipboard: If True, copy image to system clipboard

        Returns:
            Path to saved image, or None if only copied to clipboard

        Examples:
            >>> video = Video("movie.mp4")  # doctest: +SKIP
            >>> video.save_frame(10.5)  # Save frame at 10.5s  # doctest: +SKIP
            >>> video.save_frame(10.5, copy_to_clipboard=True)  # Save and copy  # doctest: +SKIP
            >>> video.save_frame(10.5, output=False, copy_to_clipboard=True)  # Clipboard only  # doctest: +SKIP
        """
        if output is False and not copy_to_clipboard:
            raise ValueError(
                "Must specify at least one output: set output or copy_to_clipboard=True"
            )

        if time_or_frame is None:
            time_or_frame = self.start_time

        # Get the frame
        frame = self._get_frame_at_time(time_or_frame)

        # Copy to clipboard if requested
        if copy_to_clipboard:
            logger.info("Copying image to clipboard...")
            _copy_frame_to_clipboard(frame)

        # Save to file if requested
        if output is not False:
            frame_idx = int(time_or_frame * self.fps)
            default_path = _auto_frame_path(
                self.video_src, frame_idx, image_format=image_format
            )

            # An explicit file path without a suffix gets the image_format ext.
            if is_path_output(output) and not Path(output).suffix:
                output = str(Path(output).with_suffix(f".{image_format}"))

            def _write(path: Path) -> None:
                cv2.imwrite(str(path), frame)
                logger.info("Saved frame to: %s", path)

            return write_egress(output, default_path=default_path, write=_write)

        return None

    def to_clip(self) -> mp.VideoFileClip:
        """
        Get a moviepy VideoFileClip for this segment.

        Note: Caller is responsible for closing the clip.
        """
        clip = mp.VideoFileClip(self.video_src)
        return clip.subclipped(self.start_time, self.end_time)

    def __repr__(self) -> str:
        if self._start_time is not None or self._end_time is not None:
            return (
                f"Video('{self.video_src}', "
                f"time_unit='{self.time_unit}', "
                f"start={self.start_time:.2f}s, "
                f"end={self.end_time:.2f}s, "
                f"duration={self.duration:.2f}s)"
            )
        else:
            return (
                f"Video('{self.video_src}', "
                f"time_unit='{self.time_unit}', "
                f"duration={self.full_duration:.2f}s)"
            )

    @property
    def frames(self) -> "VideoFrames":
        """Get frame-by-frame Mapping interface for this video/segment."""
        return VideoFrames(
            self.video_src,
            start_frame=int(self.start_time * self.fps),
            end_frame=int(self.end_time * self.fps),
        )

    def close(self) -> None:
        """Release any backend handles (moviepy clip / cv2 capture) held.

        ``Video`` is path-backed: most operations open a moviepy clip or cv2
        capture inside a ``with`` / ``try-finally`` block and release it
        immediately. ``close`` defensively releases any handle that *was*
        cached on the instance (``_clip`` / ``_cap``), so it is safe to call
        even when nothing is open, and future-proof if a handle is ever cached.
        """
        clip = getattr(self, "_clip", None)
        if clip is not None:
            try:
                clip.close()
            except Exception:
                pass  # best-effort cleanup
            self._clip = None
        cap = getattr(self, "_cap", None)
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass  # best-effort cleanup
            self._cap = None

    def __enter__(self) -> "Video":
        """Support ``with Video(path) as v: ...`` — returns ``self``."""
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """Release backend handles on context exit (see :meth:`close`)."""
        self.close()


def crop_video(
    video_src: str,
    start: float | int | None = None,
    end: float | int | None = None,
    *,
    time_unit: TimeUnit = "seconds",
    crop_box: tuple[int, int, int, int] | None = None,
    output: Output = None,
    **save_kwargs,
) -> Path:
    """
    Convenience function to crop and save a video segment or frame.

    Args:
        video_src: Path to source video
        start: Start time/frame (None = beginning)
        end: End time/frame (None = end of video)
        time_unit: Unit for start/end values
        crop_box: Optional spatial crop as ``(x, y, w, h)`` pixels from the
            top-left, applied in the same encode pass as the temporal slice
            (see :meth:`Video.save`). Not supported for single-frame
            extraction (``start == end``).
        output: Where to put the result — None (save beside the input), a file
            path, a directory (auto-named), or a callable sink. See mixing.egress.
        **save_kwargs: Additional arguments for save operation

    Returns:
        Path to saved cropped video

    Examples:
        >>> crop_video("video.mp4", 10, 30)  # Crop 10s-30s  # doctest: +SKIP
        >>> crop_video("video.mp4", 100, 500, time_unit="frames")  # doctest: +SKIP
        >>> crop_video("video.mp4", 10, 10)  # Single frame at 10s  # doctest: +SKIP
        >>> crop_video("video.mp4", 10, 15, crop_box=(549, 102, 309, 386))  # doctest: +SKIP
    """
    video = Video(video_src, time_unit=time_unit)

    # Handle single frame case
    if start is not None and end is not None and start == end:
        if crop_box is not None:
            raise ValueError(
                "crop_box is not supported for single-frame extraction "
                "(start == end); use save_frame and crop the image instead"
            )
        frame_kwargs = {"image_format", "copy_to_clipboard"}
        segment_only = sorted(set(save_kwargs) - frame_kwargs)
        if segment_only:
            raise ValueError(
                f"{segment_only} apply to segment export; the single-frame "
                f"path (start == end) takes only {sorted(frame_kwargs)}"
            )
        # Extract single frame
        return video.save_frame(time_or_frame=start, output=output, **save_kwargs)

    # Handle segment case
    segment = video[start:end]
    return segment.save(output, crop_box=crop_box, **save_kwargs)


def save_frame(
    video_src: str | None = None,
    time_or_frame: int | float = 0,
    *,
    time_unit: TimeUnit | None = None,
    output: str | bool | None = None,
    image_format: str = "png",
    copy_to_clipboard: bool = False,
) -> Path | None:
    """
    Extract and save a frame from a video file.

    Args:
        video_src: Path to the video file. If None, gets from clipboard.
        time_or_frame: Time/frame index of the frame to extract (default: 0)
        time_unit: Unit for time_or_frame ('seconds', 'frames', 'milliseconds').
            If None, defaults to 'seconds', unless time_or_frame is a negative integer,
            in which case it defaults to 'frames'.
        output: Where to put the frame — None (save beside the input with an
            auto-derived name), a file path, a directory (auto-named), or a
            callable sink. See mixing.egress. Two extra string shorthands are
            honored: ``""`` (same as None), a value starting with ``"."`` (used
            as the image extension), and ``"/TMP"`` (save to the temp dir).
            ``False`` means "don't save to file" (requires copy_to_clipboard).
        image_format: Default image format if not specified in output
        copy_to_clipboard: If True, copy image to system clipboard

    Returns:
        Path to the saved image file, or None if only copied to clipboard

    Examples:
        >>> save_frame("video.mp4")  # Saves frame 0  # doctest: +SKIP
        >>> save_frame("video.mp4", 10)  # Saves frame at 10s  # doctest: +SKIP
        >>> save_frame("video.mp4", -1)  # Saves last frame (frame-based)  # doctest: +SKIP
        >>> save_frame("video.mp4", 100, time_unit="frames")  # Frame 100  # doctest: +SKIP
        >>> save_frame("video.mp4", 5, output=".jpg")  # doctest: +SKIP
        >>> save_frame("video.mp4", 5, output="/TMP")  # doctest: +SKIP
        >>> save_frame(time_or_frame=3, copy_to_clipboard=True)  # From clipboard  # doctest: +SKIP
        >>> save_frame(time_or_frame=3, output=False, copy_to_clipboard=True)  # Clipboard only  # doctest: +SKIP
    """
    if output is False and not copy_to_clipboard:
        raise ValueError(
            "Must specify at least one output: set output or copy_to_clipboard=True"
        )

    if video_src is None:
        video_src = _get_video_path_from_clipboard()

    # Smart defaulting for time_unit
    if time_unit is None:
        if isinstance(time_or_frame, int) and time_or_frame < 0:
            time_unit = "frames"
        else:
            time_unit = "seconds"

    video = Video(video_src, time_unit=time_unit)

    # Resolve time using the Video's _resolve_time method
    time_seconds = video._resolve_time(time_or_frame, is_start=True)

    # Determine output path based on the output parameter
    output_path = None
    if output is False:
        output_path = False
    elif output is None or output == "":
        # Auto-generate: video_dir/video_name_frameIdx.ext
        output_path = None  # Let Video.save_frame auto-generate
    elif output == "/TMP":
        # Save to temporary directory
        temp_dir = tempfile.gettempdir()
        video_name = Path(video_src).stem
        frame_idx_int = int(time_seconds * video.fps)
        output_path = (
            Path(temp_dir) / f"{video_name}_{frame_idx_int:06d}.{image_format}"
        )
    elif isinstance(output, str) and output.startswith("."):
        # Extension provided: use it as format
        image_format = output[1:]
        output_path = None  # Let Video.save_frame auto-generate with new format
    else:
        # Full path provided
        output_path = output

    return video.save_frame(
        time_or_frame=time_seconds,
        output=output_path,
        image_format=image_format,
        copy_to_clipboard=copy_to_clipboard,
    )


def loop_video(
    video_src: str,
    n_loops: int = 2,
    *,
    output: Output = None,
    **save_kwargs,
) -> Path:
    """
    Create a video by looping/repeating another video.

    Args:
        video_src: Path to source video
        n_loops: Number of times to repeat the video
        output: Where to put the result — None (save beside the input), a file
            path, a directory (auto-named), or a callable sink. See mixing.egress.
        **save_kwargs: Additional arguments for video export

    Returns:
        Path to saved looped video

    Examples:
        >>> loop_video("intro.mp4", 3)  # Repeat 3 times  # doctest: +SKIP
        >>> loop_video("short_clip.mp4", 5, output="extended.mp4")  # doctest: +SKIP
    """
    if n_loops < 1:
        raise ValueError(f"n_loops must be at least 1, got {n_loops}")

    default_path = _auto_video_path(video_src, f"loop{n_loops}")

    # Set default codecs
    _set_default_codecs(save_kwargs)

    def _write(output_path: Path) -> None:
        # Load video clip
        with mp.VideoFileClip(video_src) as clip:
            # Create list of clips to concatenate
            clips = [clip] * n_loops

            # Concatenate
            looped = mp.concatenate_videoclips(clips)

            # Write output
            looped.write_videofile(str(output_path), **save_kwargs)

            # Clean up
            looped.close()

        logger.info("Saved looped video to: %s", output_path)

    return write_egress(output, default_path=default_path, write=_write)


MIN_TEMPO, MAX_TEMPO = 1 / 16, 16.0
"""Bounds of ``replace_audio``'s ``tempo``: a longer ``atempo`` chain only exhausts memory."""


def replace_audio(
    video_src: str,
    audio_src: str,
    *,
    mix_ratio: float = 1.0,
    output: Output = None,
    match_duration: bool = True,
    audio_start: float = 0.0,
    tempo: float = 1.0,
    fade_out: float = 0.0,
    copy_video: Optional[bool] = None,
    **save_kwargs,
) -> Path:
    """
    Replace or mix audio in a video with new audio.

    Args:
        video_src: Path to source video
        audio_src: Path to audio file to add/mix
        mix_ratio: Audio mixing ratio (0.0 = keep only original, 1.0 = replace completely,
                   0.5 = mix both equally). Values between 0 and 1 blend the audio tracks.
        output: Where to put the result — None (save beside the input), a file
            path, a directory (auto-named), or a callable sink. See mixing.egress.
        match_duration: If True, adjust audio duration to match video. Audio shorter
            than the video loops; longer audio is cut at the video's end. A looped track
            restarts at ``audio_start``, not at 0.
        audio_start: Seconds into the new audio where it starts playing (default 0).
        tempo: Speed factor of the new audio, pitch kept (``atempo``; 1.25 is 25% faster).
        fade_out: Seconds of fade-out ending at the video's end (default none).
        copy_video: ``True`` copies the video stream untouched (``-c:v copy``, no
            re-encode); ``False`` re-encodes through moviepy; ``None`` (default) copies
            when only the sound changes: a full replacement (``mix_ratio=1.0``) with no
            ``save_kwargs`` (those describe a re-encode).
        **save_kwargs: Additional arguments for video export (re-encode path only)

    Returns:
        Path to saved video with new/mixed audio

    Raises:
        ValueError: ``mix_ratio`` outside [0, 1], a ``tempo`` outside [1/16, 16], a negative
            ``audio_start`` or ``fade_out``, or ``copy_video=True`` with a mix or
            ``save_kwargs``.

    Examples:
        >>> replace_audio("video.mp4", "music.mp3")  # Replace audio completely  # doctest: +SKIP
        >>> replace_audio("video.mp4", "bgm.mp3", mix_ratio=0.5)  # Equal mix  # doctest: +SKIP
        >>> replace_audio("video.mp4", "voice.mp3", mix_ratio=0.7)  # 70% new, 30% original  # doctest: +SKIP
        >>> replace_audio("v.mov", "m.mp3", audio_start=20, tempo=1.25, fade_out=0.5)  # doctest: +SKIP
    """
    if not 0.0 <= mix_ratio <= 1.0:
        raise ValueError(f"mix_ratio must be between 0.0 and 1.0, got {mix_ratio}")
    if not all(math.isfinite(x) and x >= 0 for x in (audio_start, fade_out)):
        raise ValueError(
            f"audio_start and fade_out must be finite and >= 0 seconds, "
            f"got {audio_start!r} and {fade_out!r}"
        )
    if not (math.isfinite(tempo) and MIN_TEMPO <= tempo <= MAX_TEMPO):
        raise ValueError(
            f"tempo must be between {MIN_TEMPO} and {MAX_TEMPO}, got {tempo!r}"
        )
    only_the_sound = mix_ratio == 1.0 and not save_kwargs
    if copy_video and not only_the_sound:
        raise ValueError(
            "copy_video=True needs mix_ratio=1.0 and no save_kwargs (a mix or an "
            "encoder setting re-encodes the video)"
        )
    copy = only_the_sound if copy_video is None else copy_video

    audio_name = Path(audio_src).stem
    default_path = _auto_video_path(video_src, f"audio_{audio_name}")

    # Set default codecs
    _set_default_codecs(save_kwargs)

    def _reencode(output_path: Path) -> None:
        with tempfile.TemporaryDirectory() as work:
            prepared, looped = audio_src, match_duration
            if (audio_start, tempo, fade_out) != (0.0, 1.0, 0.0):
                prepared = str(Path(work) / "soundtrack.wav")
                _prepare_soundtrack(
                    video_src,
                    audio_src,
                    prepared,
                    loop=match_duration,
                    audio_start=audio_start,
                    tempo=tempo,
                    fade_out=fade_out,
                )
                looped = False  # the prepared track is already the video's length
            _replace_audio_write(
                video_src,
                prepared,
                output_path,
                mix_ratio=mix_ratio,
                match_duration=looped,
                **save_kwargs,
            )

    def _write(output_path: Path) -> None:
        _check_audio_start(audio_src, audio_start)
        if copy:
            try:
                _replace_audio_copy_video(
                    video_src,
                    audio_src,
                    output_path,
                    loop=match_duration,
                    audio_start=audio_start,
                    tempo=tempo,
                    fade_out=fade_out,
                )
            except RuntimeError as error:
                if copy_video:  # asked for explicitly: no silent re-encode
                    raise
                logger.warning(
                    "stream copy into %s failed (%s); re-encoding the video",
                    output_path.suffix or "this container",
                    str(error)[-200:],
                )
                _reencode(output_path)
        else:
            _reencode(output_path)
        logger.info("Saved video with audio to: %s", output_path)

    return write_egress(output, default_path=default_path, write=_write)


def _soundtrack_filter(
    video_duration: float,
    *,
    loop: bool,
    audio_start: float,
    tempo: float,
    fade_out: float,
) -> str:
    """The ``-filter_complex`` body turning input 1's audio into the video's soundtrack.

    Start at ``audio_start``, loop it when ``loop`` (a shorter track fills the video),
    change the tempo (pitch kept), cut at the video's length, fade out at its end.
    """
    from ..filtergraph import ATEMPO_DECIMALS, atempo_chain

    steps = [f"atrim=start={audio_start:.6f}", "asetpts=PTS-STARTPTS"]
    if loop:  # only a track too short for the video (see _needs_loop) is looped
        steps.append("aloop=loop=-1:size=2147483647")
    if tempo != 1.0:
        steps += [f"atempo={f:.{ATEMPO_DECIMALS}f}" for f in atempo_chain(tempo)]
    if not loop:
        steps.append("apad")  # a shorter track ends in silence, the video's length
    steps += [f"atrim=duration={video_duration:.6f}", "asetpts=PTS-STARTPTS"]
    if fade_out > 0:
        fade = min(fade_out, video_duration)
        steps.append(f"afade=t=out:st={video_duration - fade:.6f}:d={fade:.6f}")
    return "[1:a]" + ",".join(steps) + "[a]"


def _check_audio_start(audio_src: str, audio_start: float) -> None:
    from ..probe import probe_duration

    length = probe_duration(audio_src)
    if audio_start and length is not None and audio_start >= length:
        raise ValueError(
            f"audio_start={audio_start} is at or past the end of the new audio ({length:.3f} s)"
        )


def _needs_loop(
    audio_src: str, video_duration: float, *, audio_start: float, tempo: float
) -> bool:
    """Whether the new audio, from ``audio_start`` at ``tempo``, ends before the video."""
    from ..probe import probe_duration

    length = probe_duration(audio_src)
    return length is None or (length - audio_start) / tempo < video_duration


def _video_duration(video_src: str) -> float:
    """Where the picture ends: the video stream's start plus its duration (a container
    holding a longer audio track would overstate it); the container's duration when
    the stream states none."""
    from ..probe import ProbeError, probe, probe_duration

    try:
        p = probe(video_src)
        # -t and atrim count from the output's zero, so a picture that starts late ends at
        # its start plus its length
        duration = (
            (p.video_start or 0.0) + p.video_duration if p.video_duration else None
        )
    except (
        ProbeError
    ):  # what ffprobe cannot read, the container's duration may still say
        duration = None
    duration = duration or probe_duration(video_src)
    if not duration:
        raise ValueError(f"cannot read the duration of {video_src!r}")
    return duration


def _run_ffmpeg_into(cmd: list, output_path, *, what: str) -> None:
    """Run ``cmd`` (everything but the output) to a sibling temp file, and move it onto
    ``output_path`` only when ffmpeg succeeded, so a failure leaves nothing broken there."""
    import subprocess

    output_path = Path(output_path)
    tmp = output_path.with_name(f".{output_path.stem}.partial{output_path.suffix}")
    try:
        proc = subprocess.run([*cmd, str(tmp)], capture_output=True, text=True)
        if proc.returncode:
            raise RuntimeError(f"ffmpeg could not {what}: {proc.stderr[-2000:]}")
        os.replace(tmp, output_path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _replace_audio_copy_video(
    video_src: str,
    audio_src: str,
    output_path: Path,
    *,
    loop: bool,
    audio_start: float,
    tempo: float,
    fade_out: float,
) -> None:
    """Mux the new soundtrack under ``video_src`` with its video stream copied."""
    from ..util import ffmpeg_exe

    duration = _video_duration(video_src)
    graph = _soundtrack_filter(
        duration,
        loop=loop
        and _needs_loop(audio_src, duration, audio_start=audio_start, tempo=tempo),
        audio_start=audio_start,
        tempo=tempo,
        fade_out=fade_out,
    )
    cmd = [
        ffmpeg_exe(), "-y", "-v", "error", "-i", str(video_src), "-i", str(audio_src),
        "-filter_complex", graph, "-map", "0:V", "-map", "[a]",
        "-t", f"{duration:.6f}", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
    ]  # fmt: skip
    _run_ffmpeg_into(cmd, output_path, what="replace the audio")


def _prepare_soundtrack(
    video_src: str,
    audio_src: str,
    output_path: str,
    *,
    loop: bool,
    audio_start: float,
    tempo: float,
    fade_out: float,
) -> None:
    """Render the shaped soundtrack of ``video_src`` to a wav, for the re-encode path.

    That path writes through moviepy, whose output runs the container's length, so the
    soundtrack (and its fade) is cut to that length, not to the picture's end.
    """
    from ..probe import probe_duration
    from ..util import ffmpeg_exe

    duration = probe_duration(video_src)
    if not duration:
        raise ValueError(f"cannot read the duration of {video_src!r}")
    graph = _soundtrack_filter(
        duration,
        loop=loop
        and _needs_loop(audio_src, duration, audio_start=audio_start, tempo=tempo),
        audio_start=audio_start,
        tempo=tempo,
        fade_out=fade_out,
    )
    cmd = [
        ffmpeg_exe(), "-y", "-v", "error", "-i", str(video_src), "-i", str(audio_src),
        "-filter_complex", graph, "-map", "[a]", "-t", f"{duration:.6f}",
    ]  # fmt: skip
    _run_ffmpeg_into(cmd, output_path, what="shape the audio")


def _replace_audio_write(
    video_src: str,
    audio_src: str,
    output_path: Path,
    *,
    mix_ratio: float,
    match_duration: bool,
    **save_kwargs,
) -> None:
    """Perform the actual audio replace/mix and encode to ``output_path``."""
    # Load video and audio
    with mp.VideoFileClip(video_src) as video_clip:
        # Load new audio
        with mp.AudioFileClip(audio_src) as new_audio:
            # Adjust audio duration if needed
            if match_duration and new_audio.duration != video_clip.duration:
                if new_audio.duration < video_clip.duration:
                    # Loop audio to match video length
                    n_loops = int(np.ceil(video_clip.duration / new_audio.duration))
                    new_audio = mp.concatenate_audioclips([new_audio] * n_loops)
                # Trim to exact video duration
                new_audio = new_audio.subclipped(0, video_clip.duration)

            # Handle audio mixing based on ratio
            if mix_ratio == 1.0:
                # Complete replacement
                final_clip = video_clip.with_audio(new_audio)
            elif mix_ratio == 0.0:
                # Keep original audio only
                if video_clip.audio is None:
                    # No original audio, add new audio anyway
                    final_clip = video_clip.with_audio(new_audio)
                else:
                    # Keep original - no change needed
                    final_clip = video_clip
            else:
                # Mix original and new audio
                if video_clip.audio is None:
                    # No original audio, just use new
                    final_clip = video_clip.with_audio(new_audio)
                else:
                    # Blend both audio tracks
                    # Adjust volumes: mix_ratio controls new audio prominence
                    original_volume = 1.0 - mix_ratio
                    new_volume = mix_ratio

                    # Apply volume adjustments using fx
                    from moviepy.audio.fx import MultiplyVolume

                    original_audio = video_clip.audio.with_effects(
                        [MultiplyVolume(original_volume)]
                    )
                    adjusted_new_audio = new_audio.with_effects(
                        [MultiplyVolume(new_volume)]
                    )

                    # Composite audio tracks
                    mixed_audio = mp.CompositeAudioClip(
                        [original_audio, adjusted_new_audio]
                    )
                    final_clip = video_clip.with_audio(mixed_audio)

            # Write output
            final_clip.write_videofile(str(output_path), **save_kwargs)


def normalize_audio(
    video_src: str,
    *,
    output: Output = None,
    **save_kwargs,
) -> Path:
    """
    Normalize audio levels in a video to reduce volume fluctuations.

    This function adjusts the audio so that the loudest parts reach a consistent
    level, reducing the variation between quiet and loud sections. This is
    particularly useful for videos with narration that varies in volume.

    Args:
        video_src: Path to input video file
        output: Where to put the result — None (save beside the input), a file
            path, a directory (auto-named), or a callable sink. See mixing.egress.
        **save_kwargs: Additional arguments for write_videofile (e.g., codec, audio_codec)

    Returns:
        Path to the output video file with normalized audio

    Examples:
        >>> # Normalize audio in a video with varying narrator volume
        >>> normalize_audio("lecture.mp4")  # doctest: +SKIP
        >>> # Output: lecture_normalized.mp4

        >>> # Specify custom output path
        >>> normalize_audio("interview.mp4", output="interview_fixed.mp4")  # doctest: +SKIP
    """
    default_path = _auto_video_path(video_src, "normalized")

    # Set default codecs
    _set_default_codecs(save_kwargs)

    def _write(output_path: Path) -> None:
        # Load video and normalize audio
        with mp.VideoFileClip(str(video_src)) as clip:
            if clip.audio is not None:
                # Apply audio normalization
                from moviepy.audio.fx import AudioNormalize

                normalized_audio = clip.audio.with_effects([AudioNormalize()])
                final_clip = clip.with_audio(normalized_audio)
            else:
                # No audio to normalize
                logger.warning("%s has no audio track", video_src)
                final_clip = clip

            final_clip.write_videofile(str(output_path), **save_kwargs)

        logger.info("Saved video with normalized audio to: %s", output_path)

    return write_egress(output, default_path=default_path, write=_write)


def assemble_audio_track(
    segments: Sequence[tuple[Optional[str | Path], float]],
    *,
    output: Output,
    sample_rate: int = 44100,
) -> Optional[Path]:
    """Assemble per-segment ``(audio, duration_s)`` pairs into one audio track.

    Each segment occupies *exactly* ``duration_s`` seconds of the output:
    its audio clip (when given) followed by silence padding up to the
    segment duration — or pure silence when ``audio`` is ``None``. An audio
    clip longer than its slot is trimmed to fit. The sections are
    concatenated in order, so the result aligns slot-for-slot with a video
    timeline built from the same per-segment durations — e.g. the panels of
    :func:`ken_burns_film`, where each panel holds for its segment duration
    and the matching narration plays over it.

    This is the audio counterpart to stitching a multi-shot film: it lets a
    caller mux one pre-built track rather than attaching audio per shot.

    Args:
        segments: ordered ``(audio_path_or_None, duration_s)`` pairs, one per
            shot. ``audio_path_or_None`` is a local audio file (any format
            ffmpeg reads) or ``None`` for a silent slot.
        output: Where to put the assembled track — a file path, a directory
            (auto-named ``audio_track.wav``), or a callable sink. See
            mixing.egress. Written as WAV (``pcm_s16le``) — universally
            muxable; a downstream mp4 encode re-encodes to aac. Required: there
            is no input file to derive a default location from.
        sample_rate: sample rate of the generated silence, in Hz.

    Returns:
        The path to the written track (or the sink's return value), or ``None``
        when no segment carries audio (the track would be wholly silent —
        nothing is written, callers can skip muxing).

    Examples:
        >>> assemble_audio_track(  # doctest: +SKIP
        ...     [("voice1.mp3", 5.0), (None, 3.0), ("voice2.mp3", 4.0)],
        ...     output="film_audio.wav",
        ... )
    """
    if not any(audio is not None for audio, _ in segments):
        return None

    def _silence(dur: float) -> "mp.AudioArrayClip":
        # 2-channel zero array — matches moviepy's default stereo and avoids
        # a mono/stereo concat mismatch with TTS clips that return stereo.
        n = max(1, int(round(dur * sample_rate)))
        return mp.AudioArrayClip(np.zeros((n, 2), dtype=np.float32), fps=sample_rate)

    def _write(target: Path) -> None:
        sections = []
        opened: list = []  # keep AudioFileClips alive until concat finishes
        try:
            for audio_path, duration in segments:
                if audio_path is None:
                    sections.append(_silence(duration))
                    continue
                voice = mp.AudioFileClip(str(audio_path))
                opened.append(voice)
                if voice.duration > duration:
                    # Overruns the slot — trim to fit.
                    sections.append(voice.subclipped(0, duration))
                else:
                    sections.append(voice)
                    pad = duration - voice.duration
                    if pad > 1e-3:
                        sections.append(_silence(pad))
            track = mp.concatenate_audioclips(sections)
            track.write_audiofile(str(target), codec="pcm_s16le", logger=None)
        finally:
            for clip in opened:
                try:
                    clip.close()
                except Exception:
                    pass

    return write_egress(output, default_path="audio_track.wav", write=_write)


#: Default prominence of the ambient bed in the final mix. Interpreted exactly
#: as :func:`mixing.audio.overlay_audio`'s ``mix_ratio``: the bed plays at
#: ``20·log10(mix_ratio)`` dB (≈ -12 dB at 0.25) under the existing track.
DEFAULT_AMBIENT_MIX_RATIO = 0.25

#: Sample rate of the synthesized silent base when the media carries no audio.
_AMBIENT_SILENCE_SAMPLE_RATE = 44100


def overlay_ambient_bed(
    media: str | Path,
    ambient: "str | Path | Audio",
    *,
    mix_ratio: float = DEFAULT_AMBIENT_MIX_RATIO,
    loop: bool = True,
    crossfade_s: float | None = None,
    duck_under_dialogue: bool = False,
    duck_db: float | None = None,
    output: Output = None,
    **save_kwargs,
) -> Path:
    """Lay a looping ambient bed under a cut, optionally ducked under dialogue.

    This is the one-call version of "soften the cuts with room tone": the
    ``ambient`` clip (usually 10–30 s) is looped with crossfades to the exact
    length of ``media`` (:func:`mixing.audio.loop_audio`), optionally ducked
    against the existing dialogue (:func:`mixing.audio.duck_audio`), and mixed
    under the existing track (:func:`mixing.audio.overlay_audio`).

    ``media`` may be a **video** (recognised by extension) or an **audio**
    file; the result is written in kind — a video keeps its picture and gets a
    new mixed audio track, an audio file becomes the mixed track. It is
    *file-first*: ``output=None`` writes beside the input.

    ``mix_ratio`` is the bed's prominence, exactly as in
    :func:`~mixing.audio.overlay_audio` — the bed plays at
    ``20·log10(mix_ratio)`` dB and the existing track is attenuated by
    ``20·log10(1 - mix_ratio)``. The bed is attenuated by ``mix_ratio`` even
    when the media has no audio at all (a silent base is synthesized), so the
    parameter means one thing everywhere.

    ``duck_under_dialogue=True`` runs the bed through
    :func:`~mixing.audio.duck_audio` with the media's own audio as the
    sidechain; read that function's docstring for what the ducker does and does
    not do (energy-based detection, fixed depth, no lookahead). With no
    existing audio track there is nothing to duck against, so it is a no-op.

    With ``loop=False`` a bed shorter than the media is laid once at the start
    and the rest of the timeline has no bed; a bed longer than the media is
    always trimmed to fit, looping or not.

    Args:
        media: Video or audio file to lay the bed under.
        ambient: The ambient/room-tone clip (a path or an :class:`Audio`).
        mix_ratio: Bed prominence in ``[0.0, 1.0]`` (see above).
        loop: Loop the bed to the media's duration when it is shorter.
        crossfade_s: Crossfade at each loop join; ``None`` uses
            :data:`mixing.audio.DEFAULT_LOOP_CROSSFADE_S`.
        duck_under_dialogue: Duck the bed under the media's existing audio.
        duck_db: Duck depth in dB; ``None`` uses
            :data:`mixing.audio.DEFAULT_DUCK_DB`.
        output: Where to put the result — None (save beside the input), a file
            path, a directory (auto-named), or a callable sink. See mixing.egress.
        **save_kwargs: Extra encode arguments — ``write_videofile`` kwargs for a
            video input, ``Audio.save`` kwargs for an audio input.

    Returns:
        Path to the written file (or the sink's return value).

    Examples:
        >>> overlay_ambient_bed("cut.mp4", "room_tone.wav", mix_ratio=0.2)  # doctest: +SKIP
        >>> overlay_ambient_bed(  # duck under the dialogue  # doctest: +SKIP
        ...     "cut.mp4", "rain.wav", duck_under_dialogue=True
        ... )
    """
    from ..audio import (
        Audio,
        DEFAULT_DUCK_DB,
        DEFAULT_LOOP_CROSSFADE_S,
        duck_audio,
        loop_audio,
        overlay_audio,
    )

    if crossfade_s is None:
        crossfade_s = DEFAULT_LOOP_CROSSFADE_S
    if duck_db is None:
        duck_db = DEFAULT_DUCK_DB

    media_path = Path(media)
    is_video = _is_video_file(media_path)

    def _mix(base: Optional[Audio], duration_s: float) -> Audio:
        """Loop/duck the bed and mix it under ``base`` (or under silence)."""
        bed = ambient if isinstance(ambient, Audio) else Audio(ambient)
        if bed.duration > duration_s:
            # Belt-and-braces: `overlay_audio` would truncate the overlap
            # anyway, but trimming here keeps the (documented) fit-to-media
            # contract owned by this function, and spares the ducker from
            # computing an envelope over audio that is about to be discarded.
            bed = bed[:duration_s]
        elif loop and bed.duration < duration_s:
            bed = loop_audio(bed, duration_s, crossfade_s=crossfade_s)
        if duck_under_dialogue and base is not None:
            bed = duck_audio(bed, base, duck_db=duck_db)
        if base is None:
            from pydub import AudioSegment

            base = Audio(
                AudioSegment.silent(
                    duration=int(round(duration_s * 1000)),
                    frame_rate=_AMBIENT_SILENCE_SAMPLE_RATE,
                ).set_channels(bed._get_segment().channels)
            )
        return overlay_audio(base, bed, mix_ratio=mix_ratio)

    if not is_video:
        default_path = media_path.with_stem(f"{media_path.stem}_ambient")
        base_audio = Audio(media_path)

        def _write_audio(target: Path) -> None:
            _mix(base_audio, base_audio.duration).save(target, **save_kwargs)

        return write_egress(output, default_path=default_path, write=_write_audio)

    default_path = _auto_video_path(str(media_path), "ambient")
    _set_default_codecs(save_kwargs)

    def _write_video(target: Path) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            base_wav = Path(tmp_dir) / "base.wav"
            with mp.VideoFileClip(str(media_path)) as clip:
                duration_s = clip.duration
                if clip.audio is not None:
                    clip.audio.write_audiofile(
                        str(base_wav), codec="pcm_s16le", logger=None
                    )
            base_audio = Audio(base_wav) if base_wav.exists() else None
            mixed_wav = Path(tmp_dir) / "mixed.wav"
            _mix(base_audio, duration_s).save(mixed_wav)
            _replace_audio_write(
                str(media_path),
                str(mixed_wav),
                target,
                mix_ratio=1.0,
                match_duration=True,
                **save_kwargs,
            )
        logger.info("Saved video with ambient bed to: %s", target)

    return write_egress(output, default_path=default_path, write=_write_video)


def change_speed(
    video_src: str,
    speed_factor: float,
    *,
    output: Output = None,
    **save_kwargs,
) -> Path:
    """
    Change the playback speed of a video.

    Creates a new video that plays faster or slower than the original while
    preserving audio pitch (audio is also sped up/slowed down proportionally).

    Args:
        video_src: Path to input video file
        speed_factor: Speed multiplier (e.g., 2.0 = 2x faster, 0.5 = half speed)
            - > 1.0: speeds up the video (e.g., 2.0 = twice as fast)
            - < 1.0: slows down the video (e.g., 0.5 = half speed)
            - 1.0: no change
        output: Where to put the result — None (save beside the input), a file
            path, a directory (auto-named), or a callable sink. See mixing.egress.
        **save_kwargs: Additional arguments for write_videofile (e.g., codec, fps)

    Returns:
        Path to the output video file

    Examples:
        >>> # Create slow-motion video at half speed
        >>> change_speed("action.mp4", 0.5)  # doctest: +SKIP
        >>> # Output: action_speed_0.5x.mp4

        >>> # Speed up video 2x
        >>> change_speed("lecture.mp4", 2.0, output="fast_lecture.mp4")  # doctest: +SKIP

        >>> # Extreme slow motion
        >>> change_speed("jump.mp4", 0.25)  # doctest: +SKIP
        >>> # Output: jump_speed_0.25x.mp4
    """
    default_path = _auto_video_path(video_src, f"speed_{speed_factor}x")

    # Set default codecs
    _set_default_codecs(save_kwargs)

    def _write(output_path: Path) -> None:
        # Load video and change speed
        with mp.VideoFileClip(str(video_src)) as clip:
            # Apply speed change (this also affects audio)
            sped_clip = clip.with_speed_scaled(speed_factor)

            # Write output
            sped_clip.write_videofile(str(output_path), **save_kwargs)

            # Clean up
            sped_clip.close()

        logger.info("Saved %sx speed video to: %s", speed_factor, output_path)

    return write_egress(output, default_path=default_path, write=_write)


# --------------------------------------------------------------------- #
# Ken Burns pan/zoom rendering (provided by the `burns` package)
# --------------------------------------------------------------------- #
# The renderers live in the standalone `burns` package
# (https://pypi.org/project/burns/). mixing wraps them in thin adapters so
# they speak the same `output` egress protocol as the rest of the toolkit
# (burns itself uses ``saveas=``).
from burns import (
    ken_burns_video as _burns_ken_burns_video,
    ken_burns_film as _burns_ken_burns_film,
    DEFAULT_BURNS_PATH,
)


def ken_burns_video(
    image,
    path=DEFAULT_BURNS_PATH,
    *,
    duration: float = 2.0,
    fps: int = 30,
    output: Output = None,
    output_size: tuple[int, int] | None = None,
    **write_kwargs,
) -> Path:
    """Render one image into a pan/zoom video (thin wrapper over ``burns``).

    Args:
        image: path / ``PIL.Image`` / ``np.ndarray``.
        path: the :class:`burns.BurnsPath` motion spec (defaults to a 2s push-in).
        duration: clip length in seconds.
        fps: frames per second.
        output: Where to put the result — ``None`` (burns auto-names beside the
            image), a file path, a directory (auto-named), or a callable sink.
            See :mod:`mixing.egress`.
        output_size: optional ``(w, h)`` to render at.
        write_kwargs: forwarded to the ffmpeg write (codec, audio_codec, ...).

    Returns:
        The ``Path`` written (or the sink's return value).
    """

    def _render(saveas):
        return _burns_ken_burns_video(
            image,
            path,
            duration=duration,
            fps=fps,
            saveas=saveas,
            output_size=output_size,
            **write_kwargs,
        )

    # output=None defers to burns' own (nice) "beside the image" auto-naming.
    if output is None:
        return _render(None)
    stem = (
        Path(str(image)).stem if isinstance(image, (str, os.PathLike)) else "ken_burns"
    )
    default_path = Path.cwd() / f"{stem}_kenburns.mp4"
    return write_egress(
        output, default_path=default_path, write=lambda p: _render(str(p))
    )


def ken_burns_film(
    panels,
    *,
    output: Output,
    fps: int = 30,
    audio_path=None,
    **write_kwargs,
) -> Path:
    """Stitch ``(image, BurnsPath, duration_s)`` panels into one film (wraps ``burns``).

    Args:
        panels: ordered ``(image, BurnsPath, duration_s)`` triples.
        output: Where to put the film — a file path, a directory (auto-named),
            or a callable sink. See :mod:`mixing.egress`. Required.
        fps: frames per second.
        audio_path: optional pre-built audio track to mux over the film.
        write_kwargs: forwarded to the ffmpeg write.

    Returns:
        The ``Path`` written (or the sink's return value).
    """
    default_path = Path.cwd() / "ken_burns_film.mp4"
    return write_egress(
        output,
        default_path=default_path,
        write=lambda p: _burns_ken_burns_film(
            panels, saveas=str(p), fps=fps, audio_path=audio_path, **write_kwargs
        ),
    )
