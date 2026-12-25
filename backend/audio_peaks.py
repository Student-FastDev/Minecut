"""Stream source audio once into a small, timestamp-aligned per-video-frame peak cache."""

import hashlib, json, time
from pathlib import Path
import av
import numpy as np

def inventory(source):
    with av.open(str(source)) as container:
        return [
            dict(
                index=i,
                channels=s.codec_context.channels,
                name=s.metadata.get("title") or s.metadata.get("handler_name") or "Audio",
                language=s.metadata.get("language", ""),
            )
            for i, s in enumerate(container.streams.audio)
        ]

def frame_peaks(source, data, stream_index, cache, emit):
    source = Path(source)
    stat = source.stat()
    n = int(data["frames"])
    fps = float(data["fps"])
    origin = float(data.get("source_start", 0))
    begin = int(data.get("selection_start", 0))
    end = int(data.get("selection_end", n))
    key = hashlib.sha256(
        json.dumps(
            [
                str(source.resolve()),
                stat.st_size,
                stat.st_mtime_ns,
                stream_index,
                n,
                data["rate"],
                data.get("source_start", 0),
                begin,
                end,
                "peaks-v2",
            ]
        ).encode()
    ).hexdigest()[:32]
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / (key + ".npz")
    if target.exists():
        with np.load(target, allow_pickle=False) as z:
            peaks = z["peaks"]
            channels = int(z["channels"])
        if peaks.shape == (n, 3) and np.isfinite(peaks).all():
            return peaks, channels
    peaks = np.zeros((n, 3), np.float32)
    started = time.monotonic()
    last = 0
    with av.open(str(source)) as container:
        if not container.streams.audio:
            return peaks, 0
        if stream_index >= len(container.streams.audio):
            raise ValueError("Selected peak-search audio track is unavailable.")
        stream = container.streams.audio[stream_index]
        channels = stream.codec_context.channels
        resampler = av.AudioResampler(
            format="fltp", layout=stream.codec_context.layout.name, rate=stream.rate
        )
        if begin:
            container.seek(max(0, int((origin + begin / fps - 1) * 1e6)))
        pieces = []
        times = []

        def scan():
            audio = np.concatenate(pieces, axis=1)
            if not np.isfinite(audio).all():
                raise ValueError("Audio contains invalid samples.")
            sizes = [piece.shape[1] for piece in pieces]
            offsets = np.repeat(np.cumsum([0] + sizes[:-1]), sizes)
            seconds = np.repeat(times, sizes) + (np.arange(audio.shape[1]) - offsets) / stream.rate
            indices = np.floor(seconds * fps + 1e-7).astype(np.int64)
            starts = np.r_[0, np.flatnonzero(np.diff(indices)) + 1]
            bins = indices[starts]
            values = np.maximum.reduceat(np.abs(audio), starts, axis=1)
            values = np.stack([values.max(axis=0), values[0], values[min(1, channels - 1)]], axis=1)
            valid = (bins >= begin) & (bins < end)
            np.maximum.at(peaks, bins[valid], values[valid])
            pieces.clear()
            times.clear()

        for decoded in container.decode(stream):
            for frame in resampler.resample(decoded):
                if frame.pts is None:
                    raise ValueError("Audio timestamps are missing. Cannot align audio safely.")
                times.append(float(frame.pts * frame.time_base) - origin)
                pieces.append(frame.to_ndarray())
            if len(pieces) < 512:
                continue
            seconds = times[-1]
            scan()
            if seconds * fps >= end:
                break
            now = time.monotonic()
            if now - last >= 0.5:
                fraction = max(0, min(0.999, (seconds * fps - begin) / max(end - begin, 1)))
                emit(
                    "progress",
                    stage="Finding audio peaks",
                    fraction=0.98,
                    eta_seconds=(
                        (now - started) * (1 - fraction) / fraction if fraction > 0.01 else None
                    ),
                )
                last = now
        if pieces:
            scan()

    tmp = target.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, peaks=peaks, channels=np.array(channels))
    tmp.replace(target)
    return peaks, channels