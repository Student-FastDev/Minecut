"""Local model runtime."""

import collections, contextlib, hashlib, json, math, os, queue, shutil, subprocess, threading, time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
import av
import numpy as np

VERSION = "minecut-v104-range-cfr-copyts-bf16"
MODEL_SHA = "7f9ad0b4290fa99c343f030903a4ede572a90ecff35de72b2bb5361a3cfb3106"


@contextlib.contextmanager
def prefetched(lanes, waiting, size):
    pending = queue.Queue(maxsize=size)
    stop = threading.Event()

    def put(value):
        while not stop.is_set():
            try:
                pending.put(value, timeout=0.1)
                return
            except queue.Full:
                pass

    def produce(lane):
        try:
            with contextlib.closing(iter(lane)) as values:
                for value in values:
                    if stop.is_set():
                        break
                    put((True, value))
        except BaseException as e:
            put((False, e))
        finally:
            put((True, None))

    threads = [threading.Thread(target=produce, args=(lane,), daemon=True) for lane in lanes]
    for thread in threads:
        thread.start()

    def consume():
        running = len(threads)
        while running:
            try:
                ok, value = pending.get(timeout=1)
            except queue.Empty:
                waiting()
                continue
            if not ok:
                raise value
            if value is None:
                running -= 1
                continue
            yield value

    try:
        yield consume()
    finally:
        stop.set()
        for thread in threads:
            thread.join(timeout=5)


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf8")
    tmp.replace(path)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def identity(source, model, source_range=None, device="auto"):
    p = Path(source).resolve()
    st = p.stat()
    h = hashlib.sha256()
    h.update(json.dumps([str(p), st.st_size, st.st_mtime_ns, model, VERSION]).encode())
    if device == "zluda":
        h.update(b"zluda-fp32-v1")
    if source_range is not None:
        h.update(json.dumps(source_range, sort_keys=True).encode())
    with p.open("rb") as f:
        h.update(f.read(1024 * 1024))
        f.seek(max(0, st.st_size - 1024 * 1024))
        h.update(f.read())
    return h.hexdigest()[:32]


def probe(path):
    with av.open(str(path)) as c:
        if not c.streams.video:
            raise ValueError("The source has no video stream")
        v = c.streams.video[0]
        r = Fraction(v.average_rate or v.base_rate)
        if not 1 <= float(r) <= 240:
            raise ValueError("Unsupported source frame rate")
        nominal = round(float(r))
        if r.denominator != 1 and r != Fraction(nominal * 1000, 1001):
            raise ValueError(
                "Unsupported or variable frame rate. Convert to constant frame rate first."
            )
        a = c.streams.audio[0] if c.streams.audio else None
        channels = a.codec_context.channels if a else 0
        if channels > 2:
            raise ValueError("Minecut currently supports mono or stereo audio")
        first = next(c.decode(v), None)
        if first is None or first.pts is None:
            raise ValueError("The source video cannot be decoded")
        return dict(
            video=str(Path(path).resolve()),
            rate=str(r),
            fps=float(r),
            frames=int(v.frames or 0),
            duration=(
                float(v.duration * v.time_base) if v.duration else float(c.duration or 0) / 1e6
            ),
            width=v.width,
            height=v.height,
            codec=v.codec_context.name,
            channels=channels,
            sample_rate=a.rate if a else 48000,
            audio_start=float((a.start_time or 0) * a.time_base) if a else 0,
            source_start=float(first.pts * first.time_base),
            container_start=float(c.start_time or 0) / 1e6,
        )


def run_ffmpeg(exe, args, log, emit, duration, progress_start=0):

    with Path(log).open("w", encoding="utf8") as err:
        p = subprocess.Popen(
            [
                str(exe),
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-progress",
                "pipe:1",
                "-nostats",
            ]
            + args,
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            last = 0
            started = time.monotonic()
            for line in p.stdout:
                if line.startswith("out_time_us=") and time.monotonic() - last > 1:
                    try:
                        progress = max(
                            0,
                            min(
                                0.99,
                                (float(line.split("=")[1]) / 1e6 - progress_start)
                                / max(duration, 0.001),
                            ),
                        )
                    except ValueError:
                        continue
                    elapsed = time.monotonic() - started
                    eta = (
                        elapsed * (1 - progress) / progress
                        if progress > 0.01 and elapsed >= 2
                        else None
                    )
                    emit(
                        "progress",
                        stage="Preparing video",
                        fraction=progress * 0.35,
                        eta_seconds=eta,
                    )
                    last = time.monotonic()
            if p.wait():
                raise RuntimeError(
                    "Media preparation failed: " + Path(log).read_text(encoding="utf8")[-1800:]
                )
        finally:
            if p.poll() is None:
                p.terminate()
                p.wait()
            p.stdout.close()


def mel(audio):
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)
    window = (window / window.sum()).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(audio, (200, 200)), 400)[::160]
    z = np.fft.rfft(frames * window, 512)
    hz = 700 * (10 ** (np.linspace(0, 2595 * np.log10(1 + 8000 / 700), 66) / 2595) - 1)
    f = np.arange(257) * 16000 / 512
    bank = np.maximum(
        0,
        np.minimum(
            (f[None, :] - hz[:-2, None]) / (hz[1:-1, None] - hz[:-2, None]),
            (hz[2:, None] - f[None, :]) / (hz[2:, None] - hz[1:-1, None]),
        ),
    )
    return np.log(np.maximum(np.abs(z) ** 2 @ bank.T, 1e-10)).astype(np.float16)


@contextlib.contextmanager
def piped(exe, args, log):
    with Path(log).open("w", encoding="utf8") as err:
        p = subprocess.Popen(
            [str(exe), "-nostdin", "-hide_banner", "-loglevel", "error", "-nostats"]
            + args
            + ["pipe:1"],
            stdout=subprocess.PIPE,
            stderr=err,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            try:
                yield p.stdout
                p.stdout.close()
                failed = p.wait()
            except av.FFmpegError:
                failed = p.stdout.read(1) or p.wait()
            if failed:
                raise RuntimeError(
                    "Media preparation failed: "
                    + Path(log).read_text(encoding="utf8", errors="replace")[-1800:]
                )
        finally:
            p.stdout.close()
            p.kill()
            p.wait()


def read_audio(source, folder, ffmpeg, row, begin, seconds, stop):
    seek = row["audio_start"] - row["container_start"] + begin
    args = (
        ["-threads", "2"]
        + (["-ss", format(seek, ".6f")] if begin else [])
        + (["-t", format(seconds, ".6f")] if seconds else [])
        + ["-i", str(source), "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le"]
    )
    hop = 480000
    pieces = []
    with piped(ffmpeg, args, folder / "audio.log") as stream:
        context = 0
        sound = np.frombuffer(stream.read(4 * (hop + 320)), "<f4")
        while len(sound) > context and not stop.is_set():
            skip = context // 160
            count = min(3000, (len(sound) - context + 159) // 160)
            pieces.append(mel(sound)[skip : skip + count])
            if len(sound) - context <= hop:
                break
            sound = sound[context + hop - 320 :]
            sound = np.concatenate([sound, np.frombuffer(stream.read(4 * hop), "<f4")])
            context = 320
    if not pieces and not begin:
        raise ValueError("Audio stream is empty or unreadable")
    pieces = pieces or [np.full((1, 64), -23.02585, np.float16)]
    return np.concatenate(pieces), row["audio_start"] + begin


def read_views(source, folder, ffmpeg, row, first, start, end, last, threads, hardware):
    fps = row["fps"]
    origin = row["source_start"]
    trim = [f"start={origin + (first - 0.5) / fps:.6f}"] if first else []
    trim += [f"end={origin + (last - 0.5) / fps:.6f}"] if last else []
    shift = f"setpts=PTS-{origin:.6f}/TB,settb=1/({row['rate']})," if origin else ""
    args = (
        ["-threads", str(threads), "-copyts"]
        + (["-ss", format(first / fps - 0.5, ".6f")] if first / fps > 0.5 else [])
        + [
            "-i",
            str(source),
            "-filter_complex_threads",
            "2",
            "-filter_complex",
            f"[0:v:0]{'trim=' + ':'.join(trim) if trim else 'null'},{shift}split=2[g][c];"
            "[g]scale=224:128:flags=bilinear,pad=224:160:0:0[g1];"
            "[c]crop=trunc(ih/4)*2:trunc(ih/4)*2,scale=160:160:flags=bilinear[c1];"
            "[g1][c1]hstack=inputs=2[v]",
            "-map",
            "[v]",
            "-an",
            "-fps_mode",
            "passthrough",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-g",
            "32",
            "-threads",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-avoid_negative_ts",
            "disabled",
            "-f",
            "nut",
        ]
    )
    expected = start
    for device in [["-hwaccel", "cuda"], []] if hardware else [[]]:
        resume = expected
        row["decode_device"] = "cuda" if device else "cpu"
        try:
            with piped(ffmpeg, device + args, folder / f"views-{start}.log") as stream:
                if stream.peek(1):
                    with av.open(SimpleNamespace(read=stream.read), format="nut") as container:
                        for frame in container.decode(video=0):
                            pts = origin + float(frame.pts * frame.time_base)
                            index = round((pts - origin) * fps)
                            if index < resume or (end and index >= end):
                                continue
                            if index != expected or abs((pts - origin) * fps - index) > 0.025:
                                raise ValueError(
                                    "Variable-rate or discontinuous timestamps. Convert the source to constant frame rate before analyzing."
                                )
                            expected += 1
                            yield pts, frame
            return
        except RuntimeError:
            if not device:
                raise


def prepare(source, folder, ffmpeg, row, source_range=None, hardware=True):
    folder.mkdir(parents=True, exist_ok=True)
    row = dict(row, has_audio=bool(row["channels"]))
    fps = row["fps"]
    exact = bool(row["frames"])
    total = max(1, row["frames"] or round(row["duration"] * fps))
    offset = 0
    limit = total
    if source_range is not None:
        begin = float(source_range["start_seconds"])
        end = float(source_range["end_seconds"])
        if (
            not math.isfinite(begin)
            or not math.isfinite(end)
            or begin < 0
            or end <= begin
            or end > row["duration"] + 1 / fps
        ):
            raise ValueError("Invalid selected source range")
        first = math.floor(begin * fps + 0.5)
        last = math.floor(end * fps + 0.5)

        offset = max(0, (first // 48 - 2) * 48)
        limit = min(total, (math.ceil(last / 48) + 2) * 48)
        row.update(
            selection_start=first,
            selection_end=min(last, total),
            analysis_offset=offset,
        )
    row["frames"] = total
    count = limit - offset
    cores = os.cpu_count() or 4
    lanes = max(1, min(4, cores // 4, count // 2400))
    size = math.ceil(count / lanes / 96) * 96
    threads = max(2, min(8, cores // lanes))

    def views(start, end):
        final = end >= limit
        first = max(offset, start - 960)
        stop = limit if final else end + 24
        last = min(limit, stop + 48)
        if last == total:
            last = None
            stop = None if final else stop
        start = max(offset, start - 24)
        return read_views(source, folder, ffmpeg, row, first, start, stop, last, threads, hardware)

    def sound(stop):
        if not row["channels"]:
            silence = np.full((int(limit / fps * 100) + 1, 64), -23.02585, np.float16)
            return silence, row["source_start"]
        begin = max(0, int(offset / fps) - 2)
        seconds = count / fps + 6 if source_range is not None else None
        return read_audio(source, folder, ffmpeg, row, begin, seconds, stop)

    return dict(
        row=row,
        lanes=[(x, min(limit, x + size)) for x in range(offset, limit, size)],
        views=views,
        sound=sound,
        offset=offset,
        limit=limit,
        exact=exact,
    )


def zluda_device(torch):
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        if name.endswith("[ZLUDA]"):
            return name
    raise RuntimeError(
        "ZLUDA could not initialize the AMD GPU. Check the driver and HIP_PATH, or select CPU."
    )


def verify_zluda(torch, model):
    generator = torch.Generator().manual_seed(0)
    inputs = [
        torch.randint(0, 256, (1, 96, 160, 384, 3), dtype=torch.uint8, generator=generator),
        torch.randn(1, 96, 64, generator=generator) * 4 - 12,
        torch.ones(1),
        torch.full((1,), 60.0),
    ]
    expected = model(*inputs)
    model.to("cuda")
    actual = model(*[x.to("cuda") for x in inputs])
    for key in ("tokens", "categories"):
        if not torch.allclose(actual[key].cpu(), expected[key], rtol=0, atol=0.05):
            raise RuntimeError("ZLUDA returned wrong model predictions. Select CPU and retry.")


def load_model(model_path):
    import torch
    from network import Spotter

    ck = torch.load(model_path, map_location="cpu", weights_only=False)
    if "threshold" not in ck:
        raise ValueError("Checkpoint has no calibrated threshold")
    with torch.device("meta"):
        model = Spotter(pretrained=False)
    model.load_state_dict(ck["model"], assign=True)
    return model.eval().fuse(), ck["threshold"], ck["config"]["categories"]


def infer(media, model_path, device_pref, batch, emit):
    from stream_data import StreamWindows

    started = time.monotonic()
    row = media["row"]
    offset = media["offset"]
    expected = media["limit"] - offset
    zluda = device_pref == "zluda"
    label = None
    analyzed = 0
    last = 0
    pending = collections.deque()
    logits, cats, times = {}, {}, {}

    def report():
        nonlocal last
        now = time.monotonic()
        if now - last < 1:
            return
        done = min(1, analyzed / expected)
        emit(
            "progress",
            stage="Analyzing on " + label if analyzed else "Preparing video",
            fraction=0.98 * done,
            frames=min(analyzed, expected),
            total_frames=expected,
            eta_seconds=(now - started) * (1 - done) / done if analyzed else None,
        )
        last = now

    def collect():
        start, tokens, categories = pending.popleft()
        logits[start] = tokens.cpu().numpy().astype(np.float16)
        cats[start] = categories.cpu().numpy().astype(np.float16)
        if zluda and not (np.isfinite(logits[start]).all() and np.isfinite(cats[start]).all()):
            raise RuntimeError("ZLUDA returned invalid model predictions. Select CPU and retry.")

    stop = threading.Event()
    pool = ThreadPoolExecutor(1)
    audio = pool.submit(media["sound"], stop)
    windows = min(batch, 32)
    lanes = [StreamWindows(media, audio, start, end, windows) for start, end in media["lanes"]]
    try:
        with prefetched(lanes, report, 64 // windows) as batches:
            import torch
            from network import decode_sequence

            cores = os.cpu_count() or 2
            torch.set_num_threads(max(min(6, cores), cores // 2))
            device = device_pref
            if device_pref == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            elif zluda:
                zluda_device(torch)
                torch.backends.cudnn.enabled = False
                device = "cuda"
            if device not in ["cuda", "cpu"]:
                raise ValueError("Choose Auto, NVIDIA GPU, AMD GPU or CPU.")
            if device == "cuda" and not torch.cuda.is_available():
                raise ValueError(
                    "CUDA is unavailable. Choose Auto or CPU; check your NVIDIA driver for GPU acceleration."
                )
            native = device == "cuda" and not zluda
            label = "AMD GPU (ZLUDA)" if zluda else device.upper()
            dtype = torch.bfloat16 if native and torch.cuda.is_bf16_supported() else torch.float16
            torch.backends.cudnn.benchmark = False
            model, threshold, categories = load_model(model_path)
            chunk = windows if device == "cuda" else min(windows, 2)

            def unfold(data, first, count):
                part = torch.from_numpy(data[48 * first : 48 * (first + count) + 48]).to(device)
                return part.unfold(0, 96, 48).movedim(-1, 1)

            with (
                torch.inference_mode(),
                torch.autocast("cuda", dtype=dtype, enabled=native),
            ):
                if zluda:
                    verify_zluda(torch, model)
                model.to(device)
                for b in batches:
                    j = 0
                    while j < b["count"]:
                        count = min(chunk, b["count"] - j)
                        try:
                            out = model(
                                unfold(b["images"], j, count),
                                unfold(b["audio"], j, count),
                                torch.full((count,), float(row["has_audio"]), device=device),
                                torch.full((count,), row["fps"], device=device),
                            )
                            out = [out[k][:, 24:72].float() for k in ("tokens", "categories")]
                        except torch.cuda.OutOfMemoryError:
                            if count == 1:
                                raise RuntimeError(
                                    "GPU memory exhausted even at batch 1. Close GPU-heavy apps or select CPU."
                                )
                            chunk = max(1, count // 2)
                            torch.cuda.empty_cache()
                            emit(
                                "progress", stage="Reducing GPU batch to " + str(chunk), fraction=0
                            )
                            continue
                        pending.append((b["start"] + 48 * j, *out))
                        if len(pending) > 1:
                            collect()
                        j += count
                    times[b["start"]] = b["pts"]
                    analyzed += len(b["pts"])
                    report()
                while pending:
                    collect()
    finally:
        stop.set()
        pool.shutdown()

    n = 0
    for start in sorted(times):
        if start != offset + n:
            raise ValueError("Decoded source/proxy frame count mismatch")
        n += len(times[start])
    if not n or (media["exact"] and n != expected):
        raise ValueError("Decoded source/proxy frame count mismatch")
    if n < expected or media["limit"] == row["frames"]:
        row["frames"] = offset + n
        if "selection_end" in row:
            row["selection_end"] = min(row["selection_end"], row["frames"])
    row["analysis_frames"] = n
    pts, logits, cats = [
        np.concatenate([x[start].reshape(-1, *shape) for start in sorted(x)])[:n]
        for x, shape in ((times, ()), (logits, (2,)), (cats, (2, 8)))
    ]
    events = [
        dict(
            frame_index=f + offset,
            timestamp_seconds=float(pts[f] - row["source_start"]),
            action=["break", "place"][act],
            category=categories[cat],
            confidence=score,
        )
        for f, act, cat, score in decode_sequence(logits, cats, threshold)
    ]
    return dict(
        row,
        events=events,
        threshold=threshold,
        device="zluda" if zluda else device,
        inference_seconds=time.monotonic() - started,
        model_sha256=MODEL_SHA,
    )
