"""Turn decoded lanes into batches of overlapping model windows."""

import numpy as np
from av.video.reformatter import VideoReformatter

class StreamWindows:
    def __init__(self, media, audio, start, end, batch, length=96):
        self.media = media
        self.audio = audio
        self.start = start
        self.end = end
        self.batch = batch
        self.length = length

    def __iter__(self):
        half, edge = self.length // 2, self.length // 4
        frames = self.media["views"](self.start, self.end)
        convert = VideoReformatter()
        padding = edge if self.start == self.media["offset"] else 0
        position = padding
        base = self.start - edge
        final = self.end >= self.media["limit"]
        images = None
        while images is None or (position == len(images) and (final or base + edge < self.end)):
            previous = images
            images = np.empty(((self.batch + 1) * half, 160, 384, 3), np.uint8)
            if previous is None:
                pts = np.empty(len(images))
            else:
                images[:half] = previous[-half:]
                pts = np.r_[pts[-half:], np.empty(len(images) - half)]
                position = half
            for pts[position], frame in frames:
                images[position] = convert.reformat(frame, format="rgb24", threads=1).to_ndarray()
                position += 1
                if position == len(images):
                    break
            if position == padding:
                return
            if previous is None and padding:
                images[:edge] = images[edge]
                pts[:edge] = pts[edge]
            images[position:] = images[position - 1]
            pts[position:] = pts[position - 1]
            valid = min(position - edge, self.batch * half)
            if not final:
                valid = min(valid, self.end - base - edge)
            if valid <= 0:
                return
            mel, audio_start = self.audio.result()
            index = np.rint((pts - audio_start) * 100).astype(int)
            yield dict(
                start=base + edge,
                count=-(-valid // half),
                images=images,
                audio=mel[np.clip(index, 0, len(mel) - 1)].astype(np.float32),
                pts=pts[edge : edge + valid],
            )
            base += self.batch * half
