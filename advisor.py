"""
The vehicle problem advisor: a typed description or a photo in, advice out.

    python advisor.py --problem "brakes are grinding"
    python advisor.py --photo data/images/raw/battery_light/img_0000.png

app.py serves the same functions as a website. Every reply is a dict whose
"type" is one of:

    answer     we recognised the issue: diagnosis, actions, urgency
    emergency  the same fields, for something dangerous
    choose     several issues fit: the driver should pick one of "options"
    unknown    nothing fits
"""

import argparse
import io
import sys
import threading
from pathlib import Path

import matcher

HERE = Path(__file__).parent
PHOTO_MODEL_PATH = HERE / "model_checkpoints" / "cnn_scratch.pt"
# Bigger pictures could use up a small server's memory. A JPEG can be shrunk while it is
# decoded, but a PNG or WebP has to be unpacked completely first.
MAX_JPEG_PIXELS = 16_000_000
MAX_DECODED_PIXELS = 4_000_000
WORKING_SIZE = (1024, 1024)
PHOTO_OPTIONS = 3


class BadPhoto(ValueError):
    """The upload isn't a photo we can read."""


class PhotoModelMissing(RuntimeError):
    """vision_model/train.py has not been run yet."""


def _options(keys):
    return [dict(issue=key, label=matcher.label(key)) for key in keys]


def advise_issue(key: str, alternatives=()) -> dict:
    """Advice for a known issue. Raises KeyError if there is no such issue."""
    issue = matcher.ISSUES[key]
    return dict(type="answer", title=matcher.label(key), diagnosis=issue["diagnosis"], actions=issue["actions"],
                urgency=issue["urgency"], options=_options(alternatives))


def advise_problem(text: str) -> dict:
    emergency = matcher.find_emergency(text)
    if emergency:
        return dict(type="emergency", title=emergency["title"], diagnosis=emergency["diagnosis"],
                    actions=emergency["actions"], urgency="high", options=[])
    key, others = matcher.match(text)
    if key:
        return advise_issue(key, others)
    if others:
        return dict(type="choose", options=_options(others))
    return dict(type="unknown", options=[])


_photo_lock = threading.Lock()
_photo_model = None


def load_photo_model():
    """Load the trained CNN once. torch is imported here because it is slow and only photos need it."""
    global _photo_model
    with _photo_lock:
        if _photo_model is None:
            if not PHOTO_MODEL_PATH.exists():
                raise PhotoModelMissing("No photo model. Run: python vision_model/train.py --cnn-only")
            import torch
            sys.path.insert(0, str(HERE / "vision_model"))
            from cnn_from_scratch import SimpleCNN

            torch.set_num_threads(1)
            saved = torch.load(PHOTO_MODEL_PATH, map_location="cpu", weights_only=True)
            size = saved["image_size"]
            model = SimpleCNN(num_classes=len(saved["class_names"]), image_size=size)
            model.load_state_dict(saved["model_state"])
            model.eval()
            _photo_model = (model, saved)
    return _photo_model


def _prepare(photo, saved):
    """The same steps as vision_model/dataset.py, without torchvision, which needs a lot of memory."""
    import numpy as np
    import torch
    from PIL import Image
    size = saved["image_size"]
    pixels = np.asarray(photo.resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32) / 255
    pixels = (pixels - np.array(saved["mean"], dtype=np.float32)) / np.array(saved["std"], dtype=np.float32)
    return torch.from_numpy(pixels.transpose(2, 0, 1).copy()).unsqueeze(0)


def rank_photo(data: bytes) -> list:
    """Issue keys for a photo, the most likely first."""
    from PIL import Image, ImageOps
    try:
        with Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as image:
            if image.width * image.height > MAX_JPEG_PIXELS:
                raise BadPhoto("That photo is too large. Please use a JPEG under 16 megapixels.")
            image.draft(None, WORKING_SIZE)  # a JPEG will decode at a reduced size; others are unchanged
            if image.width * image.height > MAX_DECODED_PIXELS:
                raise BadPhoto("That photo is too large. Please use a JPEG, or a picture under 4 megapixels.")
            image.thumbnail(WORKING_SIZE)
            photo = ImageOps.exif_transpose(image).convert("RGB")
    except BadPhoto:
        raise
    except Exception as error:  # Pillow raises many different errors for damaged files
        raise BadPhoto("That file isn't a photo we can read. Please use a JPEG, PNG or WebP.") from error

    import torch
    model, saved = load_photo_model()
    with _photo_lock, torch.inference_mode():
        scores = model(_prepare(photo, saved))[0]
    return [saved["class_names"][i] for i in scores.argsort(descending=True).tolist()]


def advise_photo(data: bytes) -> dict:
    """The photo model learned from drawn icons, so it only suggests. The driver confirms."""
    return dict(type="choose", options=_options(rank_photo(data)[:PHOTO_OPTIONS]))


def _print(reply: dict):
    if reply["type"] in ("answer", "emergency"):
        print(f"{reply['title']}\n\nDiagnosis: {reply['diagnosis']}\nActions: {reply['actions']}\nUrgency: {reply['urgency']}")
    elif reply["type"] == "choose":
        print("Which of these is it? Run again with --issue and the name on the left.")
    else:
        print("Sorry, I don't recognise that problem. Try describing what you hear, see, smell or feel.")
    if reply["type"] == "answer" and reply["options"]:
        print("\nNot it? It could also be:")
    for option in reply["options"]:
        print(f"  {option['issue']:<34} {option['label']}")


def main():
    parser = argparse.ArgumentParser(description="Vehicle problem advisor")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--problem", help="describe the problem in your own words")
    source.add_argument("--photo", type=Path, help="a photo of a warning light, leak or belt")
    source.add_argument("--issue", choices=sorted(matcher.ISSUES), metavar="NAME", help="an issue name from an earlier reply")
    args = parser.parse_args()
    try:
        if args.problem is not None:
            _print(advise_problem(args.problem))
        elif args.issue:
            _print(advise_issue(args.issue))
        else:
            _print(advise_photo(args.photo.read_bytes()))
    except (BadPhoto, PhotoModelMissing, OSError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
