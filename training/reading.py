"""Reading a check in three steps (brief 06), without the GPU parts.

1. Read the whole photo with the full prompt.
2. Locate the MICR line and the two amounts on the whole photo.
3. Read the three crops. Their readings replace the whole photo's routing, account and check
   numbers and the two amounts. Where a box is missing or a crop reading is null or invalid, the
   whole photo's reading stays, and the reason is recorded.

Also the test that stops a reading which repeats itself.
"""

from training import crops, scoring

# Crop task -> the fields it replaces.
REPLACES = {task: fields for task, (_, fields) in crops.CROP_TASKS.items()}
# Generation limits: the full answer is about 150 tokens, the longest about 190.
MAX_NEW_TOKENS = {"full": 220, "locate": 96, "micr_crop": 64, "amount_numeric_crop": 48, "amount_written_crop": 96}

# A reading repeats itself when its last tokens are one block of 1 to MAX_PERIOD tokens written
# MIN_REPEATS or more times in a row, over at least MIN_SPAN tokens ("120120120120...").
MAX_PERIOD = 16
MIN_REPEATS = 4
MIN_SPAN = 24


def repeats(ids):
    """Whether the token sequence ends in a run of one repeated block (see MIN_SPAN and MIN_REPEATS)."""
    n = len(ids)
    for period in range(1, MAX_PERIOD + 1):
        need = max(MIN_REPEATS, -(-MIN_SPAN // period))
        if n < need * period:
            break
        block = ids[n - period:]
        if all(ids[n - (k + 1) * period:n - k * period] == block for k in range(1, need)):
            return True
    return False


def parse_locate(text):
    """{key: box in thousandths or None} from a locate answer, and whether the answer was valid JSON."""
    out = scoring.parse(text)
    if out is None:
        return {k: None for k in crops.LOCATE_KEYS}, False
    return {k: crops.parse_box(out.get(k)) for k in crops.LOCATE_KEYS}, True


def merge(full_text, crop_texts):
    """The three-step reading: the full reading with the crop readings put in.

    crop_texts: {crop task: the crop's answer text, or None when there was no box to crop}.
    Returns (fields or None if the full reading is invalid, {field: why the full reading was kept}).
    """
    fields = scoring.parse(full_text)
    kept = {}
    for task, names in REPLACES.items():
        text = crop_texts.get(task)
        crop = scoring.parse(text) if text is not None else None
        for name in names:
            if text is None:
                kept[name] = "no box"
            elif crop is None:
                kept[name] = "crop reading invalid"
            elif crop.get(name) is None:
                kept[name] = "crop reading null"
            elif fields is not None:
                fields[name] = crop[name]
    return fields, kept
