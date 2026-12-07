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


# ------------------------------------------------------------------ brief 07: the reading fixes

BANK_FIELDS = ("routing_number", "account_number", "check_number")


def _centre(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def upside_down(boxes):
    """(whether the photo is upside down, the rule that decided) from the model's locate boxes.

    - "micr": the MICR line lies above both amounts (its centre higher than either amount's).
    - "amounts" (plain paper, no MICR box): the figures lie left of the written amount. Upright,
      the figures sit at the right end of the payee line and the written amount starts at the left;
      on all 19,587 training checks with both amounts this holds exactly when the photo is upright.
    - None: neither rule applies (no MICR box and fewer than two amount boxes); the photo is read as it is.
    """
    micr, fig, words = (boxes.get(k) for k in crops.LOCATE_KEYS)
    amounts = [b for b in (fig, words) if b is not None]
    if micr is not None and amounts:
        return _centre(micr)[1] < min(_centre(b)[1] for b in amounts), "micr"
    if fig is not None and words is not None:
        return _centre(fig)[0] < _centre(words)[0], "amounts"
    return False, None


def reading_rects(boxes, size):
    """{locate key: (crop rectangle, shrink factor) or None} for the fixed reading (brief 07).

    Each amount's crop is kept clear of the model's own box for the other amount with training's
    shrink rule (crops.clear_reading_rect); the MICR crop keeps the full reading margin.
    """
    px = {k: None if b is None else crops.from_thousandths(b, size) for k, b in boxes.items()}
    out = {}
    for k in crops.LOCATE_KEYS:
        if px.get(k) is None:
            out[k] = None
        elif k in crops.OTHER_AMOUNT:
            out[k] = crops.clear_reading_rect(px[k], px.get(crops.OTHER_AMOUNT[k]), size)
        else:
            out[k] = (crops.reading_rect(px[k], size), 1.0)
    return out


def bank_readings(full_text, micr_text):
    """{field: {"whole", "crop", "agree"}}: the whole-photo and MICR-crop readings of the bank numbers.

    agree is True only when both readings give the same non-empty string.
    """
    whole = scoring.parse(full_text) or {}
    crop = (scoring.parse(micr_text) if micr_text is not None else None) or {}
    out = {}
    for name in BANK_FIELDS:
        w, c = whole.get(name), crop.get(name)
        out[name] = {"whole": w, "crop": c, "agree": isinstance(w, str) and bool(w) and w == c}
    return out


def _text(v):
    return isinstance(v, str) and bool(v.strip())


def accept(fields, bank, plain_paper, today=None):
    """(passes, [reasons it does not]) for one check read the fixed way (brief 07).

    A check passes when the routing number passes its check, the whole-photo and crop readings of
    the routing and account numbers agree, the two amounts parse and agree, the date parses, the
    payee is present and the signature is present. Plain-paper checks never pass.
    """
    from training.rules import iso_date, numeric_cents, routing_valid, written_cents

    get = (lambda k: None) if fields is None else fields.get
    why = []
    if plain_paper:
        why.append("plain paper")
    if not routing_valid(get("routing_number")):
        why.append("routing check")
    for name in ("routing_number", "account_number"):
        if not bank[name]["agree"]:
            why.append(f"{name} readings differ")
    fig, words = numeric_cents(get("amount_numeric")), written_cents(get("amount_written"))
    if fig is None or words is None:
        why.append("amount does not parse")
    elif fig != words:
        why.append("amounts disagree")
    if iso_date(get("date"), today) is None:
        why.append("date")
    if not _text(get("payee")):
        why.append("payee")
    if get("signature_present") is not True:
        why.append("signature")
    return not why, why
