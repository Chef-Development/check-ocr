// Where readings and deposits are kept (brief 11, decision 7). The company replaces this store with
// its own: the server only calls the methods below.
import { mkdir, writeFile, rename, appendFile, rm } from 'node:fs/promises';
import { randomUUID, randomBytes } from 'node:crypto';
import path from 'node:path';

// The readings /api/read made, in memory, by an id the server chooses. A reading expires after
// ttlMs; past `limit` readings the oldest is dropped. A reading that became a deposit is removed, so
// one reading makes at most one deposit.
export function readingStore({ ttlMs = 30 * 60_000, limit = 100, now = () => Date.now() } = {}) {
  const readings = new Map();
  const sweep = () => {
    for (const [id, r] of readings) if (now() - r.created >= ttlMs) readings.delete(id);
  };
  return {
    add(entry) {
      sweep();
      while (readings.size >= limit) readings.delete(readings.keys().next().value);
      const id = randomUUID();
      const created = now();
      readings.set(id, { ...entry, id, created });
      return { id, expires: new Date(created + ttlMs).toISOString() };
    },
    get(id) {
      sweep();
      return typeof id === 'string' ? readings.get(id) ?? null : null;
    },
    remove(id) {
      readings.delete(id);
    },
  };
}

const EXTENSIONS = { 'image/jpeg': 'jpg', 'image/png': 'png', 'image/webp': 'webp' };

// The reading as it is kept with a deposit: without the crop images or the photo.
export function readingForRecord(reading) {
  const { photo, ...rest } = reading;
  return {
    ...rest,
    crops: Object.fromEntries(Object.entries(reading.crops ?? {}).map(([task, c]) => {
      const { image, ...kept } = c;
      return [task, kept];
    })),
  };
}

// One folder per deposit under dir, plus dir/index.jsonl with a line per deposit. A folder is
// written in full under a temporary name, then renamed, then the index line is added.
export function depositStore(dir) {
  return {
    dir,
    async save({ readingId, photo, reading, form, result, time = new Date() }) {
      await mkdir(dir, { recursive: true });
      const stamp = time.toISOString().replace(/[-:]/g, '').replace(/\.\d+Z$/, 'Z').replace('T', '-');
      const id = `${stamp}-${randomBytes(4).toString('hex')}`;
      const tmp = path.join(dir, `.${id}.tmp`);
      const photoFile = `photo.${EXTENSIONS[photo.type] ?? 'bin'}`;
      const record = {
        id,
        status: result.status,
        time: time.toISOString(),
        adapter: reading.model ?? null,
        reading_id: readingId,
        photo: photoFile,
        photo_turned_by_exif: reading.orientation?.applied ?? false,
        submitted: result.values,
        normalized: result.normalized,
        edits: result.edits,
        flags: result.flags.map(({ code, field, text, confirmed }) => ({ code, field, text, confirmed })),
        form_start: form,
        reader: { decision: reading.decision, reasons: reading.reasons },
      };
      try {
        await mkdir(tmp);
        await writeFile(path.join(tmp, photoFile), photo.bytes);
        await writeFile(path.join(tmp, 'reading.json'), `${JSON.stringify(readingForRecord(reading), null, 1)}\n`);
        await writeFile(path.join(tmp, 'deposit.json'), `${JSON.stringify(record, null, 1)}\n`);
        await rename(tmp, path.join(dir, id));
      } catch (err) {
        await rm(tmp, { recursive: true, force: true });
        throw err;
      }
      const line = {
        id, time: record.time, status: record.status, amount_cents: result.normalized.amount_cents,
        flags: record.flags.map((f) => f.code), edited: result.edits.map((e) => e.field), adapter: record.adapter,
      };
      await appendFile(path.join(dir, 'index.jsonl'), `${JSON.stringify(line)}\n`);
      return { id, folder: path.join(dir, id), record };
    },
  };
}
