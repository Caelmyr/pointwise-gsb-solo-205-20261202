"""Persistent captures and immutable recalculable review records."""

from contextlib import contextmanager, closing
from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile
from uuid import uuid4

import numpy as np

from .frame import Frame, Scene, pack_frame, unpack_frame
from .patrol import unpack_footprint
from .values import InputError, now_iso, record_id, text_value


SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS workspace(
  id TEXT PRIMARY KEY, title TEXT NOT NULL, location TEXT NOT NULL,
  created_at TEXT NOT NULL, tags TEXT NOT NULL DEFAULT '[]', source TEXT UNIQUE,
  revision INTEGER NOT NULL DEFAULT 1, updated_at TEXT
);
CREATE TABLE IF NOT EXISTS capture(
  id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL REFERENCES workspace(id),
  frame_hash TEXT NOT NULL, metadata TEXT NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL,
  detector_count INTEGER NOT NULL, visible INTEGER NOT NULL, created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS captures_by_workspace ON capture(workspace_id);
CREATE TABLE IF NOT EXISTS result(
  id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL REFERENCES workspace(id),
  operation TEXT NOT NULL, captures TEXT NOT NULL, params TEXT NOT NULL,
  report TEXT NOT NULL, array_hash TEXT NOT NULL, created_at TEXT NOT NULL,
  source TEXT, fingerprint TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS results_by_workspace ON result(workspace_id);
CREATE TABLE IF NOT EXISTS review(
  id TEXT PRIMARY KEY, result_id TEXT NOT NULL REFERENCES result(id),
  previous TEXT, status TEXT NOT NULL, reviewer TEXT NOT NULL, note TEXT NOT NULL,
  recorded_at TEXT NOT NULL, revision INTEGER NOT NULL, UNIQUE(result_id, revision)
);
CREATE TABLE IF NOT EXISTS spot(
  id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL REFERENCES workspace(id),
  capture_id TEXT NOT NULL REFERENCES capture(id), title TEXT NOT NULL, notes TEXT NOT NULL,
  x INTEGER NOT NULL, y INTEGER NOT NULL, diameter INTEGER NOT NULL, observed TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS spots_by_capture ON spot(capture_id);
CREATE TABLE IF NOT EXISTS patrol(
  id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL REFERENCES workspace(id),
  plan_capture_id TEXT NOT NULL REFERENCES capture(id),
  strategy TEXT NOT NULL, params TEXT NOT NULL, plan TEXT NOT NULL,
  plan_arrays_hash TEXT NOT NULL, status TEXT NOT NULL,
  walked TEXT, footprint_hash TEXT, return_plan TEXT,
  revision INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS patrols_by_workspace ON patrol(workspace_id);
CREATE TABLE IF NOT EXISTS patrol_event(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  patrol_id TEXT NOT NULL REFERENCES patrol(id),
  workspace_id TEXT NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS events_by_patrol ON patrol_event(patrol_id);
"""


class MissingRecord(KeyError):
    """The requested workspace, capture or evidence record does not exist."""


class StaleRecord(RuntimeError):
    """A second window revised a mutable record before this operation."""


class BrokenEvidence(OSError):
    """Evidence could not be independently verified."""


OPERATIONS_RESULT_LIMIT = 96
CAPTURE_LIMIT = 36
SPOT_LIMIT = 200
WORKSPACE_LIMIT = 100
PATROL_LIMIT = 24
PATROL_EVENT_LIMIT = 200
FRAME_BLOB_LIMIT = 42 * 1024**2
RESULT_BLOB_LIMIT = 35 * 1024**2


def json_text(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def hash_data(data):
    return sha256(data).hexdigest()


def reference_hash(operation, source, params, report, array_hash):
    return hash_data(json_text({
        "operation": operation,
        "source": source,
        "parameters": params,
        "report": report,
        "measurements": array_hash,
    }).encode("utf-8"))


class BlobDepot:
    """Range-limited, content-addressed evidence objects."""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, digest):
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise BrokenEvidence("The stored evidence hash is not a SHA-256 digest.")
        return self.root / digest[:2] / digest[2:]

    def put(self, data, max_bytes):
        if not 0 < len(data) <= max_bytes:
            raise InputError("The accumulated evidence exceeds the saved result size limit.")
        digest = hash_data(data)
        target = self.path_for(digest)
        target.parent.mkdir(exist_ok=True)
        if target.exists():
            if self.read(digest, max_bytes) != data:
                raise BrokenEvidence("A stored object with this hash already exists with different data.")
            return digest
        try:
            with NamedTemporaryFile(dir=target.parent, prefix=".atomic-", delete=False) as stream:
                pending = Path(stream.name)
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(pending, target)
        finally:
            if "pending" in locals():
                pending.unlink(missing_ok=True)
        return digest

    def read(self, digest, max_bytes):
        path = self.path_for(digest)
        try:
            with path.open("rb") as stream:
                if path.stat().st_size > max_bytes:
                    raise BrokenEvidence("The saved evidence is larger than expected.")
                data = stream.read(max_bytes + 1)
        except FileNotFoundError as exc:
            raise BrokenEvidence("A referenced evidence object is missing.") from exc
        if len(data) > max_bytes or hash_data(data) != digest:
            raise BrokenEvidence("The evidence no longer matches its recorded content hash.")
        return data


@dataclass(frozen=True)
class CaptureHandle:
    id: str
    workspace_id: str
    frame_hash: str
    measurement: Scene
    height: int
    width: int
    valid_count: int
    has_colour: bool
    created_at: str

    def public(self):
        item = asdict(self)
        item["measurement"] = self.measurement.payload()
        item["valid_fraction"] = round(self.valid_count / (self.width * self.height), 5)
        return item

    def binding(self):
        # Capture metadata binds scale and recorded scene conditions.
        return {"id": self.id, "frame_hash": self.frame_hash, "measurement_hash": hash_data(json_text(self.measurement.payload()).encode())}


@dataclass(frozen=True)
class ResultHandle:
    id: str
    workspace_id: str
    operation: str
    captures: list
    params: dict
    report: dict
    array_hash: str
    created_at: str
    source: list
    fingerprint: str

    def public(self):
        detail = self.report
        return {
            "id": self.id,
            "workspace_id": self.workspace_id,
            "operation": self.operation,
            "title": detail.get("title", self.operation),
            "captures": self.captures,
            "params": self.params,
            "report": self.report,
            "array_hash": self.array_hash,
            "created_at": self.created_at,
            "source": self.source,
            "fingerprint": self.fingerprint,
        }


def _from_capture(row):
    return CaptureHandle(
        row["id"], row["workspace_id"], row["frame_hash"], Scene(**json.loads(row["metadata"])),
        row["height"], row["width"], row["detector_count"], bool(row["visible"]), row["created_at"],
    )


def _from_result(row):
    return ResultHandle(
        row["id"], row["workspace_id"], row["operation"], json.loads(row["captures"]), json.loads(row["params"]),
        json.loads(row["report"]), row["array_hash"], row["created_at"], json.loads(row["source"]), row["fingerprint"],
    )


@dataclass(frozen=True)
class PatrolRecord:
    id: str
    workspace_id: str
    plan_capture_id: str
    strategy: str
    params: dict
    plan: dict
    plan_arrays_hash: str
    status: str
    walked: dict | None
    footprint_hash: str | None
    return_plan: dict | None
    revision: int
    created_at: str
    updated_at: str

    def public(self):
        return {
            "id": self.id,
            "workspace_id": self.workspace_id,
            "plan_capture_id": self.plan_capture_id,
            "strategy": self.strategy,
            "status": self.status,
            "params": self.params,
            "plan": self.plan,
            "walked": self.walked,
            "return_plan": self.return_plan,
            "has_footprint": self.footprint_hash is not None,
            "revision": self.revision,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


def _from_patrol(row):
    return PatrolRecord(
        row["id"], row["workspace_id"], row["plan_capture_id"], row["strategy"],
        json.loads(row["params"]), json.loads(row["plan"]), row["plan_arrays_hash"], row["status"],
        json.loads(row["walked"]) if row["walked"] is not None else None,
        row["footprint_hash"],
        json.loads(row["return_plan"]) if row["return_plan"] is not None else None,
        row["revision"], row["created_at"], row["updated_at"],
    )


def _workspace_public(row):
    exported = dict(row)
    exported["tags"] = json.loads(exported["tags"])
    return exported


def pack_arrays(arrays):
    if not isinstance(arrays, dict) or not {"main", "support"} <= arrays.keys():
        raise BrokenEvidence("The operation did not return scalar data and support planes.")
    if len(arrays) > 18:
        raise BrokenEvidence("The saved operation contains too many arrays.")
    clean = {}
    shape = np.asarray(arrays["main"]).shape
    if len(shape) != 2 or np.asarray(arrays["support"]).shape != shape:
        raise BrokenEvidence("The operation did not return matched image-sized planes.")
    for key, item in arrays.items():
        plane = np.asarray(item)
        if not key.isascii() or not key.replace("_", "").isalnum() or plane.shape != shape:
            raise BrokenEvidence("A saved plane has an unexpected name or size.")
        if np.issubdtype(plane.dtype, np.bool_):
            clean[key] = plane
        elif np.issubdtype(plane.dtype, np.floating):
            clean[key] = plane.astype(np.float32)
        elif np.issubdtype(plane.dtype, np.signedinteger):
            clean[key] = plane.astype(np.int32)
        else:
            raise BrokenEvidence("A saved plane does not contain numeric or support data.")
    output = BytesIO()
    np.savez_compressed(output, **clean)
    return output.getvalue()


def unpack_arrays(data):
    try:
        with np.load(BytesIO(data), allow_pickle=False) as stored:
            return {key: stored[key] for key in stored.files}
    except (ValueError, KeyError, OSError) as exc:
        raise BrokenEvidence("The saved result planes are unreadable.") from exc


class WorkspaceStore:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = self.root / "survey.sqlite3"
        self.blobs = BlobDepot(self.root / "blobs")
        with closing(self.connect()) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)

    def connect(self):
        connection = sqlite3.connect(self.db, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    @contextmanager
    def transaction(self):
        with closing(self.connect()) as conn:
            try:
                conn.execute("BEGIN IMMEDIATE")
                yield conn
                conn.commit()
            except BaseException:
                conn.rollback()
                raise

    def workspaces(self):
        with closing(self.connect()) as conn:
            rows = conn.execute(
                "SELECT w.*, (SELECT count(*) FROM capture WHERE workspace_id=w.id) capture_count, "
                "(SELECT count(*) FROM result WHERE workspace_id=w.id) result_count "
                "FROM workspace w ORDER BY w.created_at DESC,w.id"
            ).fetchall()
        return [_workspace_public(row) for row in rows]

    def find_workspace(self, workspace_id):
        key = record_id(workspace_id, "survey")
        with closing(self.connect()) as conn:
            row = conn.execute("SELECT * FROM workspace WHERE id=?", (key,)).fetchone()
        if row is None:
            raise MissingRecord("The survey no longer exists.")
        return _workspace_public(row)

    def create_workspace(self, title, location):
        title = text_value(title, "Survey name", 100)
        location = text_value(location, "Survey location", 150, required=False)
        key = uuid4().hex
        stamp = now_iso()
        with self.transaction() as conn:
            self._create_workspace(conn, key, title, location, stamp)
        return self.find_workspace(key)

    @staticmethod
    def _create_workspace(conn, key, title, location, stamp, source=None):
        if conn.execute("SELECT count(*) FROM workspace").fetchone()[0] >= WORKSPACE_LIMIT:
            raise InputError("The data volume has reached its survey limit.")
        conn.execute(
            "INSERT INTO workspace (id,title,location,created_at,source,updated_at) VALUES (?,?,?,?,?,?)",
            (key, title, location, stamp, source, stamp),
        )

    def update_workspace(self, workspace_id, title, location, tags, expected):
        key = record_id(workspace_id, "survey")
        stamp = now_iso()
        with self.transaction() as conn:
            cursor = conn.execute(
                "UPDATE workspace SET title=?,location=?,tags=?,updated_at=?,revision=revision+1 WHERE id=? AND revision=?",
                (title, location, json_text(tags), stamp, key, expected),
            )
            if not cursor.rowcount:
                if not conn.execute("SELECT 1 FROM workspace WHERE id=?", (key,)).fetchone():
                    raise MissingRecord("The survey no longer exists.")
                raise StaleRecord("The survey summary has changed. Reload before updating it.")
        return self.find_workspace(key)

    def create_demo(self, source, title, location, frames):
        with closing(self.connect()) as conn:
            existing = conn.execute("SELECT id FROM workspace WHERE source=?", (source,)).fetchone()
        if existing is not None:
            return self.find_workspace(existing["id"])
        key = uuid4().hex
        stamp = now_iso()
        captures = [self._capture_fields(key, frame) for frame in frames]
        with self.transaction() as conn:
            row = conn.execute("SELECT id FROM workspace WHERE source=?", (source,)).fetchone()
            if row is not None:
                key = row["id"]
            else:
                self._create_workspace(conn, key, title, location, stamp, source)
                conn.executemany("INSERT INTO capture VALUES (?,?,?,?,?,?,?,?,?)", captures)
        return self.find_workspace(key)

    def list_captures(self, workspace_id):
        key = record_id(workspace_id, "survey")
        self.find_workspace(key)
        with closing(self.connect()) as conn:
            rows = conn.execute("SELECT * FROM capture WHERE workspace_id=?", (key,)).fetchall()
        captures = [_from_capture(row) for row in rows]
        return sorted(captures, key=lambda capture: (capture.measurement.captured_at, capture.id))

    def find_capture(self, capture_id, workspace_id=None):
        key = record_id(capture_id, "capture")
        with closing(self.connect()) as conn:
            row = conn.execute("SELECT * FROM capture WHERE id=?", (key,)).fetchone()
        if row is None or (workspace_id is not None and row["workspace_id"] != workspace_id):
            raise MissingRecord("This capture does not belong to the active survey.")
        return _from_capture(row)

    def _capture_fields(self, workspace, frame):
        output = BytesIO()
        pack_frame(frame, output)
        digest = self.blobs.put(output.getvalue(), FRAME_BLOB_LIMIT)
        return (
            uuid4().hex, workspace, digest, json_text(frame.metadata.payload()), frame.shape[1], frame.shape[0],
            int(frame.valid.sum()), True, now_iso(),
        )

    def add_capture(self, workspace_id, frame):
        key = record_id(workspace_id, "survey")
        self.find_workspace(key)
        values = self._capture_fields(key, frame)
        with self.transaction() as conn:
            count = conn.execute("SELECT count(*) FROM capture WHERE workspace_id=?", (key,)).fetchone()[0]
            if count >= CAPTURE_LIMIT:
                raise InputError("This survey has reached its capture limit.")
            conn.execute("INSERT INTO capture VALUES (?,?,?,?,?,?,?,?,?)", values)
        return self.find_capture(values[0])

    def load_frame(self, capture):
        data = self.blobs.read(capture.frame_hash, FRAME_BLOB_LIMIT)
        frame = unpack_frame(BytesIO(data), capture.measurement)
        if (capture.height, capture.width) != frame.shape or int(frame.valid.sum()) != capture.valid_count:
            raise BrokenEvidence("Stored capture and recorded image support disagree.")
        return frame

    def copy_with_scale(self, capture_id, measurement):
        capture = self.find_capture(capture_id)
        updated = self.load_frame(capture).with_measurement(measurement)
        return self.add_capture(capture.workspace_id, updated)

    def list_results(self, workspace_id):
        key = record_id(workspace_id, "survey")
        self.find_workspace(key)
        with closing(self.connect()) as conn:
            rows = conn.execute("SELECT * FROM result WHERE workspace_id=? ORDER BY created_at DESC,id", (key,)).fetchall()
            decisions = conn.execute(
                "SELECT review.* FROM review JOIN result ON result.id=review.result_id "
                "WHERE result.workspace_id=? ORDER BY review.revision",
                (key,),
            ).fetchall()
        by_result = {record["result_id"]: dict(record) for record in decisions}
        return [dict(_from_result(row).public(), review=by_result.get(row["id"])) for row in rows]

    def find_result(self, result_id):
        key = record_id(result_id, "result")
        with closing(self.connect()) as conn:
            row = conn.execute("SELECT * FROM result WHERE id=?", (key,)).fetchone()
        if row is None:
            raise MissingRecord("The result no longer exists.")
        return _from_result(row)

    def create_result(self, workspace_id, operation, handles, params, report, arrays):
        key = record_id(workspace_id, "survey")
        captures = [handle.id for handle in handles]
        source = [handle.binding() for handle in handles]
        data = pack_arrays(arrays)
        array_hash = self.blobs.put(data, RESULT_BLOB_LIMIT)
        fingerprint = reference_hash(operation, source, params, report, array_hash)
        work = (uuid4().hex, key, operation, json_text(captures), json_text(params), json_text(report),
                array_hash, now_iso(), json_text(source), fingerprint)
        with self.transaction() as conn:
            count = conn.execute("SELECT count(*) FROM result WHERE workspace_id=?", (key,)).fetchone()[0]
            if count >= OPERATIONS_RESULT_LIMIT:
                raise InputError("This survey has reached its saved result limit.")
            conn.execute("INSERT INTO result VALUES (?,?,?,?,?,?,?,?,?,?)", work)
        return self.find_result(work[0])

    def load_result_arrays(self, result):
        data = self.blobs.read(result.array_hash, RESULT_BLOB_LIMIT)
        arrays = unpack_arrays(data)
        if not {"main", "support"} <= arrays.keys() or arrays["main"].shape != arrays["support"].shape:
            raise BrokenEvidence("Stored result support does not match its measurement grid.")
        return arrays

    def spot_readings(self, capture_id):
        capture = self.find_capture(capture_id)
        with closing(self.connect()) as conn:
            rows = conn.execute("SELECT * FROM spot WHERE capture_id=? ORDER BY created_at DESC,id", (capture.id,)).fetchall()
        return [dict(row, observed=json.loads(row["observed"])) for row in rows]

    def add_spot(self, capture, title, notes, observed):
        identity = uuid4().hex
        with self.transaction() as conn:
            count = conn.execute("SELECT count(*) FROM spot WHERE workspace_id=?", (capture.workspace_id,)).fetchone()[0]
            if count >= SPOT_LIMIT:
                raise InputError("This survey has reached its spot reading limit.")
            conn.execute(
                "INSERT INTO spot VALUES (?,?,?,?,?,?,?,?,?,?)",
                (identity, capture.workspace_id, capture.id, title, notes, observed["x"], observed["y"],
                 observed["aperture_radius"], json_text(observed), now_iso()),
            )
        return next(item for item in self.spot_readings(capture.id) if item["id"] == identity)

    def verify_result_sources(self, result):
        handles = [self.find_capture(capture_id, result.workspace_id) for capture_id in result.captures]
        if [handle.binding() for handle in handles] != result.source:
            raise BrokenEvidence("The stored result no longer matches the recorded capture inputs.")
        fingerprint = reference_hash(result.operation, result.source, result.params, result.report, result.array_hash)
        if result.fingerprint != fingerprint:
            raise BrokenEvidence("The saved result metadata differs from its comparison fingerprint.")
        return handles

    def review_history(self, result_id):
        result = self.find_result(result_id)
        with closing(self.connect()) as conn:
            rows = conn.execute("SELECT * FROM review WHERE result_id=? ORDER BY revision", (result.id,)).fetchall()
        return [dict(row) for row in rows]

    def create_patrol(self, workspace_id, capture, spec_payload, report, arrays):
        key = record_id(workspace_id, "survey")
        self.find_workspace(key)
        array_hash = self.blobs.put(pack_arrays(arrays), RESULT_BLOB_LIMIT)
        identity = uuid4().hex
        stamp = now_iso()
        with self.transaction() as conn:
            count = conn.execute("SELECT count(*) FROM patrol WHERE workspace_id=?", (key,)).fetchone()[0]
            if count >= PATROL_LIMIT:
                raise InputError("This survey has reached its patrol job limit.")
            conn.execute(
                "INSERT INTO patrol VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (identity, key, capture.id, spec_payload["strategy"], json_text(spec_payload), json_text(report),
                 array_hash, "planned", None, None, None, 1, stamp, stamp),
            )
            self._patrol_event(conn, identity, key, "planned", {
                "capture": capture.binding(),
                "strategy": spec_payload["strategy"],
                "statistics": report["statistics"],
            }, stamp)
        return self.find_patrol(identity)

    @staticmethod
    def _patrol_event(conn, patrol_id, workspace_id, kind, payload, stamp):
        count = conn.execute("SELECT count(*) FROM patrol_event WHERE patrol_id=?", (patrol_id,)).fetchone()[0]
        if count >= PATROL_EVENT_LIMIT:
            raise InputError("This patrol job has reached its event limit.")
        conn.execute(
            "INSERT INTO patrol_event(patrol_id,workspace_id,kind,payload,created_at) VALUES (?,?,?,?,?)",
            (patrol_id, workspace_id, kind, json_text(payload), stamp),
        )

    def find_patrol(self, patrol_id):
        key = record_id(patrol_id, "patrol")
        with closing(self.connect()) as conn:
            row = conn.execute("SELECT * FROM patrol WHERE id=?", (key,)).fetchone()
        if row is None:
            raise MissingRecord("The patrol job no longer exists.")
        return _from_patrol(row)

    def list_patrols(self, workspace_id):
        key = record_id(workspace_id, "survey")
        self.find_workspace(key)
        with closing(self.connect()) as conn:
            rows = conn.execute("SELECT * FROM patrol WHERE workspace_id=? ORDER BY created_at DESC,id", (key,)).fetchall()
        return [_from_patrol(row).public() for row in rows]

    def patrol_events(self, patrol_id):
        patrol = self.find_patrol(patrol_id)
        with closing(self.connect()) as conn:
            rows = conn.execute("SELECT * FROM patrol_event WHERE patrol_id=? ORDER BY id", (patrol.id,)).fetchall()
        return [dict(row, payload=json.loads(row["payload"])) for row in rows]

    def _patrol_row(self, conn, patrol, expected):
        row = conn.execute("SELECT status, revision FROM patrol WHERE id=?", (patrol.id,)).fetchone()
        if row is None:
            raise MissingRecord("The patrol job no longer exists.")
        if row["revision"] != expected:
            raise StaleRecord("The patrol job changed. Reload it before this step.")
        return row

    def confirm_patrol_outbound(self, patrol_id, expected, walked_payload, footprint_data):
        patrol = self.find_patrol(patrol_id)
        footprint_hash = self.blobs.put(footprint_data, RESULT_BLOB_LIMIT)
        stamp = now_iso()
        with self.transaction() as conn:
            row = self._patrol_row(conn, patrol, expected)
            if row["status"] != "planned":
                raise InputError("The outbound leg is already confirmed for this patrol job.")
            conn.execute(
                "UPDATE patrol SET status='outbound_confirmed', walked=?, footprint_hash=?, "
                "revision=revision+1, updated_at=? WHERE id=? AND revision=?",
                (json_text(walked_payload), footprint_hash, stamp, patrol.id, expected),
            )
            self._patrol_event(conn, patrol.id, patrol.workspace_id, "outbound_confirmed",
                               {"walked": walked_payload}, stamp)
        return self.find_patrol(patrol.id)

    def record_patrol_return(self, patrol_id, expected, capture, decision, status):
        patrol = self.find_patrol(patrol_id)
        stamp = now_iso()
        with self.transaction() as conn:
            row = self._patrol_row(conn, patrol, expected)
            if row["status"] not in ("outbound_confirmed", "return_ready", "awaiting_retake"):
                raise InputError("Confirm the walked outbound line before evaluating a return.")
            conn.execute(
                "UPDATE patrol SET status=?, return_plan=?, revision=revision+1, updated_at=? "
                "WHERE id=? AND revision=?",
                (status, json_text(decision), stamp, patrol.id, expected),
            )
            self._patrol_event(conn, patrol.id, patrol.workspace_id, "return_evaluated",
                               {"capture": capture.binding(), "decision": decision}, stamp)
        return self.find_patrol(patrol.id)

    def load_patrol_arrays(self, patrol):
        data = self.blobs.read(patrol.plan_arrays_hash, RESULT_BLOB_LIMIT)
        return unpack_arrays(data)

    def load_patrol_footprint(self, patrol):
        if patrol.footprint_hash is None:
            raise MissingRecord("The patrol job has no photographed footprint yet.")
        data = self.blobs.read(patrol.footprint_hash, RESULT_BLOB_LIMIT)
        try:
            return unpack_footprint(data)
        except OSError as exc:
            raise BrokenEvidence(str(exc)) from exc
