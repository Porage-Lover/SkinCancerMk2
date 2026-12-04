from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from backend.core.schemas import (
    ClinicianAssessment,
    ClinicianTier,
    StudyArm,
    StudyStartRequest,
    StudyStartResponse,
    SubmitFinalRequest,
    SubmitFinalResponse,
    SubmitInitialRequest,
    SubmitInitialResponse,
)

ARM_ROTATION: tuple[StudyArm, ...] = (
    StudyArm.ARM1_UNAIDED,
    StudyArm.ARM2_FRONTIER_VLM,
    StudyArm.ARM3_CONFORMAL_ONLY,
    StudyArm.ARM4_FULL_SYSTEM,
)


class StudyConflictError(RuntimeError):
    """Raised on duplicate submissions (HTTP 409)."""


class StudyForbiddenError(RuntimeError):
    """Raised when reveal_ai is attempted out of order or on Arm 1 (HTTP 403)."""


class StudyNotFoundError(RuntimeError):
    """Raised when session or case does not exist (HTTP 404)."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def partition_into_balanced_blocks(
    cases: list[dict[str, Any]],
    n_blocks: int = 3,
) -> list[list[dict[str, Any]]]:
    """Stratified round-robin partitioning balancing malignancy, domain, FST, and modality."""
    ordered = sorted(
        cases,
        key=lambda c: (
            int(c.get("malignancy_binary", 0)),
            str(c.get("anatomical_domain", "")),
            str(c.get("fst_stratum", "")),
            str(c.get("modality", "")),
            str(c.get("case_id", "")),
        ),
    )
    blocks: list[list[dict[str, Any]]] = [[] for _ in range(n_blocks)]
    for idx, case in enumerate(ordered):
        blocks[idx % n_blocks].append(case)
    return blocks


class StudyStore:
    """SQLite WAL state store enforcing Between-Subject Human-First 4-arm reader study."""

    def __init__(self, db_path: Path, cache_dir: Path) -> None:
        self.db_path = Path(db_path)
        self.cache_dir = Path(cache_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS participants (
                    session_id TEXT PRIMARY KEY,
                    participant_code TEXT UNIQUE NOT NULL,
                    clinician_tier TEXT NOT NULL,
                    years_experience INTEGER NOT NULL,
                    uses_dermoscopy INTEGER NOT NULL,
                    assigned_arm TEXT NOT NULL,
                    block_id INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS case_assignments (
                    session_id TEXT NOT NULL,
                    seq_idx INTEGER NOT NULL,
                    case_id TEXT NOT NULL,
                    PRIMARY KEY (session_id, seq_idx),
                    UNIQUE (session_id, case_id),
                    FOREIGN KEY (session_id) REFERENCES participants(session_id)
                );
                CREATE TABLE IF NOT EXISTS trial_responses (
                    session_id TEXT NOT NULL,
                    case_id TEXT NOT NULL,
                    case_opened_at TEXT,
                    initial_submitted_at TEXT,
                    initial_json TEXT,
                    ai_revealed_at TEXT,
                    final_submitted_at TEXT,
                    final_json TEXT,
                    PRIMARY KEY (session_id, case_id),
                    FOREIGN KEY (session_id) REFERENCES participants(session_id)
                );
                """
            )
            conn.commit()

    def _load_master_pool(self) -> list[dict[str, Any]]:
        pool_path = self.cache_dir / "master_pool.json"
        if not pool_path.exists():
            raise StudyNotFoundError(f"Study master pool missing at {pool_path}.")
        return json.loads(pool_path.read_text(encoding="utf-8"))

    def start_session(self, req: StudyStartRequest) -> StudyStartResponse:
        pool = self._load_master_pool()
        blocks = partition_into_balanced_blocks(pool, n_blocks=3)

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM participants WHERE participant_code = ?",
                (req.participant_code,),
            ).fetchone()
            if existing is not None:
                total = conn.execute(
                    "SELECT COUNT(*) FROM case_assignments WHERE session_id = ?",
                    (existing["session_id"],),
                ).fetchone()[0]
                return StudyStartResponse(
                    session_id=str(existing["session_id"]),
                    participant_code=str(existing["participant_code"]),
                    clinician_tier=ClinicianTier(str(existing["clinician_tier"])),
                    assigned_arm=StudyArm(str(existing["assigned_arm"])),
                    block_id=int(existing["block_id"]),
                    total_cases=int(total),
                )

            tier_count = int(
                conn.execute(
                    "SELECT COUNT(*) FROM participants WHERE clinician_tier = ?",
                    (req.clinician_tier.value,),
                ).fetchone()[0]
            )
            assigned_arm = ARM_ROTATION[tier_count % len(ARM_ROTATION)]
            block_id = (tier_count // len(ARM_ROTATION)) % 3
            block_cases = blocks[block_id]
            if not block_cases:
                block_cases = pool
                block_id = 0

            session_id = f"sess_{uuid.uuid4().hex[:12]}"
            conn.execute(
                """
                INSERT INTO participants (
                    session_id, participant_code, clinician_tier, years_experience,
                    uses_dermoscopy, assigned_arm, block_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    req.participant_code,
                    req.clinician_tier.value,
                    req.years_experience,
                    int(req.uses_dermoscopy),
                    assigned_arm.value,
                    block_id,
                    utc_now_iso(),
                ),
            )
            conn.executemany(
                "INSERT INTO case_assignments (session_id, seq_idx, case_id) VALUES (?, ?, ?)",
                [(session_id, seq_idx, str(c["case_id"])) for seq_idx, c in enumerate(block_cases)],
            )
            conn.commit()

        return StudyStartResponse(
            session_id=session_id,
            participant_code=req.participant_code,
            clinician_tier=req.clinician_tier,
            assigned_arm=assigned_arm,
            block_id=block_id,
            total_cases=len(block_cases),
        )

    def _get_participant(self, conn: sqlite3.Connection, session_id: str) -> sqlite3.Row:
        row = conn.execute(
            "SELECT * FROM participants WHERE session_id = ?", (session_id,)
        ).fetchone()
        if row is None:
            raise StudyNotFoundError(f"Unknown session_id: {session_id}")
        return row

    def get_next_case(self, session_id: str) -> dict[str, Any]:
        pool_by_id = {str(c["case_id"]): c for c in self._load_master_pool()}
        with self._connect() as conn:
            participant = self._get_participant(conn, session_id)
            total_cases = int(
                conn.execute(
                    "SELECT COUNT(*) FROM case_assignments WHERE session_id = ?",
                    (session_id,),
                ).fetchone()[0]
            )
            pending = conn.execute(
                """
                SELECT ca.seq_idx, ca.case_id, tr.initial_submitted_at
                FROM case_assignments ca
                LEFT JOIN trial_responses tr
                  ON ca.session_id = tr.session_id AND ca.case_id = tr.case_id
                WHERE ca.session_id = ? AND tr.final_submitted_at IS NULL
                ORDER BY ca.seq_idx ASC
                LIMIT 1
                """,
                (session_id,),
            ).fetchone()

            if pending is None:
                return {
                    "session_id": session_id,
                    "assigned_arm": participant["assigned_arm"],
                    "study_completed": True,
                    "total_cases": total_cases,
                }

            seq_idx = int(pending["seq_idx"])
            case_id = str(pending["case_id"])
            now = utc_now_iso()
            conn.execute(
                """
                INSERT INTO trial_responses (session_id, case_id, case_opened_at)
                VALUES (?, ?, ?)
                ON CONFLICT(session_id, case_id) DO UPDATE SET
                    case_opened_at = COALESCE(trial_responses.case_opened_at, excluded.case_opened_at)
                """,
                (session_id, case_id, now),
            )
            conn.commit()

        case_data = pool_by_id.get(case_id)
        if case_data is None:
            raise StudyNotFoundError(f"Case {case_id} missing from master_pool.json.")

        # Serve blinded image(s) + metadata ONLY (no AI output or ground truth)
        return {
            "session_id": session_id,
            "assigned_arm": str(participant["assigned_arm"]),
            "study_completed": False,
            "seq_idx": seq_idx,
            "total_cases": total_cases,
            "case_id": case_id,
            "phase": "FINAL" if pending["initial_submitted_at"] is not None else "INITIAL",
            "modality": case_data["modality"],
            "anatomical_site": case_data["anatomical_site"],
            "age": case_data.get("age"),
            "sex": case_data.get("sex"),
            "fst_stratum": case_data.get("fst_stratum"),
            "derm_image_base64": case_data.get("derm_image_base64"),
            "clin_image_base64": case_data.get("clin_image_base64"),
        }

    def submit_initial(self, req: SubmitInitialRequest) -> SubmitInitialResponse:
        now = utc_now_iso()
        initial_json = req.assessment.model_dump_json()

        with self._connect() as conn:
            participant = self._get_participant(conn, req.session_id)
            assigned_arm = StudyArm(str(participant["assigned_arm"]))

            assigned = conn.execute(
                "SELECT 1 FROM case_assignments WHERE session_id = ? AND case_id = ?",
                (req.session_id, req.case_id),
            ).fetchone()
            if assigned is None:
                raise StudyNotFoundError(f"Case {req.case_id} is not assigned to session {req.session_id}.")

            existing = conn.execute(
                "SELECT initial_submitted_at FROM trial_responses WHERE session_id = ? AND case_id = ?",
                (req.session_id, req.case_id),
            ).fetchone()
            if existing is not None and existing["initial_submitted_at"] is not None:
                raise StudyConflictError(
                    f"Initial assessment already submitted immutably for {req.case_id}."
                )

            if assigned_arm == StudyArm.ARM1_UNAIDED:
                conn.execute(
                    """
                    INSERT INTO trial_responses (
                        session_id, case_id, case_opened_at, initial_submitted_at,
                        initial_json, final_submitted_at, final_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(session_id, case_id) DO UPDATE SET
                        initial_submitted_at = excluded.initial_submitted_at,
                        initial_json = excluded.initial_json,
                        final_submitted_at = excluded.final_submitted_at,
                        final_json = excluded.final_json
                    """,
                    (req.session_id, req.case_id, now, now, initial_json, now, initial_json),
                )
                conn.commit()
                return SubmitInitialResponse(
                    session_id=req.session_id,
                    case_id=req.case_id,
                    assigned_arm=assigned_arm,
                    auto_completed=True,
                    next_ready=True,
                )

            conn.execute(
                """
                INSERT INTO trial_responses (
                    session_id, case_id, case_opened_at, initial_submitted_at, initial_json
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(session_id, case_id) DO UPDATE SET
                    initial_submitted_at = excluded.initial_submitted_at,
                    initial_json = excluded.initial_json
                """,
                (req.session_id, req.case_id, now, now, initial_json),
            )
            conn.commit()
            return SubmitInitialResponse(
                session_id=req.session_id,
                case_id=req.case_id,
                assigned_arm=assigned_arm,
                auto_completed=False,
                next_ready=False,
            )

    def reveal_ai(self, session_id: str, case_id: str) -> dict[str, Any]:
        with self._connect() as conn:
            participant = self._get_participant(conn, session_id)
            assigned_arm = StudyArm(str(participant["assigned_arm"]))
            if assigned_arm == StudyArm.ARM1_UNAIDED:
                raise StudyForbiddenError("ARM1_UNAIDED participants have no AI reveal step.")

            tr = conn.execute(
                "SELECT initial_submitted_at, ai_revealed_at FROM trial_responses WHERE session_id = ? AND case_id = ?",
                (session_id, case_id),
            ).fetchone()
            if tr is None or tr["initial_submitted_at"] is None:
                raise StudyForbiddenError(
                    "Human-First lock: submit_initial must complete before reveal_ai."
                )

            payload_path = self.cache_dir / case_id / f"{assigned_arm.value}.json"
            if not payload_path.exists():
                raise StudyNotFoundError(f"Precomputed AI cache missing: {payload_path}")
            ai_payload = json.loads(payload_path.read_text(encoding="utf-8"))

            if tr["ai_revealed_at"] is None:
                conn.execute(
                    "UPDATE trial_responses SET ai_revealed_at = ? WHERE session_id = ? AND case_id = ?",
                    (utc_now_iso(), session_id, case_id),
                )
                conn.commit()

        return {
            "session_id": session_id,
            "case_id": case_id,
            "assigned_arm": assigned_arm.value,
            "ai_payload": ai_payload,
        }

    def submit_final(self, req: SubmitFinalRequest) -> SubmitFinalResponse:
        now = utc_now_iso()
        final_json = req.assessment.model_dump_json()

        with self._connect() as conn:
            participant = self._get_participant(conn, req.session_id)
            assigned_arm = StudyArm(str(participant["assigned_arm"]))
            tr = conn.execute(
                "SELECT initial_submitted_at, ai_revealed_at, final_submitted_at "
                "FROM trial_responses WHERE session_id = ? AND case_id = ?",
                (req.session_id, req.case_id),
            ).fetchone()
            if tr is None or tr["initial_submitted_at"] is None:
                raise StudyForbiddenError("Cannot submit final assessment before initial assessment.")
            if assigned_arm != StudyArm.ARM1_UNAIDED and tr["ai_revealed_at"] is None:
                raise StudyForbiddenError(
                    "Must reveal AI output before submitting final assessment in AI-assisted arms."
                )
            if tr["final_submitted_at"] is not None:
                raise StudyConflictError(f"Final assessment already submitted for {req.case_id}.")

            conn.execute(
                "UPDATE trial_responses SET final_submitted_at = ?, final_json = ? WHERE session_id = ? AND case_id = ?",
                (now, final_json, req.session_id, req.case_id),
            )
            conn.commit()

            next_row = conn.execute(
                """
                SELECT ca.seq_idx
                FROM case_assignments ca
                LEFT JOIN trial_responses tr
                  ON ca.session_id = tr.session_id AND ca.case_id = tr.case_id
                WHERE ca.session_id = ? AND tr.final_submitted_at IS NULL
                ORDER BY ca.seq_idx ASC
                LIMIT 1
                """,
                (req.session_id,),
            ).fetchone()

        return SubmitFinalResponse(
            session_id=req.session_id,
            case_id=req.case_id,
            next_seq_idx=int(next_row["seq_idx"]) if next_row is not None else None,
            study_completed=(next_row is None),
        )
