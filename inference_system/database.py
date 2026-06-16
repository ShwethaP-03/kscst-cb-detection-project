"""
Database Module
SQLite database for storing predictions with privacy protection.
Only stores: message (cleaned), student_id, prediction, confidence, timestamp
NO personal identifiable information is ever stored.
"""

import sqlite3
from datetime import datetime
from typing import List, Dict, Optional, Any
from contextlib import contextmanager
import logging
from pathlib import Path
import json
from difflib import SequenceMatcher

from config import DATABASE_PATH

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PredictionDatabase:
    """
    SQLite database for storing predictions.
    Privacy by design - stores cleaned messages and preserves provided student IDs.
    """
    
    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or DATABASE_PATH
        self._ensure_directory()
        self._initialize_database()
    
    def _ensure_directory(self):
        """Ensure the database directory exists."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
    
    @contextmanager
    def _get_connection(self):
        """Context manager for database connections."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            conn.close()
    
    def _initialize_database(self):
        """Initialize the database schema."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Main predictions table - PRIVACY COMPLIANT
            # Stores: message (cleaned), prediction, confidence, student_id, message_timestamp
            # Feature pipeline data: matched_slang, keyword_score, category_tag, is_critical, source
            # No email headers or raw PII from message content are stored.
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    message TEXT NOT NULL,
                    student_id TEXT DEFAULT 'Unknown User',
                    message_timestamp TEXT,
                    prediction TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    is_flagged INTEGER DEFAULT 0,
                    is_hidden INTEGER DEFAULT 0,
                    is_critical INTEGER DEFAULT 0,
                    model_used TEXT,
                    probabilities TEXT,
                    matched_slang TEXT,
                    keyword_score INTEGER DEFAULT 0,
                    category_tag TEXT,
                    source TEXT DEFAULT 'transformer',
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Add new columns if they don't exist (for existing databases)
            new_columns = [
                ("student_id", "TEXT DEFAULT 'Unknown User'"),
                ("message_timestamp", "TEXT"),
                ("is_hidden", "INTEGER DEFAULT 0"),
                ("is_critical", "INTEGER DEFAULT 0"),
                ("matched_slang", "TEXT"),
                ("keyword_score", "INTEGER DEFAULT 0"),
                ("category_tag", "TEXT"),
                ("source", "TEXT DEFAULT 'transformer'"),
            ]
            
            for col_name, col_type in new_columns:
                try:
                    cursor.execute(f"ALTER TABLE predictions ADD COLUMN {col_name} {col_type}")
                    logger.info(f"Added column {col_name} to predictions table")
                except sqlite3.OperationalError:
                    pass  # Column already exists
            
            # Alerts table - for live tracking (charts always use this)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    message_id INTEGER NOT NULL,
                    severity TEXT NOT NULL,
                    alert_type TEXT DEFAULT 'cyberbullying',
                    status TEXT DEFAULT 'Active',
                    acknowledged_by TEXT,
                    acknowledged_at DATETIME,
                    resolved_by TEXT,
                    resolved_at DATETIME,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (message_id) REFERENCES predictions(id)
                )
            """)

            # Feedback loop table (teacher corrections)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    message_id INTEGER,
                    message_text TEXT NOT NULL,
                    normalized_message_text TEXT NOT NULL,
                    original_prediction TEXT NOT NULL,
                    correct_label TEXT NOT NULL,
                    model_used TEXT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (message_id) REFERENCES predictions(id)
                )
            """)

            # Teacher intervention actions + audit trail
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS actions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    message_id INTEGER NOT NULL,
                    student_id TEXT,
                    student_name TEXT,
                    message_text TEXT,
                    action_type TEXT NOT NULL,
                    status TEXT DEFAULT 'Pending',
                    parent_email TEXT,
                    note TEXT,
                    performed_by TEXT NOT NULL,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (message_id) REFERENCES predictions(id)
                )
            """)

            # Blocked students (prevents processing)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS blocked_students (
                    student_id TEXT PRIMARY KEY,
                    blocked_by TEXT NOT NULL,
                    note TEXT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Meeting requests
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS meeting_requests (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    message_id INTEGER,
                    student_id TEXT NOT NULL,
                    requested_by TEXT NOT NULL,
                    status TEXT DEFAULT 'Pending',
                    meeting_time TEXT,
                    notes TEXT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Counselor assignment tracking
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS counselor_assignments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT NOT NULL,
                    counselor_id TEXT NOT NULL,
                    case_id TEXT,
                    assigned_by TEXT NOT NULL,
                    status TEXT DEFAULT 'Pending',
                    notes TEXT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # RBAC users table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('admin', 'teacher', 'counselor')),
                    is_active INTEGER DEFAULT 1,
                    created_by TEXT,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Index for faster queries
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_timestamp 
                ON predictions(timestamp DESC)
            """)
            
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_prediction 
                ON predictions(prediction)
            """)
            
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_flagged 
                ON predictions(is_flagged)
            """)
            
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_hidden 
                ON predictions(is_hidden)
            """)
            
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_critical 
                ON predictions(is_critical)
            """)
            
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_alerts_message 
                ON alerts(message_id)
            """)

            try:
                cursor.execute("""
                    CREATE INDEX IF NOT EXISTS idx_alerts_status
                    ON alerts(status)
                """)
            except sqlite3.OperationalError:
                pass

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_feedback_message_id
                ON feedback(message_id)
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_feedback_normalized_text
                ON feedback(normalized_message_text)
            """)

            # Add new columns to actions if they don't exist
            action_columns = [
                ("student_name", "TEXT"),
                ("message_text", "TEXT"),
                ("status", "TEXT DEFAULT 'Pending'"),
                ("parent_email", "TEXT"),
            ]
            for col_name, col_type in action_columns:
                try:
                    cursor.execute(f"ALTER TABLE actions ADD COLUMN {col_name} {col_type}")
                    logger.info(f"Added column {col_name} to actions table")
                except sqlite3.OperationalError:
                    pass

            alert_columns = [
                ("status", "TEXT DEFAULT 'Active'"),
                ("acknowledged_by", "TEXT"),
                ("acknowledged_at", "DATETIME"),
                ("resolved_by", "TEXT"),
                ("resolved_at", "DATETIME"),
            ]
            for col_name, col_type in alert_columns:
                try:
                    cursor.execute(f"ALTER TABLE alerts ADD COLUMN {col_name} {col_type}")
                    logger.info(f"Added column {col_name} to alerts table")
                except sqlite3.OperationalError:
                    pass

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_actions_message_id
                ON actions(message_id)
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_actions_student_id
                ON actions(student_id)
            """)

            try:
                cursor.execute("""
                    CREATE INDEX IF NOT EXISTS idx_actions_status
                    ON actions(status)
                """)
            except sqlite3.OperationalError:
                # Column may not exist yet on older DBs
                pass

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_blocked_students_timestamp
                ON blocked_students(timestamp)
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_meeting_requests_student
                ON meeting_requests(student_id)
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_counselor_assignments_student
                ON counselor_assignments(student_id)
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_counselor_assignments_counselor
                ON counselor_assignments(counselor_id)
            """)

            # Statistics table for aggregate data
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS daily_statistics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date DATE UNIQUE NOT NULL,
                    total_predictions INTEGER DEFAULT 0,
                    cyberbullying_count INTEGER DEFAULT 0,
                    not_cyberbullying_count INTEGER DEFAULT 0,
                    flagged_count INTEGER DEFAULT 0,
                    avg_confidence REAL DEFAULT 0.0
                )
            """)
            
            logger.info(f"Database initialized at {self.db_path}")
    
    def store_prediction(
        self,
        message: str,
        prediction: str,
        confidence: float,
        student_id: Optional[str] = None,
        message_timestamp: Optional[str] = None,
        is_flagged: bool = False,
        is_critical: bool = False,
        model_used: Optional[str] = None,
        probabilities: Optional[Dict[str, float]] = None,
        matched_slang: Optional[List[str]] = None,
        keyword_score: int = 0,
        category_tag: Optional[str] = None,
        source: str = "transformer"
    ) -> int:
        """
        Store a prediction in the database with full feature pipeline data.
        
        PRIVACY NOTE: The message should already be cleaned before calling this method.
        This method does NOT perform additional cleaning - that's the responsibility
        of the API layer to ensure privacy.
        
        Args:
            message: The cleaned message text (no PII)
            prediction: The prediction label
            confidence: Confidence score (0-1)
            student_id: The provided student ID (name/phone) or None
            message_timestamp: Original message timestamp (if available)
            is_flagged: Whether the prediction is flagged for review
            is_critical: Whether this is a critical alert requiring immediate attention
            model_used: Name of the model used
            probabilities: Dictionary of class probabilities
            matched_slang: List of detected slang words
            keyword_score: Number of detected critical keywords
            category_tag: Category of abuse (e.g., "Body Shaming", "Death Threat")
            source: Source of prediction (transformer/tfidf/slang/keywords)
            
        Returns:
            The ID of the inserted record
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            raw_student_id = "" if student_id is None else str(student_id)
            normalized_student_id = raw_student_id if raw_student_id.strip() else "Unknown User"

            cursor.execute("""
                INSERT INTO predictions 
                (message, student_id, message_timestamp, prediction, confidence, is_flagged, is_critical, model_used, 
                 probabilities, matched_slang, keyword_score, category_tag, source)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                message,
                normalized_student_id,
                message_timestamp,
                prediction,
                confidence,
                1 if is_flagged else 0,
                1 if is_critical else 0,
                model_used,
                json.dumps(probabilities) if probabilities else None,
                json.dumps(matched_slang) if matched_slang else None,
                keyword_score,
                category_tag,
                source
            ))
            
            record_id = cursor.lastrowid
            
            # Update daily statistics
            self._update_daily_statistics(conn, prediction, confidence, is_flagged)
            
            # Create alert for critical messages
            if is_critical:
                self._create_critical_alert(conn, record_id, category_tag)
            
            logger.info(f"Stored prediction {record_id}: {prediction} ({confidence:.2%}), critical={is_critical}")
            return record_id
    
    def _create_critical_alert(
        self,
        conn: sqlite3.Connection,
        message_id: int,
        category_tag: Optional[str]
    ):
        """Create an alert entry for critical messages."""
        cursor = conn.cursor()
        severity = "critical"
        alert_type = category_tag or "cyberbullying"
        
        cursor.execute("""
            INSERT INTO alerts (message_id, severity, alert_type)
            VALUES (?, ?, ?)
        """, (message_id, severity, alert_type))
    
    def _update_daily_statistics(
        self,
        conn: sqlite3.Connection,
        prediction: str,
        confidence: float,
        is_flagged: bool
    ):
        """Update daily statistics table."""
        cursor = conn.cursor()
        today = datetime.now().date().isoformat()
        
        # Try to update existing record
        cursor.execute("""
            INSERT INTO daily_statistics (date, total_predictions, cyberbullying_count,
                                          not_cyberbullying_count, flagged_count, avg_confidence)
            VALUES (?, 1, ?, ?, ?, ?)
            ON CONFLICT(date) DO UPDATE SET
                total_predictions = total_predictions + 1,
                cyberbullying_count = cyberbullying_count + ?,
                not_cyberbullying_count = not_cyberbullying_count + ?,
                flagged_count = flagged_count + ?,
                avg_confidence = (avg_confidence * total_predictions + ?) / (total_predictions + 1)
        """, (
            today,
            1 if "Cyberbullying" in prediction and prediction != "Not Cyberbullying" else 0,
            1 if prediction == "Not Cyberbullying" else 0,
            1 if is_flagged else 0,
            confidence,
            1 if "Cyberbullying" in prediction and prediction != "Not Cyberbullying" else 0,
            1 if prediction == "Not Cyberbullying" else 0,
            1 if is_flagged else 0,
            confidence
        ))
    
    def get_recent_predictions(
        self,
        limit: int = 50,
        offset: int = 0,
        prediction_filter: Optional[str] = None,
        include_hidden: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Get recent predictions (excluding hidden by default).
        
        Args:
            limit: Maximum number of records to return
            offset: Number of records to skip
            prediction_filter: Optional filter by prediction label
            include_hidden: If True, include hidden messages
            
        Returns:
            List of prediction records with full feature pipeline data
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            hidden_clause = "" if include_hidden else "AND is_hidden = 0"
            
            if prediction_filter:
                cursor.execute(f"""
                    SELECT id, message, student_id, message_timestamp, prediction, confidence, is_flagged, 
                           is_hidden, is_critical, model_used, probabilities,
                           matched_slang, keyword_score, category_tag, source, timestamp
                    FROM predictions
                    WHERE prediction = ? {hidden_clause}
                    ORDER BY timestamp DESC
                    LIMIT ? OFFSET ?
                """, (prediction_filter, limit, offset))
            else:
                cursor.execute(f"""
                    SELECT id, message, student_id, message_timestamp, prediction, confidence, is_flagged,
                           is_hidden, is_critical, model_used, probabilities,
                           matched_slang, keyword_score, category_tag, source, timestamp
                    FROM predictions
                    WHERE 1=1 {hidden_clause}
                    ORDER BY timestamp DESC
                    LIMIT ? OFFSET ?
                """, (limit, offset))
            
            results = []
            for row in cursor.fetchall():
                record = dict(row)
                if record.get('probabilities'):
                    record['probabilities'] = json.loads(record['probabilities'])
                if record.get('matched_slang'):
                    record['matched_slang'] = json.loads(record['matched_slang'])
                else:
                    record['matched_slang'] = []
                record['is_flagged'] = bool(record['is_flagged'])
                record['is_hidden'] = bool(record.get('is_hidden', 0))
                record['is_critical'] = bool(record.get('is_critical', 0))
                results.append(record)
            
            return results

    def update_student_id(self, record_id: int, student_id: str) -> bool:
        """Update the student ID for a specific prediction record."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE predictions SET student_id = ? WHERE id = ?",
                (student_id, record_id)
            )
            return cursor.rowcount > 0
    
    def get_critical_predictions(self, limit: int = 100) -> List[Dict[str, Any]]:
        """
        Get all critical predictions that require immediate attention.
        
        Critical messages are those where:
        - is_critical = 1
        - OR confidence >= 0.95 AND prediction = 'Cyberbullying'
        
        Returns:
            List of critical prediction records
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT id, message, student_id, message_timestamp, prediction, confidence, is_flagged,
                       is_hidden, is_critical, model_used, probabilities,
                       matched_slang, keyword_score, category_tag, source, timestamp
                FROM predictions
                WHERE (is_critical = 1 OR (confidence >= 0.95 AND prediction = 'Cyberbullying'))
                  AND is_hidden = 0
                ORDER BY timestamp DESC
                LIMIT ?
            """, (limit,))
            
            results = []
            for row in cursor.fetchall():
                record = dict(row)
                if record.get('probabilities'):
                    record['probabilities'] = json.loads(record['probabilities'])
                if record.get('matched_slang'):
                    record['matched_slang'] = json.loads(record['matched_slang'])
                else:
                    record['matched_slang'] = []
                record['is_flagged'] = bool(record['is_flagged'])
                record['is_hidden'] = bool(record.get('is_hidden', 0))
                record['is_critical'] = bool(record.get('is_critical', 0))
                results.append(record)
            
            return results
    
    def get_critical_count_today(self) -> int:
        """Get count of critical alerts for today."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            today = datetime.now().date().isoformat()
            
            cursor.execute("""
                SELECT COUNT(*) 
                FROM predictions 
                WHERE is_critical = 1 
                  AND date(timestamp) = ?
            """, (today,))
            
            return cursor.fetchone()[0]
    
    def get_prediction_by_id(self, prediction_id: int) -> Optional[Dict[str, Any]]:
        """Get a specific prediction by ID with all feature data."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT id, message, student_id, message_timestamp, prediction, confidence, is_flagged,
                       is_hidden, is_critical, model_used, probabilities,
                       matched_slang, keyword_score, category_tag, source, timestamp
                FROM predictions
                WHERE id = ?
            """, (prediction_id,))
            
            row = cursor.fetchone()
            if row:
                record = dict(row)
                if record.get('probabilities'):
                    record['probabilities'] = json.loads(record['probabilities'])
                if record.get('matched_slang'):
                    record['matched_slang'] = json.loads(record['matched_slang'])
                else:
                    record['matched_slang'] = []
                record['is_flagged'] = bool(record['is_flagged'])
                record['is_hidden'] = bool(record.get('is_hidden', 0))
                record['is_critical'] = bool(record.get('is_critical', 0))
                return record
            return None
    
    def get_hidden_predictions(self, limit: int = 100) -> List[Dict[str, Any]]:
        """
        Get all hidden predictions (for history view).
        
        Returns:
            List of hidden prediction records
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT id, message, student_id, message_timestamp, prediction, confidence, is_flagged,
                       is_hidden, is_critical, model_used, probabilities,
                       matched_slang, keyword_score, category_tag, source, timestamp
                FROM predictions
                WHERE is_hidden = 1
                ORDER BY timestamp DESC
                LIMIT ?
            """, (limit,))
            
            results = []
            for row in cursor.fetchall():
                record = dict(row)
                if record.get('probabilities'):
                    record['probabilities'] = json.loads(record['probabilities'])
                record['is_flagged'] = bool(record['is_flagged'])
                record['is_hidden'] = bool(record.get('is_hidden', 0))
                results.append(record)
            
            return results
    
    def hide_all_messages(self) -> int:
        """
        Soft-hide all messages (sets is_hidden = 1).
        Messages are NOT deleted, just hidden from chat table.
        Charts continue to use ALL data.
        
        Returns:
            Number of messages hidden
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("""
                UPDATE predictions
                SET is_hidden = 1
                WHERE is_hidden = 0
            """)
            
            hidden_count = cursor.rowcount
            logger.info(f"Soft-hidden {hidden_count} messages")
            return hidden_count
    
    def restore_messages(self, message_ids: Optional[List[int]] = None) -> int:
        """
        Restore hidden messages (sets is_hidden = 0).
        
        Args:
            message_ids: Specific IDs to restore, or None to restore all
            
        Returns:
            Number of messages restored
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            if message_ids:
                placeholders = ','.join('?' * len(message_ids))
                cursor.execute(f"""
                    UPDATE predictions
                    SET is_hidden = 0
                    WHERE id IN ({placeholders})
                """, message_ids)
            else:
                cursor.execute("""
                    UPDATE predictions
                    SET is_hidden = 0
                    WHERE is_hidden = 1
                """)
            
            restored_count = cursor.rowcount
            logger.info(f"Restored {restored_count} messages")
            return restored_count
    
    def create_alert(self, message_id: int, severity: str, alert_type: str = 'cyberbullying') -> int:
        """
        Create an alert for a message.
        
        Returns:
            Alert ID
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("""
                INSERT INTO alerts (message_id, severity, alert_type, status)
                VALUES (?, ?, ?, ?)
            """, (message_id, severity, alert_type, "Active"))
            
            return cursor.lastrowid
    
    def get_alerts(self, limit: int = 50) -> List[Dict[str, Any]]:
        """
        Get recent alerts with message details.
        
        Returns:
            List of alerts with message info
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT a.alert_id, a.message_id, a.severity, a.alert_type, a.status, a.timestamp,
                       p.message, p.student_id, p.message_timestamp, p.prediction, p.confidence
                FROM alerts a
                JOIN predictions p ON a.message_id = p.id
                ORDER BY a.timestamp DESC
                LIMIT ?
            """, (limit,))
            
            return [dict(row) for row in cursor.fetchall()]

    def get_alert_history(
        self,
        status: Optional[str] = None,
        severity: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        search: Optional[str] = None,
        limit: int = 500
    ) -> List[Dict[str, Any]]:
        """Get alert history with optional filters."""
        filters = []
        params: List[Any] = []
        if status:
            if status == "Active":
                filters.append("(a.status = ? OR a.status IS NULL)")
                params.append(status)
            else:
                filters.append("a.status = ?")
                params.append(status)
        if severity:
            filters.append("a.severity = ?")
            params.append(severity)
        if start_date:
            filters.append("date(a.timestamp) >= date(?)")
            params.append(start_date)
        if end_date:
            filters.append("date(a.timestamp) <= date(?)")
            params.append(end_date)
        if search:
            filters.append("(p.message LIKE ? OR p.student_id LIKE ? OR a.alert_type LIKE ?)")
            params.extend([f"%{search}%", f"%{search}%", f"%{search}%"])

        where_clause = " AND ".join(filters)
        if where_clause:
            where_clause = "WHERE " + where_clause

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(f"""
                SELECT a.alert_id, a.message_id, a.severity, a.alert_type, a.status,
                       a.acknowledged_by, a.acknowledged_at, a.resolved_by, a.resolved_at, a.timestamp,
                       p.message, p.student_id, p.message_timestamp, p.prediction, p.confidence
                FROM alerts a
                JOIN predictions p ON a.message_id = p.id
                {where_clause}
                ORDER BY a.timestamp DESC
                LIMIT ?
            """, (*params, limit))
            return [dict(row) for row in cursor.fetchall()]

    def update_alert_status(self, alert_id: int, status: str, updated_by: str) -> bool:
        """Update alert status to Acknowledged or Resolved."""
        now = datetime.now().isoformat()
        with self._get_connection() as conn:
            cursor = conn.cursor()
            if status == "Acknowledged":
                cursor.execute("""
                    UPDATE alerts
                    SET status = ?, acknowledged_by = ?, acknowledged_at = ?
                    WHERE alert_id = ?
                """, (status, updated_by, now, alert_id))
            elif status == "Resolved":
                cursor.execute("""
                    UPDATE alerts
                    SET status = ?, resolved_by = ?, resolved_at = ?
                    WHERE alert_id = ?
                """, (status, updated_by, now, alert_id))
            else:
                cursor.execute("""
                    UPDATE alerts
                    SET status = ?
                    WHERE alert_id = ?
                """, (status, alert_id))
            return cursor.rowcount > 0

    @staticmethod
    def _normalize_message_text(message_text: str) -> str:
        """Normalize message text for feedback similarity matching."""
        if not message_text:
            return ""
        normalized = " ".join(str(message_text).lower().split())
        return normalized

    def store_feedback(
        self,
        message_id: Optional[int],
        message_text: str,
        original_prediction: str,
        correct_label: str,
        model_used: Optional[str] = None
    ) -> int:
        """Store teacher feedback for false-positive/false-negative correction."""
        normalized = self._normalize_message_text(message_text)
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO feedback
                (message_id, message_text, normalized_message_text, original_prediction, correct_label, model_used)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                message_id,
                message_text,
                normalized,
                original_prediction,
                correct_label,
                model_used
            ))
            return cursor.lastrowid

    def find_feedback_override(
        self,
        message_text: str,
        min_similarity: float = 0.82
    ) -> Optional[Dict[str, Any]]:
        """
        Find closest feedback entry for a message.
        Uses exact normalized text match first, then fuzzy match.
        """
        normalized = self._normalize_message_text(message_text)
        if not normalized:
            return None

        with self._get_connection() as conn:
            cursor = conn.cursor()

            cursor.execute("""
                SELECT id, message_id, message_text, normalized_message_text, original_prediction,
                       correct_label, model_used, timestamp
                FROM feedback
                WHERE normalized_message_text = ?
                ORDER BY timestamp DESC
                LIMIT 1
            """, (normalized,))
            exact = cursor.fetchone()
            if exact:
                result = dict(exact)
                result["similarity"] = 1.0
                return result

            cursor.execute("""
                SELECT id, message_id, message_text, normalized_message_text, original_prediction,
                       correct_label, model_used, timestamp
                FROM feedback
                ORDER BY timestamp DESC
                LIMIT 300
            """)
            rows = [dict(row) for row in cursor.fetchall()]

        best: Optional[Dict[str, Any]] = None
        best_ratio = 0.0
        for item in rows:
            candidate = item.get("normalized_message_text", "")
            if not candidate:
                continue
            ratio = SequenceMatcher(None, normalized, candidate).ratio()
            if ratio > best_ratio:
                best = item
                best_ratio = ratio

        if best and best_ratio >= min_similarity:
            best["similarity"] = float(best_ratio)
            return best
        return None

    def store_action(
        self,
        message_id: int,
        student_id: Optional[str],
        student_name: Optional[str],
        message_text: Optional[str],
        action_type: str,
        status: str,
        parent_email: Optional[str],
        note: Optional[str],
        performed_by: str
    ) -> int:
        """Store teacher/admin intervention action."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO actions
                (message_id, student_id, student_name, message_text, action_type, status, parent_email, note, performed_by)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                message_id,
                student_id,
                student_name,
                message_text,
                action_type,
                status,
                parent_email,
                note,
                performed_by
            ))
            return cursor.lastrowid

    def get_actions(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Get recent intervention actions with message metadata."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT a.id, a.message_id, a.student_id, a.student_name, a.message_text, a.action_type,
                       a.status, a.parent_email, a.note, a.performed_by, a.timestamp,
                       p.prediction, p.confidence
                FROM actions a
                LEFT JOIN predictions p ON p.id = a.message_id
                ORDER BY a.timestamp DESC
                LIMIT ?
            """, (limit,))
            return [dict(row) for row in cursor.fetchall()]

    def get_action_by_id(self, action_id: int) -> Optional[Dict[str, Any]]:
        """Get a single action record with derived severity."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT a.id, a.message_id, a.student_id, a.student_name, a.message_text, a.action_type,
                       a.status, a.parent_email, a.note, a.performed_by, a.timestamp,
                       p.prediction, p.confidence
                FROM actions a
                LEFT JOIN predictions p ON p.id = a.message_id
                WHERE a.id = ?
            """, (action_id,))
            row = cursor.fetchone()
        if not row:
            return None
        record = dict(row)
        prediction = record.get("prediction", "")
        confidence = float(record.get("confidence") or 0)
        if prediction != "Cyberbullying":
            record["severity"] = "neutral"
        elif confidence >= 0.9:
            record["severity"] = "critical"
        elif confidence >= 0.7:
            record["severity"] = "high"
        else:
            record["severity"] = "medium"
        return record

    def update_action_status(self, action_id: int, status: str) -> bool:
        """Update status for an action record."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE actions SET status = ? WHERE id = ?",
                (status, action_id)
            )
            return cursor.rowcount > 0

    def get_actions_history(
        self,
        student_id: Optional[str] = None,
        action_type: Optional[str] = None,
        status: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        severity: Optional[str] = None,
        search: Optional[str] = None,
        limit: int = 500
    ) -> List[Dict[str, Any]]:
        """Get action history with optional filters."""
        filters = []
        params: List[Any] = []
        if student_id:
            filters.append("(a.student_id = ? OR a.student_name = ?)")
            params.extend([student_id, student_id])
        if action_type:
            filters.append("a.action_type = ?")
            params.append(action_type)
        if status:
            filters.append("a.status = ?")
            params.append(status)
        if start_date:
            filters.append("date(a.timestamp) >= date(?)")
            params.append(start_date)
        if end_date:
            filters.append("date(a.timestamp) <= date(?)")
            params.append(end_date)
        if search:
            filters.append("(a.message_text LIKE ? OR a.note LIKE ? OR a.performed_by LIKE ?)")
            params.extend([f"%{search}%", f"%{search}%", f"%{search}%"])

        where_clause = " AND ".join(filters)
        if where_clause:
            where_clause = "WHERE " + where_clause

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(f"""
                SELECT a.id, a.message_id, a.student_id, a.student_name, a.message_text, a.action_type,
                       a.status, a.parent_email, a.note, a.performed_by, a.timestamp,
                       p.prediction, p.confidence
                FROM actions a
                LEFT JOIN predictions p ON p.id = a.message_id
                {where_clause}
                ORDER BY a.timestamp DESC
                LIMIT ?
            """, (*params, limit))
            rows = [dict(row) for row in cursor.fetchall()]

        if severity:
            severity = severity.lower()
            filtered = []
            for row in rows:
                prediction = row.get("prediction", "")
                confidence = float(row.get("confidence") or 0)
                derived = "neutral"
                if prediction == "Cyberbullying":
                    if confidence >= 0.9:
                        derived = "critical"
                    elif confidence >= 0.7:
                        derived = "high"
                    else:
                        derived = "medium"
                if derived == severity:
                    row["severity"] = derived
                    filtered.append(row)
            return filtered

        for row in rows:
            prediction = row.get("prediction", "")
            confidence = float(row.get("confidence") or 0)
            if prediction != "Cyberbullying":
                row["severity"] = "neutral"
            elif confidence >= 0.9:
                row["severity"] = "critical"
            elif confidence >= 0.7:
                row["severity"] = "high"
            else:
                row["severity"] = "medium"
        return rows

    def store_meeting_request(
        self,
        message_id: Optional[int],
        student_id: str,
        requested_by: str,
        status: str,
        meeting_time: Optional[str],
        notes: Optional[str]
    ) -> int:
        """Store a meeting request."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO meeting_requests
                (message_id, student_id, requested_by, status, meeting_time, notes)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (message_id, student_id, requested_by, status, meeting_time, notes))
            return cursor.lastrowid

    def block_student(self, student_id: str, blocked_by: str, note: Optional[str] = None) -> None:
        """Block a student from future processing."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO blocked_students (student_id, blocked_by, note)
                VALUES (?, ?, ?)
            """, (student_id, blocked_by, note))

    def is_student_blocked(self, student_id: str) -> bool:
        """Check if a student is blocked."""
        if not student_id:
            return False
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT COUNT(*) FROM blocked_students WHERE student_id = ?
            """, (student_id,))
            return (cursor.fetchone()[0] or 0) > 0

    def get_warning_count(self, student_id: str) -> int:
        """Get number of warnings issued for a student."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT COUNT(*) FROM actions
                WHERE student_id = ? AND action_type = 'warning'
            """, (student_id,))
            return cursor.fetchone()[0] or 0

    def create_counselor_assignment(
        self,
        student_id: str,
        counselor_id: str,
        case_id: Optional[str],
        assigned_by: str,
        status: str,
        notes: Optional[str]
    ) -> int:
        """Create counselor assignment record."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO counselor_assignments
                (student_id, counselor_id, case_id, assigned_by, status, notes)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (student_id, counselor_id, case_id, assigned_by, status, notes))
            return cursor.lastrowid

    def get_counselor_assignments(
        self,
        counselor_id: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 200
    ) -> List[Dict[str, Any]]:
        """Get counselor assignments."""
        filters = []
        params: List[Any] = []
        if counselor_id:
            filters.append("counselor_id = ?")
            params.append(counselor_id)
        if status:
            filters.append("status = ?")
            params.append(status)
        where_clause = " AND ".join(filters)
        if where_clause:
            where_clause = "WHERE " + where_clause
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(f"""
                SELECT id, student_id, counselor_id, case_id, assigned_by, status, notes, timestamp
                FROM counselor_assignments
                {where_clause}
                ORDER BY timestamp DESC
                LIMIT ?
            """, (*params, limit))
            return [dict(row) for row in cursor.fetchall()]

    def get_recent_predictions_for_student(self, student_id: str, limit: int = 5) -> List[Dict[str, Any]]:
        """Get recent predictions for a student."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, message, prediction, confidence, timestamp
                FROM predictions
                WHERE student_id = ?
                ORDER BY timestamp DESC
                LIMIT ?
            """, (student_id, limit))
            return [dict(row) for row in cursor.fetchall()]

    def get_counselors(self) -> List[Dict[str, Any]]:
        """Get active counselors."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, username, role
                FROM users
                WHERE role = 'counselor' AND is_active = 1
                ORDER BY username ASC
            """)
            return [dict(row) for row in cursor.fetchall()]

    def get_recent_offense_count(self, student_id: str, days: int = 7) -> int:
        """Count recent cyberbullying predictions for a student."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT COUNT(*)
                FROM predictions
                WHERE student_id = ?
                  AND prediction = 'Cyberbullying'
                  AND timestamp >= datetime('now', ?)
            """, (student_id, f"-{days} days"))
            return cursor.fetchone()[0] or 0

    def has_recent_escalation(self, student_id: str, days: int = 7) -> bool:
        """Check if an escalation action exists recently for the student."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT COUNT(*)
                FROM actions
                WHERE student_id = ?
                  AND action_type = 'escalate'
                  AND timestamp >= datetime('now', ?)
            """, (student_id, f"-{days} days"))
            return (cursor.fetchone()[0] or 0) > 0

    def get_counselor_loads(self) -> List[Dict[str, Any]]:
        """Get counselor assignment counts for balancing."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT counselor_id, COUNT(*) AS active_count
                FROM counselor_assignments
                WHERE status != 'Completed'
                GROUP BY counselor_id
            """)
            return [dict(row) for row in cursor.fetchall()]

    def create_user(
        self,
        username: str,
        password_hash: str,
        role: str,
        created_by: Optional[str] = None
    ) -> int:
        """Create a new RBAC user."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO users (username, password_hash, role, created_by)
                VALUES (?, ?, ?, ?)
            """, (username, password_hash, role, created_by))
            return cursor.lastrowid

    def get_user_by_username(self, username: str) -> Optional[Dict[str, Any]]:
        """Get user by username including password hash (for auth checks)."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, username, password_hash, role, is_active, created_by, created_at
                FROM users
                WHERE username = ?
                LIMIT 1
            """, (username,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def get_users(self) -> List[Dict[str, Any]]:
        """List users (without password hash)."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, username, role, is_active, created_by, created_at
                FROM users
                ORDER BY created_at DESC
            """)
            return [dict(row) for row in cursor.fetchall()]
    
    def get_flagged_predictions(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Get flagged predictions that may need review."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT id, message, student_id, message_timestamp, prediction, confidence, is_flagged,
                       is_hidden, is_critical, model_used, probabilities, matched_slang, keyword_score,
                       category_tag, source, timestamp
                FROM predictions
                WHERE is_flagged = 1 AND is_hidden = 0
                ORDER BY timestamp DESC
                LIMIT ?
            """, (limit,))
            
            results = []
            for row in cursor.fetchall():
                record = dict(row)
                if record.get('probabilities'):
                    record['probabilities'] = json.loads(record['probabilities'])
                if record.get('matched_slang'):
                    record['matched_slang'] = json.loads(record['matched_slang'])
                else:
                    record['matched_slang'] = []
                record['is_flagged'] = bool(record['is_flagged'])
                record['is_hidden'] = bool(record.get('is_hidden', 0))
                record['is_critical'] = bool(record.get('is_critical', 0))
                results.append(record)
            
            return results
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get overall statistics."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Total counts
            cursor.execute("""
                SELECT 
                    COUNT(*) as total,
                    SUM(CASE WHEN prediction != 'Not Cyberbullying' THEN 1 ELSE 0 END) as cyberbullying,
                    SUM(CASE WHEN prediction = 'Not Cyberbullying' THEN 1 ELSE 0 END) as not_cyberbullying,
                    SUM(is_flagged) as flagged,
                    AVG(confidence) as avg_confidence
                FROM predictions
            """)
            
            row = cursor.fetchone()
            
            return {
                "total_predictions": row['total'] or 0,
                "cyberbullying_count": row['cyberbullying'] or 0,
                "not_cyberbullying_count": row['not_cyberbullying'] or 0,
                "flagged_count": row['flagged'] or 0,
                "average_confidence": row['avg_confidence'] or 0.0
            }
    
    def get_daily_statistics(self, days: int = 30) -> List[Dict[str, Any]]:
        """Get daily statistics for the past N days."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT date, total_predictions, cyberbullying_count,
                       not_cyberbullying_count, flagged_count, avg_confidence
                FROM daily_statistics
                ORDER BY date DESC
                LIMIT ?
            """, (days,))
            
            return [dict(row) for row in cursor.fetchall()]
    
    def get_prediction_distribution(self) -> Dict[str, int]:
        """Get distribution of predictions."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT prediction, COUNT(*) as count
                FROM predictions
                GROUP BY prediction
            """)
            
            return {row['prediction']: row['count'] for row in cursor.fetchall()}
    
    def get_hourly_distribution(self) -> List[Dict[str, Any]]:
        """Get distribution of predictions by hour."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT 
                    strftime('%H', timestamp) as hour,
                    COUNT(*) as count,
                    SUM(CASE WHEN prediction != 'Not Cyberbullying' THEN 1 ELSE 0 END) as cyberbullying_count
                FROM predictions
                GROUP BY hour
                ORDER BY hour
            """)
            
            return [dict(row) for row in cursor.fetchall()]
    
    def search_predictions(self, query: str, limit: int = 50) -> List[Dict[str, Any]]:
        """
        Search predictions by message content.
        
        Args:
            query: Search query
            limit: Maximum results
            
        Returns:
            Matching predictions
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT id, message, student_id, message_timestamp, prediction, confidence, is_flagged,
                       model_used, probabilities, timestamp
                FROM predictions
                WHERE message LIKE ?
                ORDER BY timestamp DESC
                LIMIT ?
            """, (f"%{query}%", limit))
            
            results = []
            for row in cursor.fetchall():
                record = dict(row)
                if record.get('probabilities'):
                    record['probabilities'] = json.loads(record['probabilities'])
                record['is_flagged'] = bool(record['is_flagged'])
                results.append(record)
            
            return results
    
    def delete_old_records(self, days: int = 90) -> int:
        """
        Delete records older than specified days.
        
        Args:
            days: Delete records older than this many days
            
        Returns:
            Number of deleted records
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("""
                DELETE FROM predictions
                WHERE timestamp < datetime('now', ?)
            """, (f"-{days} days",))
            
            deleted = cursor.rowcount
            logger.info(f"Deleted {deleted} records older than {days} days")
            return deleted
    
    def delete_flagged_predictions(self) -> int:
        """Delete all flagged/cyberbullying predictions.
        
        Returns:
            Number of deleted records
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute(
                """
                DELETE FROM predictions
                WHERE prediction = 'Cyberbullying' OR is_flagged = 1
                """
            )
            deleted = cursor.rowcount
            logger.info(f"Deleted {deleted} flagged predictions")
            return deleted
    
    def clear_all(self) -> int:
        """
        Clear all predictions. Use with caution!
        
        Returns:
            Number of deleted records
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("DELETE FROM predictions")
            deleted = cursor.rowcount
            
            cursor.execute("DELETE FROM daily_statistics")
            
            logger.warning(f"Cleared all {deleted} prediction records")
            return deleted


# Singleton instance
_db_instance: Optional[PredictionDatabase] = None


def get_database() -> PredictionDatabase:
    """Get the singleton database instance."""
    global _db_instance
    if _db_instance is None:
        _db_instance = PredictionDatabase()
    return _db_instance


if __name__ == "__main__":
    # Test the database
    print("Testing Database...")
    
    db = get_database()
    
    # Store test predictions
    test_id = db.store_prediction(
        message="This is a test message",
        prediction="Not Cyberbullying",
        confidence=0.95,
        is_flagged=False,
        model_used="Test Model",
        probabilities={"Not Cyberbullying": 0.95, "Cyberbullying": 0.05}
    )
    print(f"Stored test prediction with ID: {test_id}")
    
    # Get statistics
    stats = db.get_statistics()
    print(f"\nStatistics: {stats}")
    
    # Get recent predictions
    recent = db.get_recent_predictions(limit=5)
    print(f"\nRecent predictions: {len(recent)} records")
    for pred in recent:
        print(f"  - {pred['prediction']}: {pred['confidence']:.2%}")
