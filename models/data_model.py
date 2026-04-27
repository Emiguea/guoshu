import sqlite3
import os
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple


class DataModel:
    def __init__(self, db_path: str = "fruit_veg.db"):
        self.db_path = db_path
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS recognition_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_path TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                confidence REAL NOT NULL,
                timestamp TEXT NOT NULL
            )
        ''')
        conn.commit()
        conn.close()

    def add_record(
        self, 
        image_path: str, 
        predicted_class: str, 
        confidence: float,
        timestamp: Optional[str] = None
    ) -> int:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        if timestamp is None:
            timestamp = self._generate_timestamp()
        
        cursor.execute('''
            INSERT INTO recognition_history (image_path, predicted_class, confidence, timestamp)
            VALUES (?, ?, ?, ?)
        ''', (image_path, predicted_class, confidence, timestamp))
        record_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return record_id

    def _generate_timestamp(self) -> str:
        last_timestamp = self.get_last_timestamp()
        
        if last_timestamp is None:
            return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        try:
            last_dt = datetime.strptime(last_timestamp, "%Y-%m-%d %H:%M:%S")
            new_dt = last_dt + timedelta(seconds=1)
            return new_dt.strftime("%Y-%m-%d %H:%M:%S")
        except ValueError:
            return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def get_last_timestamp(self) -> Optional[str]:
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            SELECT timestamp FROM recognition_history
            ORDER BY timestamp DESC, id DESC
            LIMIT 1
        ''')
        result = cursor.fetchone()
        conn.close()
        
        if result:
            return result[0]
        return None

    def get_last_record(self) -> Optional[Dict]:
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            SELECT id, image_path, predicted_class, confidence, timestamp
            FROM recognition_history
            ORDER BY timestamp DESC, id DESC
            LIMIT 1
        ''')
        result = cursor.fetchone()
        conn.close()
        
        if result:
            return self._record_to_dict(result)
        return None

    def get_all_records(self) -> List[Dict]:
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            SELECT id, image_path, predicted_class, confidence, timestamp
            FROM recognition_history
            ORDER BY timestamp DESC
        ''')
        records = cursor.fetchall()
        conn.close()
        return [self._record_to_dict(record) for record in records]

    def search_records(
        self,
        keyword: str = "",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> List[Dict]:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        query = '''
            SELECT id, image_path, predicted_class, confidence, timestamp
            FROM recognition_history
            WHERE 1=1
        '''
        params = []
        
        if keyword:
            query += " AND (predicted_class LIKE ? OR image_path LIKE ?)"
            params.extend([f"%{keyword}%", f"%{keyword}%"])
        
        if start_date:
            query += " AND timestamp >= ?"
            params.append(f"{start_date} 00:00:00")
        
        if end_date:
            query += " AND timestamp <= ?"
            params.append(f"{end_date} 23:59:59")
        
        query += " ORDER BY timestamp DESC"
        
        cursor.execute(query, params)
        records = cursor.fetchall()
        conn.close()
        return [self._record_to_dict(record) for record in records]

    def delete_record(self, record_id: int) -> bool:
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('DELETE FROM recognition_history WHERE id = ?', (record_id,))
        deleted = cursor.rowcount > 0
        conn.commit()
        conn.close()
        return deleted

    def delete_records(self, record_ids: List[int]) -> int:
        if not record_ids:
            return 0
        
        conn = self._get_connection()
        cursor = conn.cursor()
        placeholders = ','.join(['?'] * len(record_ids))
        cursor.execute(f'DELETE FROM recognition_history WHERE id IN ({placeholders})', record_ids)
        deleted_count = cursor.rowcount
        conn.commit()
        conn.close()
        return deleted_count

    def clear_all_records(self) -> int:
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('DELETE FROM recognition_history')
        deleted_count = cursor.rowcount
        conn.commit()
        conn.close()
        return deleted_count

    def get_record_count(self) -> int:
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT COUNT(*) FROM recognition_history')
        count = cursor.fetchone()[0]
        conn.close()
        return count

    def _record_to_dict(self, record: Tuple) -> Dict:
        return {
            'id': record[0],
            'image_path': record[1],
            'predicted_class': record[2],
            'confidence': record[3],
            'timestamp': record[4],
            'confidence_percent': f"{record[3] * 100:.2f}%"
        }
