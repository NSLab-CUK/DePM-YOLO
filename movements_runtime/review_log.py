"""Write per-run inspection notes and export the current review queue."""
from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path

from .demo import write_json


STATES = {"pending": "미검토", "reviewed": "검토 완료", "recheck": "재확인"}


class ReviewLog:
    def __init__(self, predictions: Path, load=True):
        self.path = predictions.with_suffix(".review.json")
        self.events = {}
        if load and self.path.is_file():
            stored = json.loads(self.path.read_text(encoding="utf-8"))
            if stored["schema"] != 1:
                raise ValueError("지원하지 않는 검토 기록 형식입니다.")
            self.events = stored["events"]

    def latest(self, sample_id):
        entries = self.events.get(sample_id)
        return entries[-1] if entries else {"status": "pending", "version": 0}

    def save(self, sample_id, version, status, operator, note):
        if status not in STATES:
            raise ValueError("검토 상태를 선택하세요.")
        operator, note = operator.strip(), note.strip()
        if not operator or len(operator) > 60 or len(note) > 1000:
            raise ValueError("검토자 이름과 메모 길이를 확인하세요.")
        if status == "recheck" and not note:
            raise ValueError("재확인이 필요한 이유를 입력하세요.")
        previous = self.latest(sample_id)
        changes = {"status": status, "operator": operator, "note": note}
        if all(previous.get(key) == value for key, value in changes.items()):
            return previous
        if previous["version"] != version:
            raise ValueError("다른 창에서 검토 기록이 변경되었습니다. 다시 열어 최신 내용을 확인하세요.")
        entry = dict(changes, version=version + 1, updated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        events = self.events.copy()
        events[sample_id] = [*events.get(sample_id, []), entry]
        write_json(self.path, {"schema": 1, "events": events})
        self.events = events
        return entry

    def export(self, samples, history):
        def spreadsheet_text(value):
            return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) or value.startswith(("\\t", "\\r", "\\n")) else value

        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer)
        writer.writerow(("sample_id", "image", "detections", "max_confidence", "review_status",
                         "operator", "note", "reviewed_at_utc"))
        for index, result in sorted(history.items()):
            sample = samples[index]
            row = self.latest(sample.sample_id)
            scores = [prediction["confidence"] for prediction in result["predictions"]]
            writer.writerow((spreadsheet_text(sample.sample_id), spreadsheet_text(Path(sample.image).name),
                             len(scores), f"{max(scores):.6f}" if scores else "", STATES[row["status"]],
                             spreadsheet_text(row.get("operator", "")), spreadsheet_text(row.get("note", "")),
                             row.get("updated_at", "")))
        return buffer.getvalue().encode("utf-8-sig")
