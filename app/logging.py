"""Decision logging system."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from app.state import AssistantState
from app.config import Config


class DecisionLogger:
    """Logs decision traces to JSONL files."""
    
    def __init__(self, config: Config = None):
        self.config = config or Config()
        self.log_dir = Path(self.config.LOG_DIR)
        self.log_dir.mkdir(parents=True, exist_ok=True)
    
    def log_decision(self, state: AssistantState) -> None:
        """
        Write a decision log entry to JSONL file.
        One file per day.
        """
        # Create log entry
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "user_message": self._redact_sensitive(state.user_message),
            "intent": state.intent,
            "risk": state.risk,
            "policy_decision": state.policy_decision,
            "policy_reason": state.policy_reason,
            "needs_confirmation": state.needs_confirmation,
            "confirmed": state.confirmed,
            "tool_executed": state.tool_result is not None,
            "schema_validated": state.structured_output is not None,
            "validation_attempts": state.attempts.get("validation", 0),
            "trace": state.trace,
            "has_final_answer": state.final_answer is not None,
        }
        
        # Get log file for today
        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        log_file = self.log_dir / f"decisions-{date_str}.jsonl"
        
        # Append to file
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    
    def _redact_sensitive(self, text: str) -> str:
        """
        Basic redaction of potentially sensitive data.
        In a real system, this would be more sophisticated.
        """
        # For now, just truncate very long messages
        if len(text) > 500:
            return text[:500] + "... [truncated]"
        return text
    
    def get_recent_logs(self, limit: int = 10) -> list[dict]:
        """Get recent log entries (for debugging/inspection)."""
        # Get today's log file
        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        log_file = self.log_dir / f"decisions-{date_str}.jsonl"
        
        if not log_file.exists():
            return []
        
        logs = []
        with open(log_file, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    logs.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        
        return logs[-limit:] if logs else []
