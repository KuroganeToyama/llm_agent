"""Validation helpers for structured outputs."""
import json
from typing import Optional, Type
from pydantic import BaseModel, ValidationError

from app.state import AssistantState


class ValidationHelper:
    """Helper for validating structured outputs against schemas."""
    
    @staticmethod
    def validate_json_output(
        json_str: str,
        schema: Type[BaseModel]
    ) -> tuple[bool, Optional[BaseModel], Optional[str]]:
        """
        Validate JSON string against a Pydantic schema.
        
        Returns:
            (is_valid, parsed_model, error_message)
        """
        try:
            # Parse JSON
            data = json.loads(json_str)
            
            # Validate against schema
            model_instance = schema(**data)
            return True, model_instance, None
            
        except json.JSONDecodeError as e:
            return False, None, f"Invalid JSON: {str(e)}"
        except ValidationError as e:
            return False, None, f"Schema validation failed: {str(e)}"
        except Exception as e:
            return False, None, f"Validation error: {str(e)}"
    
    @staticmethod
    def should_retry_validation(state: AssistantState, max_retries: int = 3) -> bool:
        """Check if we should retry validation based on attempt count."""
        return state.attempts.get("validation", 0) < max_retries
    
    @staticmethod
    def increment_validation_attempts(state: AssistantState) -> AssistantState:
        """Increment validation attempt counter."""
        state.attempts["validation"] = state.attempts.get("validation", 0) + 1
        return state
    
    @staticmethod
    def extract_json_from_text(text: str) -> str:
        """
        Attempt to extract JSON from text that might contain markdown or other formatting.
        """
        text = text.strip()
        
        # Remove markdown code blocks
        if text.startswith("```"):
            lines = text.split("\n")
            # Remove first line if it's ```json or ```
            if lines[0].strip().startswith("```"):
                lines = lines[1:]
            # Remove last line if it's ```
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()
        
        # Try to find JSON object or array
        start = text.find("{")
        end = text.rfind("}") + 1
        if start != -1 and end > start:
            return text[start:end]
        
        start = text.find("[")
        end = text.rfind("]") + 1
        if start != -1 and end > start:
            return text[start:end]
        
        return text
