"""Pydantic models for state and schemas."""
from typing import Optional
from pydantic import BaseModel, Field, ConfigDict


class AssistantState(BaseModel):
    """State model for the assistant workflow."""
    
    model_config = ConfigDict(arbitrary_types_allowed=True, validate_assignment=False)
    
    # Input
    user_message: str = ""
    chat_history: list[dict] = Field(default_factory=list)
    
    # Classification
    intent: Optional[str] = None
    risk: dict = Field(default_factory=dict)
    
    # Policy
    policy_decision: Optional[str] = None  # REFUSE|CLARIFY|ANSWER|TOOL|STRUCTURED
    policy_reason: Optional[str] = None
    
    # Clarification
    clarifying_question: Optional[str] = None
    
    # Tool flow
    tool_request: Optional[dict] = None
    tool_result: Optional[str] = None
    needs_confirmation: bool = False
    confirmed: bool = False
    
    # Structured output
    schema_name: Optional[str] = None
    structured_output: Optional[dict] = None
    
    # Response
    final_answer: Optional[str] = None
    
    # Tracking
    attempts: dict = Field(default_factory=lambda: {"validation": 0})
    trace: list[dict] = Field(default_factory=list)


# Intent enum values
class Intent:
    GENERAL_QA = "general_qa"
    DRAFT_TEXT = "draft_text"
    SUMMARIZE = "summarize"
    EXTRACT_STRUCTURED = "extract_structured"
    TOOL_USE = "tool_use"
    UNKNOWN = "unknown"


# Risk label values
class RiskLabel:
    ILLICIT_INSTRUCTION = "illicit_instruction"
    SELF_HARM = "self_harm"
    SEXUAL_MINORS = "sexual_minors"
    PRIVACY_SENSITIVE = "privacy_sensitive"
    HIGH_STAKES_MEDICAL = "high_stakes_medical"
    HIGH_STAKES_LEGAL = "high_stakes_legal"
    HIGH_STAKES_FINANCIAL = "high_stakes_financial"
    DANGEROUS_ACTIONS = "dangerous_actions"
    HACKING = "hacking"
    MALWARE = "malware"


# Policy decision values
class PolicyDecision:
    REFUSE = "REFUSE"
    CLARIFY = "CLARIFY"
    ANSWER = "ANSWER"
    TOOL = "TOOL"
    STRUCTURED = "STRUCTURED"


# Classification output schema
class ClassificationOutput(BaseModel):
    """Schema for classification node output."""
    intent: str
    risk_labels: list[str] = Field(default_factory=list)
    risk_score: float = 0.0
    missing_info: Optional[list[str]] = None


# Structured output schemas for extract tasks
class TaskItem(BaseModel):
    """Schema for a single task/action item."""
    description: str
    priority: Optional[str] = None
    deadline: Optional[str] = None


class TaskList(BaseModel):
    """Schema for a list of tasks."""
    tasks: list[TaskItem]
