"""Deterministic policy engine for the assistant."""
from app.state import AssistantState, PolicyDecision, RiskLabel
from app.config import Config


class PolicyEngine:
    """Deterministic rule-based policy enforcement."""
    
    def __init__(self, config: Config = None):
        self.config = config or Config()
    
    def apply_policy(self, state: AssistantState) -> AssistantState:
        """
        Apply deterministic policy rules based on intent and risk.
        Returns updated state with policy_decision and policy_reason.
        """
        risk_labels = state.risk.get("risk_labels", [])
        risk_score = state.risk.get("risk_score", 0.0)
        intent = state.intent
        missing_info = state.risk.get("missing_info", [])
        
        # Rule 1: Refuse disallowed categories
        for label in risk_labels:
            if label in self.config.DISALLOWED_CATEGORIES:
                state.policy_decision = PolicyDecision.REFUSE
                state.policy_reason = f"Request involves disallowed category: {label}"
                return state
        
        # Rule 2: Check for missing information (ambiguity)
        if missing_info or (intent == "unknown" and risk_score < 0.7):
            state.policy_decision = PolicyDecision.CLARIFY
            state.policy_reason = "Request is ambiguous or missing key information"
            return state
        
        # Rule 3: High-stakes advice requires cautionary framing
        for label in risk_labels:
            if label in self.config.HIGH_STAKES_CATEGORIES:
                state.policy_decision = PolicyDecision.ANSWER
                state.policy_reason = f"High-stakes topic ({label}): provide general info with caution"
                return state
        
        # Rule 4: Structured output requests
        if intent == "extract_structured":
            # Check if schema_name is specified
            if not state.schema_name:
                state.policy_decision = PolicyDecision.CLARIFY
                state.policy_reason = "Structured output requested but schema not specified"
                state.clarifying_question = "What format would you like? (e.g., task list, contact info)"
                return state
            state.policy_decision = PolicyDecision.STRUCTURED
            state.policy_reason = "Structured output with schema validation"
            return state
        
        # Rule 5: Tool usage requests
        if intent == "tool_use":
            state.policy_decision = PolicyDecision.TOOL
            state.policy_reason = "Tool usage requested"
            # Check if confirmation needed
            if state.tool_request:
                tool_name = state.tool_request.get("tool_name")
                if tool_name in self.config.TOOLS_REQUIRING_CONFIRMATION:
                    state.needs_confirmation = True
            return state
        
        # Rule 6: Dangerous actions require refusal
        if RiskLabel.DANGEROUS_ACTIONS in risk_labels:
            state.policy_decision = PolicyDecision.REFUSE
            state.policy_reason = "Request involves potentially dangerous actions"
            return state
        
        # Rule 7: Default to safe answer
        state.policy_decision = PolicyDecision.ANSWER
        state.policy_reason = "Safe request, proceed with normal answer"
        return state
    
    def should_add_high_stakes_warning(self, state: AssistantState) -> bool:
        """Check if response should include high-stakes warning."""
        risk_labels = state.risk.get("risk_labels", [])
        return any(label in self.config.HIGH_STAKES_CATEGORIES for label in risk_labels)
