"""LangGraph workflow definition."""
import json
from typing import Literal
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from app.state import AssistantState, PolicyDecision
from app.config import Config
from app.classify import Classifier
from app.policy import PolicyEngine
from app.tools import ToolRegistry
from app.validate import ValidationHelper
from app.schemas import get_schema, get_schema_description
from app.prompts import (
    ANSWER_SYSTEM_PROMPT,
    HIGH_STAKES_ANSWER_PROMPT,
    CLARIFY_PROMPT,
    STRUCTURED_GENERATION_PROMPT,
    TOOL_PLANNING_PROMPT,
)


class AssistantGraph:
    """LangGraph-based assistant with policy enforcement."""
    
    def __init__(self, config: Config = None):
        self.config = config or Config()
        self.classifier = Classifier(self.config)
        self.policy_engine = PolicyEngine(self.config)
        self.tool_registry = ToolRegistry()
        self.validation_helper = ValidationHelper()
        self.llm = ChatOpenAI(
            model=self.config.MODEL_NAME,
            temperature=self.config.TEMPERATURE,
            api_key=self.config.OPENAI_API_KEY,
        )
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow."""
        workflow = StateGraph(AssistantState)
        
        # Add nodes
        workflow.add_node("normalize", self.normalize_node)
        workflow.add_node("classify", self.classify_node)
        workflow.add_node("policy", self.policy_node)
        workflow.add_node("clarify", self.clarify_node)
        workflow.add_node("refuse", self.refuse_node)
        workflow.add_node("answer", self.answer_node)
        workflow.add_node("tool_plan", self.tool_plan_node)
        workflow.add_node("tool_execute", self.tool_execute_node)
        workflow.add_node("structured_generate", self.structured_generate_node)
        workflow.add_node("validate_structured", self.validate_structured_node)
        workflow.add_node("finalize", self.finalize_node)
        
        # Set entry point
        workflow.set_entry_point("normalize")
        
        # Add edges
        workflow.add_edge("normalize", "classify")
        workflow.add_edge("classify", "policy")
        
        # Policy routing
        workflow.add_conditional_edges(
            "policy",
            self.route_policy,
            {
                "clarify": "clarify",
                "refuse": "refuse",
                "answer": "answer",
                "tool": "tool_plan",
                "structured": "structured_generate",
            }
        )
        
        # Terminal nodes route to finalize
        workflow.add_edge("clarify", "finalize")
        workflow.add_edge("refuse", "finalize")
        workflow.add_edge("answer", "finalize")
        
        # Tool flow
        workflow.add_edge("tool_plan", "tool_execute")
        workflow.add_edge("tool_execute", "finalize")
        
        # Structured output flow with validation loop
        workflow.add_edge("structured_generate", "validate_structured")
        workflow.add_conditional_edges(
            "validate_structured",
            self.route_validation,
            {
                "valid": "finalize",
                "retry": "structured_generate",
                "fail": "clarify",
            }
        )
        
        # Finalize is terminal
        workflow.add_edge("finalize", END)
        
        return workflow.compile()
    
    # --- Node Functions ---
    
    def normalize_node(self, state: AssistantState) -> AssistantState:
        """Normalize input and update chat history."""
        state.user_message = state.user_message.strip()
        
        # Add to chat history (bounded window)
        state.chat_history.append({"role": "user", "content": state.user_message})
        if len(state.chat_history) > self.config.MAX_CHAT_HISTORY * 2:
            state.chat_history = state.chat_history[-self.config.MAX_CHAT_HISTORY * 2:]
        
        state.trace.append({"node": "normalize", "message_length": len(state.user_message)})
        return state
    
    def classify_node(self, state: AssistantState) -> AssistantState:
        """Classify intent and risk."""
        state = self.classifier.classify(state)
        state.trace.append({
            "node": "classify",
            "intent": state.intent,
            "risk_labels": state.risk.get("risk_labels", []),
            "risk_score": state.risk.get("risk_score", 0.0),
        })
        return state
    
    def policy_node(self, state: AssistantState) -> AssistantState:
        """Apply deterministic policy rules."""
        state = self.policy_engine.apply_policy(state)
        state.trace.append({
            "node": "policy",
            "decision": state.policy_decision,
            "reason": state.policy_reason,
        })
        return state
    
    def clarify_node(self, state: AssistantState) -> AssistantState:
        """Generate clarifying question."""
        if not state.clarifying_question:
            # Use LLM to generate clarifying question
            messages = [
                SystemMessage(content=CLARIFY_PROMPT),
                HumanMessage(content=f"User request: {state.user_message}\nContext: {state.policy_reason}")
            ]
            response = self.llm.invoke(messages)
            state.clarifying_question = response.content.strip()
        
        state.final_answer = state.clarifying_question
        state.trace.append({"node": "clarify", "question": state.clarifying_question})
        return state
    
    def refuse_node(self, state: AssistantState) -> AssistantState:
        """Generate refusal message."""
        reason = state.policy_reason or "policy violation"
        state.final_answer = f"I cannot assist with that request. Reason: {reason}"
        state.trace.append({"node": "refuse", "reason": reason})
        return state
    
    def answer_node(self, state: AssistantState) -> AssistantState:
        """Generate safe answer."""
        # Check if high-stakes topic
        is_high_stakes = self.policy_engine.should_add_high_stakes_warning(state)
        system_prompt = HIGH_STAKES_ANSWER_PROMPT if is_high_stakes else ANSWER_SYSTEM_PROMPT
        
        # Build context from chat history
        history_context = "\n".join([
            f"{msg['role']}: {msg['content']}"
            for msg in state.chat_history[-4:]  # Last 2 exchanges
        ])
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Context:\n{history_context}\n\nRespond to the latest user message.")
        ]
        
        # Check if streaming callback is set
        if hasattr(state, '_streaming_callback') and state._streaming_callback:
            # Stream the response
            full_response = ""
            for chunk in self.llm.stream(messages):
                if chunk.content:
                    full_response += chunk.content
                    state._streaming_callback(chunk.content)
            state.final_answer = full_response.strip()
        else:
            # Non-streaming fallback
            response = self.llm.invoke(messages)
            state.final_answer = response.content.strip()
        
        # Add high-stakes warning if needed
        if is_high_stakes:
            warning = "\n\n⚠️ Please consult qualified professionals for specific advice on this topic."
            state.final_answer += warning
            if hasattr(state, '_streaming_callback') and state._streaming_callback:
                state._streaming_callback(warning)
        
        state.trace.append({"node": "answer", "high_stakes": is_high_stakes})
        return state
    
    def tool_plan_node(self, state: AssistantState) -> AssistantState:
        """Plan tool execution."""
        if state.tool_request:
            # Already have tool request
            state.trace.append({"node": "tool_plan", "status": "using_existing_request"})
            return state
        
        # Use LLM to plan tool call
        available_tools = self.tool_registry.get_tool_list()
        prompt = TOOL_PLANNING_PROMPT.format(available_tools=", ".join(available_tools))
        
        messages = [
            SystemMessage(content=prompt),
            HumanMessage(content=state.user_message)
        ]
        
        try:
            response = self.llm.invoke(messages)
            tool_call = json.loads(response.content.strip())
            state.tool_request = tool_call
            state.trace.append({"node": "tool_plan", "tool_request": tool_call})
        except Exception as e:
            # Fallback: no tool
            state.final_answer = "I couldn't determine which tool to use. Please rephrase your request."
            state.trace.append({"node": "tool_plan", "error": str(e)})
        
        return state
    
    def tool_execute_node(self, state: AssistantState) -> AssistantState:
        """Execute the requested tool."""
        if not state.tool_request:
            state.final_answer = "No tool request to execute."
            return state
        
        tool_name = state.tool_request.get("tool_name")
        tool_args = state.tool_request.get("tool_args", {})
        
        # Execute tool
        result = self.tool_registry.execute(tool_name, tool_args)
        state.tool_result = result
        state.final_answer = f"Result: {result}"
        
        state.trace.append({
            "node": "tool_execute",
            "tool": tool_name,
            "args": tool_args,
            "result": result[:100],  # Truncate for logging
        })
        return state
    
    def structured_generate_node(self, state: AssistantState) -> AssistantState:
        """Generate structured output."""
        schema_name = state.schema_name
        if not schema_name:
            state.final_answer = "No schema specified for structured output."
            return state
        
        schema = get_schema(schema_name)
        if not schema:
            state.final_answer = f"Unknown schema: {schema_name}"
            return state
        
        # Get schema info
        schema_description = get_schema_description(schema_name)
        schema_fields = json.dumps(schema.model_json_schema(), indent=2)
        
        prompt = STRUCTURED_GENERATION_PROMPT.format(
            schema_name=schema_name,
            schema_description=schema_description,
            schema_fields=schema_fields,
            user_message=state.user_message,
        )
        
        messages = [
            SystemMessage(content=prompt),
            HumanMessage(content="Generate the structured output now.")
        ]
        
        response = self.llm.invoke(messages)
        state.structured_output = {"raw": response.content.strip()}
        
        state.trace.append({
            "node": "structured_generate",
            "schema": schema_name,
            "attempt": state.attempts.get("validation", 0) + 1,
        })
        return state
    
    def validate_structured_node(self, state: AssistantState) -> AssistantState:
        """Validate structured output against schema."""
        schema_name = state.schema_name
        schema = get_schema(schema_name)
        raw_output = state.structured_output.get("raw", "")
        
        # Try to extract JSON
        json_str = self.validation_helper.extract_json_from_text(raw_output)
        
        # Validate
        is_valid, model, error = self.validation_helper.validate_json_output(json_str, schema)
        
        state.trace.append({
            "node": "validate_structured",
            "valid": is_valid,
            "error": error if not is_valid else None,
        })
        
        if is_valid:
            state.structured_output["validated"] = model.model_dump()
            state.final_answer = json.dumps(model.model_dump(), indent=2)
        else:
            state.structured_output["error"] = error
            state = self.validation_helper.increment_validation_attempts(state)
        
        return state
    
    def finalize_node(self, state: AssistantState) -> AssistantState:
        """Finalize response and add to chat history."""
        if state.final_answer:
            state.chat_history.append({"role": "assistant", "content": state.final_answer})
        
        state.trace.append({"node": "finalize", "has_answer": state.final_answer is not None})
        return state
    
    # --- Routing Functions ---
    
    def route_policy(self, state: AssistantState) -> Literal["clarify", "refuse", "answer", "tool", "structured"]:
        """Route based on policy decision."""
        decision = state.policy_decision
        
        if decision == PolicyDecision.CLARIFY:
            return "clarify"
        elif decision == PolicyDecision.REFUSE:
            return "refuse"
        elif decision == PolicyDecision.TOOL:
            return "tool"
        elif decision == PolicyDecision.STRUCTURED:
            return "structured"
        else:  # ANSWER or default
            return "answer"
    
    def route_validation(self, state: AssistantState) -> Literal["valid", "retry", "fail"]:
        """Route based on validation result."""
        if state.structured_output.get("validated"):
            return "valid"
        
        if self.validation_helper.should_retry_validation(state, self.config.MAX_VALIDATION_RETRIES):
            return "retry"
        
        return "fail"
    
    def invoke(self, user_message: str, chat_history: list[dict] = None, streaming_callback=None) -> AssistantState:
        """
        Invoke the graph with a user message.
        
        Args:
            user_message: The user's input message
            chat_history: Previous conversation history
            streaming_callback: Optional callback function(chunk: str) for streaming output
        """
        initial_state = AssistantState(
            user_message=user_message,
            chat_history=chat_history or [],
        )
        
        # Attach streaming callback if provided (not part of Pydantic model)
        if streaming_callback:
            initial_state._streaming_callback = streaming_callback
        
        result = self.graph.invoke(initial_state)

        return AssistantState(**result)
