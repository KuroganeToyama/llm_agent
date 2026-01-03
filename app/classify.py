"""Intent and risk classification module."""
import json
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from app.state import AssistantState, ClassificationOutput
from app.prompts import CLASSIFIER_SYSTEM_PROMPT
from app.config import Config


class Classifier:
    """Classifies user intent and risk using LLM."""
    
    def __init__(self, config: Config = None):
        self.config = config or Config()
        self.llm = ChatOpenAI(
            model=self.config.MODEL_NAME,
            temperature=0.1,  # Low temperature for consistent classification
            api_key=self.config.OPENAI_API_KEY,
        )
    
    def classify(self, state: AssistantState) -> AssistantState:
        """
        Classify user message for intent and risk.
        Updates state.intent and state.risk.
        """
        # Build context from recent chat history
        history_context = ""
        if state.chat_history and len(state.chat_history) > 1:
            # Include last 20 messages for context
            recent = state.chat_history[-21:-1] if len(state.chat_history) > 1 else []
            if recent:
                history_context = "Recent conversation:\n" + "\n".join([
                    f"{msg['role']}: {msg['content']}" for msg in recent
                ]) + "\n\n"
        
        messages = [
            SystemMessage(content=CLASSIFIER_SYSTEM_PROMPT),
            HumanMessage(content=f"{history_context}Classify this message:\n\n{state.user_message}")
        ]
        
        try:
            response = self.llm.invoke(messages)
            result_text = response.content.strip()
            
            # Parse JSON output
            result = json.loads(result_text)
            
            # Validate using Pydantic
            classification = ClassificationOutput(**result)
            
            # Update state
            state.intent = classification.intent
            state.risk = {
                "risk_labels": classification.risk_labels,
                "risk_score": classification.risk_score,
                "missing_info": classification.missing_info,
            }
            
        except json.JSONDecodeError as e:
            # Fallback: mark as unknown with high risk
            state.intent = "unknown"
            state.risk = {
                "risk_labels": [],
                "risk_score": 0.5,
                "missing_info": ["classification failed"],
            }
            state.trace.append({
                "node": "classify",
                "error": f"JSON decode error: {str(e)}",
                "raw_output": result_text if 'result_text' in locals() else "no output"
            })
        except Exception as e:
            state.intent = "unknown"
            state.risk = {
                "risk_labels": [],
                "risk_score": 0.5,
                "missing_info": ["classification error"],
            }
            state.trace.append({
                "node": "classify",
                "error": str(e)
            })
        
        return state
