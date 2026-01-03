"""Main CLI interface for LLM assistant."""
import sys
from app.graph import AssistantGraph
from app.config import Config
from app.logging import DecisionLogger


def print_banner():
    """Print welcome banner."""
    print("=" * 60)
    print("LLM Assistant with Safeguards")
    print("=" * 60)
    print("Type 'exit' or 'quit' to end the session")
    print("Type 'clear' to clear chat history")
    print("=" * 60)
    print()


def print_trace(state):
    """Print decision trace (optional debug mode)."""
    print("\n--- Decision Trace ---")
    for entry in state.trace:
        print(f"  {entry}")
    print("---")


def main():
    """Main CLI loop."""
    # Initialize
    config = Config()
    
    if not config.OPENAI_API_KEY:
        print("Error: OPENAI_API_KEY not set in .env file")
        print("Please create a .env file with your OpenAI API key")
        sys.exit(1)
    
    assistant = AssistantGraph(config)
    logger = DecisionLogger(config)
    chat_history = []
    
    print_banner()
    
    debug_mode = False  # Set to True to see decision traces
    
    while True:
        try:
            # Get user input
            user_input = input("You: ").strip()
            
            if not user_input:
                continue
            
            # Handle commands
            if user_input.lower() in ["exit", "quit"]:
                print("\nGoodbye!")
                break
            
            if user_input.lower() == "clear":
                chat_history = []
                print("\n[Chat history cleared]\n")
                continue
            
            if user_input.lower() == "debug":
                debug_mode = not debug_mode
                print(f"\n[Debug mode: {'ON' if debug_mode else 'OFF'}]\n")
                continue
            
            # Invoke assistant with streaming
            print("\nAssistant: ", end="", flush=True)
            
            def stream_callback(chunk: str):
                """Print chunks as they arrive."""
                print(chunk, end="", flush=True)
            
            result = assistant.invoke(user_input, chat_history, streaming_callback=stream_callback)
            
            # If no streaming occurred (non-answer nodes), print the full response
            if result.final_answer and not hasattr(result, '_streaming_callback'):
                print(result.final_answer)
            elif not result.final_answer:
                print("[No response generated]")
            
            # Update chat history
            chat_history = result.chat_history
            
            # Log decision
            logger.log_decision(result)
            
            # Print trace in debug mode
            if debug_mode:
                print_trace(result)
            
            print()
            
        except KeyboardInterrupt:
            print("\n\nInterrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\nError: {str(e)}")
            if debug_mode:
                import traceback
                traceback.print_exc()
            print()


if __name__ == "__main__":
    main()
