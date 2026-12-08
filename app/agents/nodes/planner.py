from app.agents.state import AgentState
from app.config import settings
from app.gateway import call_with_groq_fallback, get_direct_groq_llm, get_langchain_llm
import logfire

# Portkey-backed LLM: fallback + cache + retry — same .invoke() interface as ChatGroq
llm = get_langchain_llm(feature="planner")

def planner_node(state: AgentState):
    """
    The Planner determines if a search is needed based on the ENTIRE conversation.
    """
    # Get the conversation history (excluding the latest message)
    history = ""
    for msg in state["messages"][:-1]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history += f"{role}: {msg['content']}\n"
    
    user_message = state["messages"][-1]["content"] if state["messages"] else ""
    
    prompt = f"""
    You are an intelligent Assistant Planner. 
    Analyze the conversation history and the latest user message.
    
    CONVERSATION HISTORY:
    {history}
    
    LATEST MESSAGE:
    "{user_message}"
    
    Task:
    1. If the latest message is a greeting (hi, hello) or a question that can be answered using ONLY the conversation history above (e.g., "what is my name"), respond with 'CONVERSATIONAL'.
    2. If it is a technical question about Kubernetes, Intel, or Networking that requires fresh documentation, output a refined search query.
    
    Output ONLY 'CONVERSATIONAL' or the search query.
    """
    
    with logfire.span("Planner Decision"):
        response, used_groq_fallback = call_with_groq_fallback(
            lambda: llm.invoke(prompt),
            lambda: get_direct_groq_llm(temperature=0).invoke(prompt),
            "planner",
            fallback_groq_call=lambda: get_direct_groq_llm(
                temperature=0, api_key=settings.GROQ_FALLBACK_API_KEY
            ).invoke(prompt),
        )
        decision = response.content.strip()
        logfire.info(f"Intent identified: {decision}")
    
    if decision == "CONVERSATIONAL":
        plan = ["Intent: Conversational/Memory", "Retrieval: Skipped"]
        if used_groq_fallback:
            plan.append("Direct Groq fallback used")
        return {
            "current_query": "CONVERSATIONAL",
            "status": (
                "Handling conversationally (using memory) with direct Groq fallback..."
                if used_groq_fallback
                else "Handling conversationally (using memory)..."
            ),
            "plan": plan
        }
    
    plan = ["Intent: Technical", f"Search Term: {decision}"]
    if used_groq_fallback:
        plan.append("Direct Groq fallback used")
    return {
        "current_query": decision,
        "status": f"Technical research needed. Searching for: {decision}",
        "plan": plan
    }
