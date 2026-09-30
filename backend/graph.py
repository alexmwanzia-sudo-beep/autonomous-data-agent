from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from state import AgentState
from nodes import profiler_node, hygiene_node, executor_node

def build_graph():
    # 1. Initialize memory. LangGraph needs this to save the state when it pauses.
    memory = MemorySaver()

    # 2. Build the Graph
    workflow = StateGraph(AgentState)

    workflow.add_node("profiler", profiler_node)
    workflow.add_node("hygiene", hygiene_node)
    workflow.add_node("executor", executor_node)

    # 3. Define the routing
    workflow.set_entry_point("profiler")
    workflow.add_edge("profiler", "hygiene")
    workflow.add_edge("hygiene", "executor")
    workflow.add_edge("executor", END)

    # 4. Compile with the Human-in-the-Loop Interrupt
    app = workflow.compile(
        checkpointer=memory,
        interrupt_before=["executor"]  # This tells LangGraph to pause before running the executor
    )
    
    return app