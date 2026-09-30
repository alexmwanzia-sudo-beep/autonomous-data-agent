import os
from dotenv import load_dotenv
from graph import build_graph

# Load environment variables (Gemini API key)
load_dotenv("../.env") 

def run_test():
    app = build_graph()
    
    # LangGraph checkpoints require a thread ID to track memory for pauses
    config = {"configurable": {"thread_id": "test_thread_1"}}
    
    print("--- STARTING PIPELINE ---")
    # Start the graph, pointing to the CSV in the root folder
    initial_input = {"dataset_path": "../test_data.csv"} 
    
    # Run the graph until it hits the interrupt
    for event in app.stream(initial_input, config=config):
        for node_name, state_updates in event.items():
            print(f"Node '{node_name}' completed.")
            
    # The graph is now paused. Retrieve the memory state.
    current_state = app.get_state(config)
    print("\n--- GRAPH PAUSED ---")
    print(f"Next node pending execution: {current_state.next}")
    
    state_values = current_state.values
    print("\n--- AI CLEANING PROPOSALS ---")
    print(state_values.get("cleaning_proposals", "None generated"))
    
    print("\n--- AI PYTHON CODE ---")
    print(state_values.get("cleaning_code", "None generated"))
    
    print("\n--- SIMULATING HUMAN APPROVAL ---")
    # Update the state to simulate a user clicking "Approve" on the frontend
    app.update_state(config, {"human_approved": True})
    
    # Resume the graph by passing None as the input
    print("Resuming graph execution...")
    for event in app.stream(None, config=config):
        for node_name, state_updates in event.items():
            print(f"Node '{node_name}' completed.")
            
    final_state = app.get_state(config)
    print("\n--- FINAL PIPELINE STATUS ---")
    print(final_state.values.get("status"))

if __name__ == "__main__":
    run_test()