"""LangGraph node implementations for the Talent Market Scout Agent.

Purpose: Houses intake, search, analysis, and brief-generation graph nodes.
Inputs: Typed graph state dictionaries.
Outputs: Partial state updates and LangGraph routing commands/interrupts.
Why it exists: Keeps graph node logic modular and decoupled from graph wiring.
"""
