"""Strands AI Agent Router (FastAPI Blueprint).

Exposes endpoints for conversational AI turns with persistent session history,
session listing/retrieval/deletion, and structured AI output schema definitions.
"""

from __future__ import annotations

from typing import List
from fastapi import APIRouter, HTTPException

from server.schemas.agent_outputs import (
    AgentChatRequest,
    AgentChatResponse,
    AgentSessionHistoryResponse,
    AgentSessionSummary,
    get_registered_output_schemas,
)
from server.services.agent import (
    delete_agent_session_service,
    get_agent_session_history_service,
    list_agent_sessions_service,
    run_agent_chat_turn,
)

router = APIRouter(prefix="/api/agent", tags=["agent"])


@router.get("/schemas")
def get_agent_output_schemas():
    """Return Pydantic JSON schema definitions for all supported structured AI output types."""
    return get_registered_output_schemas()


@router.get("/sessions", response_model=List[AgentSessionSummary])
def list_sessions():
    """List saved Strands agent conversation sessions."""
    return list_agent_sessions_service()


@router.get("/sessions/{session_id}", response_model=AgentSessionHistoryResponse)
def get_session_history(session_id: str):
    """Retrieve full conversation history and typed UI outputs for a session."""
    try:
        return get_agent_session_history_service(session_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.delete("/sessions/{session_id}")
def delete_session(session_id: str):
    """Delete a persisted agent session."""
    try:
        return delete_agent_session_service(session_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/chat", response_model=AgentChatResponse)
def chat_with_agent(req: AgentChatRequest):
    """Run a Strands Agent turn while maintaining conversation history throughout the session."""
    try:
        return run_agent_chat_turn(
            message=req.message,
            session_id=req.session_id,
            model_id=req.model_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Agent execution failed: {exc}")
