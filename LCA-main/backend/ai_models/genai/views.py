"""
views.py  –  REST API for the "Ask Your Sustainability AI" chat feature.
=====================================================================

Endpoint
--------
POST /api/chat/

Request body (JSON)::

    {
        "question": "Why is my carbon footprint high?",
        "context": {
            "sustainability_score": 0.72,
            "carbon_footprint": 1250,
            "top_drivers": ["energy_kwh", "waste_kg"],
            "recommendation": "recycling material"
        }
    }

Response (JSON)::

    {
        "answer": "The analysis indicates that energy consumption is the ..."
    }

Architecture
------------
* The ML model is the decision-maker.
* This GenAI layer **only explains** the model results.
"""

import logging

from rest_framework.decorators import api_view, permission_classes
from rest_framework.permissions import AllowAny
from rest_framework.response import Response
from rest_framework import status

from .chat_assistant import get_chat_response

logger = logging.getLogger(__name__)


@api_view(["POST"])
@permission_classes([AllowAny])
def chat_view(request):
    """
    Handle a user chat message and return an AI-generated explanation.

    Expected POST body keys:
        - ``question``  (str, required)  – the user's natural-language question.
        - ``context``   (dict, required) – model results to explain.

    Returns:
        200 – ``{ "answer": "..." }``
        400 – ``{ "error": "..." }``
        500 – ``{ "error": "..." }``
    """

    # ------------------------------------------------------------------
    # 1.  Validate incoming payload
    # ------------------------------------------------------------------
    question = request.data.get("question", "").strip()
    analysis_context = request.data.get("context")

    if not question:
        return Response(
            {"error": "The 'question' field is required and must not be empty."},
            status=status.HTTP_400_BAD_REQUEST,
        )

    if not isinstance(analysis_context, dict) or not analysis_context:
        return Response(
            {"error": "The 'context' field must be a non-empty JSON object containing model results."},
            status=status.HTTP_400_BAD_REQUEST,
        )

    # ------------------------------------------------------------------
    # 2.  Generate the answer via the chat assistant
    # ------------------------------------------------------------------
    try:
        answer = get_chat_response(
            user_question=question,
            analysis_context=analysis_context,
        )
    except Exception as exc:
        logger.exception("Chat assistant error: %s", exc)
        return Response(
            {"error": "An internal error occurred while generating the response."},
            status=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )

    # ------------------------------------------------------------------
    # 3.  Return the answer
    # ------------------------------------------------------------------
    return Response({"answer": answer}, status=status.HTTP_200_OK)
