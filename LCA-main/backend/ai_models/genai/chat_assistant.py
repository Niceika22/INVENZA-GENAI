"""
chat_assistant.py
=================
Core logic for the **"Ask Your Sustainability AI"** chat assistant.

Architecture rules
------------------
* The ML model (Random Forest + SHAP) is the *decision-maker*.
* This Generative-AI layer ONLY explains, summarises, and answers user
  questions using the already-computed model results passed in as
  ``analysis_context``.
* The LLM never invents new recommendations or applies rule-based logic.

The module exposes one public function:

    ``get_chat_response(user_question: str, analysis_context: dict) -> str``

It constructs a carefully constrained prompt, calls a pluggable LLM
backend (``generate_response``), and returns a natural-language answer.
"""

import json
import logging
import os
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# System prompt – constrains the LLM to explanation-only behaviour
# ------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a sustainability AI assistant.\n"
    "You must only explain and interpret the provided AI model results.\n"
    "Do not invent new recommendations.\n"
    "Do not apply rules.\n"
    "Base answers only on the given context.\n"
    "If the context does not contain enough information to answer the "
    "user's question, say so honestly.\n"
    "Use clear, concise language suitable for a technical sustainability report."
)


# ------------------------------------------------------------------
# Prompt construction
# ------------------------------------------------------------------
def _build_prompt(user_question: str, analysis_context: Dict[str, Any]) -> str:
    """
    Build the full prompt sent to the LLM.

    Parameters
    ----------
    user_question : str
        The question the user typed in the chat box.
    analysis_context : dict
        JSON-serialisable dict produced by the ML pipeline containing at
        least some of:
        - ``sustainability_score``  (float)
        - ``carbon_footprint``      (float)
        - ``top_drivers``           (list[str])
        - ``recommendation``        (str)

    Returns
    -------
    str
        A formatted prompt string.
    """

    context_block = json.dumps(analysis_context, indent=2, default=str)

    prompt = (
        f"{SYSTEM_PROMPT}\n\n"
        f"--- AI Model Analysis Results ---\n"
        f"{context_block}\n"
        f"--- End of Results ---\n\n"
        f"User Question: {user_question}\n\n"
        f"Provide a clear, detailed answer strictly based on the analysis "
        f"results above.  Reference specific numbers and drivers where "
        f"possible."
    )
    return prompt


# ------------------------------------------------------------------
# LLM back-end – placeholder / pluggable
# ------------------------------------------------------------------

def _extract_context_from_prompt(prompt: str) -> Dict[str, Any]:
    """Pull the JSON context block out of the formatted prompt."""
    try:
        start_marker = "--- AI Model Analysis Results ---\n"
        end_marker = "\n--- End of Results ---"
        json_str = prompt.split(start_marker)[1].split(end_marker)[0]
        return json.loads(json_str)
    except (IndexError, json.JSONDecodeError):
        return {}


def _extract_question_from_prompt(prompt: str) -> str:
    """Pull the user question out of the formatted prompt."""
    try:
        return prompt.split("User Question: ")[1].split("\n")[0].strip()
    except IndexError:
        return ""


def _detect_intent(question: str) -> str:
    """
    Simple keyword-based intent detection for the placeholder.

    Returns one of:
        'carbon'        – questions about carbon footprint
        'score'         – questions about sustainability score
        'drivers'       – questions about impact drivers / SHAP
        'recommendation'– questions about what to do / recommendations
        'reduce'        – questions about how to reduce / improve
        'compare'       – questions about comparing or benchmarking
        'summary'       – general overview / summary request
        'general'       – fallback for anything else
    """
    q = question.lower()

    # Order matters – more specific intents first
    if any(w in q for w in ["reduce", "lower", "decrease", "improve", "minimize", "cut down", "bring down"]):
        return "reduce"
    if any(w in q for w in ["carbon", "footprint", "co2", "emission", "co₂"]):
        return "carbon"
    if any(w in q for w in ["score", "rating", "sustainability score", "how sustainable"]):
        return "score"
    if any(w in q for w in ["driver", "factor", "impact", "shap", "why", "cause", "reason", "responsible"]):
        return "drivers"
    if any(w in q for w in ["recommend", "suggestion", "advise", "should i", "what can i", "what to do", "action"]):
        return "recommendation"
    if any(w in q for w in ["compare", "benchmark", "vs", "versus", "relative", "industry average"]):
        return "compare"
    if any(w in q for w in ["summary", "overview", "summarize", "tell me about", "explain everything", "full report"]):
        return "summary"

    return "general"


def _clean_recommendation(raw: str) -> str:
    """
    Tidy up the raw recommendation string from the ML pipeline so it
    reads naturally in conversation.  Strips the verbose model prefix
    and returns a concise, human-friendly sentence.
    """
    if not raw or raw == "N/A":
        return "No recommendation available."

    text = str(raw).strip()

    # The ML pipeline often returns something like:
    #   "Model recommendation label: recycling material (confidence 50.33%).
    #    Predicted sustainability score: 0.304. Primary impact driver ..."
    # We extract just the label and confidence for a clean summary,
    # and present the rest as supporting detail.

    # Try to extract the label portion.
    if "Model recommendation label:" in text:
        after_label = text.split("Model recommendation label:", 1)[1].strip()
        # Pull out the label and confidence
        if "." in after_label:
            label_part = after_label.split(".", 1)[0].strip()
            rest = after_label.split(".", 1)[1].strip()
        else:
            label_part = after_label
            rest = ""

        # Capitalize the label nicely.
        clean_label = label_part.rstrip(".")

        if rest:
            return f"The model recommends: {clean_label}. {rest}"
        return f"The model recommends: {clean_label}."

    return text


def _build_answer(intent: str, context: Dict[str, Any], question: str) -> str:
    """
    Build a tailored, natural-language answer based on the detected intent
    and the model context.  Every response is grounded exclusively in the
    provided analysis data.
    """
    score = context.get("sustainability_score", "N/A")
    footprint = context.get("carbon_footprint", "N/A")
    drivers = context.get("top_drivers", [])
    recommendation = _clean_recommendation(context.get("recommendation", "N/A"))

    # Clean up driver names for display (replace underscores with spaces).
    drivers_fmt = [d.replace("_", " ") for d in drivers] if drivers else []
    drivers_text = ", ".join(drivers_fmt) if drivers_fmt else "not available"
    top_driver_fmt = drivers_fmt[0] if drivers_fmt else "unknown"

    # ---- Intent-specific responses ----

    if intent == "carbon":
        lines = [
            f"Your estimated carbon footprint from the AI model is {footprint} kg CO₂e.",
            "",
        ]
        if drivers_fmt:
            lines.append(
                f"The SHAP explainability analysis identified {drivers_text} "
                f"as the main contributors to this value. Among these, "
                f"{top_driver_fmt} has the single largest impact on your "
                f"footprint according to the model."
            )
            lines.append("")
        if str(footprint).replace(".", "").isdigit():
            fp = float(footprint)
            if fp > 5000:
                lines.append(
                    "This is a notably high footprint. The model's "
                    "recommendation should be treated as a priority."
                )
            elif fp > 1000:
                lines.append(
                    "This is a moderate-to-high footprint. Targeted "
                    "optimization of the top driver could yield meaningful "
                    "reductions."
                )
            else:
                lines.append(
                    "This footprint is relatively moderate. Incremental "
                    "improvements in the top driver may still help."
                )
        return "\n".join(lines)

    if intent == "score":
        lines = [
            f"Your sustainability score predicted by the AI model is {score}.",
            "",
        ]
        if str(score).replace(".", "").isdigit():
            s = float(score)
            if s >= 0.7:
                lines.append(
                    "This indicates a strong sustainability profile "
                    "according to the model."
                )
            elif s >= 0.4:
                lines.append(
                    "This suggests a moderate sustainability level. "
                    "There is room for improvement."
                )
            else:
                lines.append(
                    "This indicates a low sustainability rating. "
                    "The model's recommendations deserve close attention."
                )
        if drivers_fmt:
            lines.append("")
            lines.append(
                f"The key factors influencing this score are: "
                f"{drivers_text}."
            )
        return "\n".join(lines)

    if intent == "drivers":
        if not drivers_fmt:
            return (
                "The SHAP explainability layer did not identify specific "
                "impact drivers for this run. This may happen when "
                "explainability data is unavailable."
            )
        lines = [
            "The SHAP explainability layer identified the following "
            "top impact drivers:",
            "",
        ]
        for i, d in enumerate(drivers_fmt, 1):
            lines.append(f"  {i}. {d}")
        lines.append("")
        lines.append(
            f"{top_driver_fmt.capitalize()} is the single most influential "
            f"factor. Changes in this variable will have the greatest effect "
            f"on both the sustainability score ({score}) and the carbon "
            f"footprint ({footprint} kg CO₂e)."
        )
        return "\n".join(lines)

    if intent == "recommendation":
        lines = [
            "The AI model's recommendation is:",
            "",
            f"  \"{recommendation}\"",
            "",
        ]
        if drivers_fmt:
            lines.append(
                f"This recommendation is driven by the model's analysis of "
                f"the top impact factors: {drivers_text}."
            )
            lines.append("")
        lines.append(
            f"Your current sustainability score is {score} and your carbon "
            f"footprint is {footprint} kg CO₂e. Following this recommendation "
            f"could improve both metrics."
        )
        return "\n".join(lines)

    if intent == "reduce":
        lines = [
            "Based on the AI model analysis, here is how you can work toward "
            "reducing your environmental impact:",
            "",
        ]
        if drivers_fmt:
            lines.append("Priority areas (ranked by SHAP impact):")
            lines.append("")
            for i, d in enumerate(drivers_fmt, 1):
                lines.append(
                    f"  {i}. {d.capitalize()} — reducing this will have a "
                    f"measurable effect on your footprint of "
                    f"{footprint} kg CO₂e."
                )
            lines.append("")
        lines.append(f"Model recommendation: {recommendation}")
        lines.append("")
        lines.append(
            f"Your current sustainability score is {score}. Addressing the "
            f"top driver ({top_driver_fmt}) is the highest-leverage action "
            f"identified by the model."
        )
        return "\n".join(lines)

    if intent == "compare":
        lines = [
            "Here is your current AI model assessment for comparison:",
            "",
            f"  Sustainability Score : {score}",
            f"  Carbon Footprint    : {footprint} kg CO₂e",
            f"  Top Drivers         : {drivers_text}",
            f"  Recommendation      : {recommendation}",
            "",
            "Note: Industry-level benchmarking data is not included in the "
            "current model context. To compare across industries, run "
            "assessments with different project parameters and review the "
            "results side by side.",
        ]
        return "\n".join(lines)

    if intent == "summary":
        lines = [
            "Here is a complete summary of your latest AI model analysis:",
            "",
            f"  Sustainability Score : {score}",
            f"  Carbon Footprint    : {footprint} kg CO₂e",
        ]
        if drivers_fmt:
            lines.append(f"  Top Impact Drivers  : {drivers_text}")
        lines.append(f"  Recommendation      : {recommendation}")
        lines.append("")
        lines.append(
            "All values above come directly from the machine-learning "
            "pipeline and SHAP explainability layer. No rules or "
            "assumptions were applied."
        )
        return "\n".join(lines)

    # ---- Fallback: general ----
    lines = [
        "Thank you for your question. Here is what the AI model analysis "
        "tells us:",
        "",
        f"Your sustainability score is {score} and your carbon footprint "
        f"is {footprint} kg CO₂e.",
    ]
    if drivers_fmt:
        lines.append(f"The main impact drivers are: {drivers_text}.")
    lines.append(f"The model recommends: {recommendation}.")
    lines.append("")
    lines.append("Feel free to ask more specific questions, for example:")
    lines.append("")
    lines.append("  - Why is my carbon footprint high?")
    lines.append("  - How can I reduce my impact?")
    lines.append("  - What does my sustainability score mean?")
    lines.append("  - Explain the top impact drivers.")
    return "\n".join(lines)


def generate_response(prompt: str) -> str:
    """
    Call a Large Language Model to produce a text completion.

    **Current implementation**: a smart *placeholder* that detects the
    user's intent and builds a tailored, context-aware response so the
    feature works end-to-end without an external API key.

    **To integrate a real LLM**, replace the body of this function with
    a call to OpenAI, Azure OpenAI, HuggingFace, or any other provider.

    Example (OpenAI)::

        import openai
        openai.api_key = os.getenv("OPENAI_API_KEY")
        resp = openai.ChatCompletion.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": prompt},
            ],
            temperature=0.4,
            max_tokens=512,
        )
        return resp.choices[0].message.content.strip()

    Parameters
    ----------
    prompt : str
        The full prompt including system instructions and context.

    Returns
    -------
    str
        The LLM-generated answer.
    """
    context = _extract_context_from_prompt(prompt)
    question = _extract_question_from_prompt(prompt)
    intent = _detect_intent(question)
    logger.info("Detected intent: %s for question: %s", intent, question[:80])
    return _build_answer(intent, context, question)


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------
def get_chat_response(user_question: str, analysis_context: Dict[str, Any]) -> str:
    """
    Main entry point used by the Django view.

    Parameters
    ----------
    user_question : str
        Free-text question from the user.
    analysis_context : dict
        Model results (score, footprint, drivers, recommendation).

    Returns
    -------
    str
        Natural-language answer.
    """
    prompt = _build_prompt(user_question, analysis_context)
    logger.info("Chat prompt constructed (%d chars)", len(prompt))
    response = generate_response(prompt)
    return response
