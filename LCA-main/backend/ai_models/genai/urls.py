"""
urls.py  –  URL routing for the GenAI chat assistant.
=====================================================

Wire this into the project-level ``urls.py`` with::

    path('api/chat/', include('ai_models.genai.urls')),
"""

from django.urls import path
from .views import chat_view

urlpatterns = [
    # POST /api/chat/  →  chat_view
    path("", chat_view, name="chat"),
]
