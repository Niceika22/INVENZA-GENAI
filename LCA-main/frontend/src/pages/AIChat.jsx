/**
 * AIChat.jsx
 * ==========
 * "Ask Your Sustainability AI" – interactive chat page.
 *
 * Architecture rules
 * ------------------
 *  • The ML model (Random Forest + SHAP) is the decision-maker.
 *  • The Generative-AI layer here ONLY explains & interprets model results.
 *  • Every message to the backend carries the latest analysis context
 *    loaded from localStorage so the LLM can reference concrete numbers.
 *
 * UI behaviour
 * ------------
 *  • ChatGPT-style message bubbles (user vs. AI).
 *  • Persistent chat history in component state.
 *  • Loading spinner while waiting for a response.
 *  • Graceful error handling with inline alerts.
 */

import React, { useState, useEffect, useRef } from 'react';
import { sendMessage } from '../services/chatService';

/* ------------------------------------------------------------------ */
/*  Default (fallback) analysis context                                */
/* ------------------------------------------------------------------ */
const DEFAULT_CONTEXT = {
    sustainability_score: 'N/A',
    carbon_footprint: 'N/A',
    top_drivers: [],
    recommendation: 'N/A',
};

/* ------------------------------------------------------------------ */
/*  Component                                                          */
/* ------------------------------------------------------------------ */
const AIChat = () => {
    /* ---- state ---- */
    const [messages, setMessages] = useState([]);         // { role, text }
    const [input, setInput] = useState('');
    const [loading, setLoading] = useState(false);
    const [context, setContext] = useState(DEFAULT_CONTEXT);
    const [error, setError] = useState(null);

    /* ref to auto-scroll to latest message */
    const messagesEndRef = useRef(null);

    /* ---- load latest analysis on mount ---- */
    useEffect(() => {
        try {
            const stored = localStorage.getItem('lastResult');
            if (stored) {
                const parsed = JSON.parse(stored);

                // The API response nests values inside results, analysis,
                // and ai_recommendation. Extract them into the flat shape
                // the chat backend expects.
                const results = parsed.results || {};
                const analysis = parsed.analysis || {};
                const aiRec = parsed.ai_recommendation || {};
                const explanations = aiRec.explanation || [];

                setContext({
                    sustainability_score:
                        analysis.average_score ??
                        results.sustainability_score ??
                        'N/A',
                    carbon_footprint:
                        results.carbon_footprint ?? 'N/A',
                    top_drivers: explanations.map((e) => e.feature),
                    recommendation:
                        aiRec.recommendation ??
                        results.recommendation ??
                        'N/A',
                });
            }
        } catch (err) {
            console.warn('Could not parse lastResult from localStorage', err);
        }

        // Welcome message
        setMessages([
            {
                role: 'ai',
                text:
                    'Hello! I am your **Sustainability AI Assistant**. ' +
                    'Ask me anything about your latest LCA analysis — ' +
                    'I will explain the model results, scores, and impact drivers.',
            },
        ]);
    }, []);

    /* ---- auto-scroll on new messages ---- */
    useEffect(() => {
        messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    }, [messages]);

    /* ---- send handler ---- */
    const handleSend = async () => {
        const question = input.trim();
        if (!question || loading) return;

        // Push user message
        setMessages((prev) => [...prev, { role: 'user', text: question }]);
        setInput('');
        setError(null);
        setLoading(true);

        try {
            const answer = await sendMessage(question, context);
            setMessages((prev) => [...prev, { role: 'ai', text: answer }]);
        } catch (err) {
            console.error(err);
            setError('Something went wrong. Please try again.');
            setMessages((prev) => [
                ...prev,
                { role: 'ai', text: 'Sorry, I was unable to process your request.' },
            ]);
        } finally {
            setLoading(false);
        }
    };

    /* ---- keyboard shortcut (Enter to send) ---- */
    const handleKeyDown = (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            handleSend();
        }
    };

    /* ================================================================ */
    /*  RENDER                                                           */
    /* ================================================================ */
    return (
        <div className="chat-page">
            {/* --- Header --- */}
            <div className="page-header">
                <div>
                    <h2 className="page-title">🤖 Ask Your Sustainability AI</h2>
                    <p className="page-subtitle">
                        Explains model predictions, scores &amp; impact drivers
                    </p>
                </div>
            </div>

            {/* --- Context badge --- */}
            <div className="chat-context-badge mb-3">
                <span className="badge bg-success me-2">
                    Score: {context.sustainability_score}
                </span>
                <span className="badge bg-secondary me-2">
                    CO₂: {context.carbon_footprint} kg
                </span>
                {context.top_drivers?.length > 0 && (
                    <span className="badge bg-info text-dark">
                        Drivers: {context.top_drivers.join(', ')}
                    </span>
                )}
            </div>

            {/* --- Error alert --- */}
            {error && (
                <div className="alert alert-danger py-2" role="alert">
                    {error}
                </div>
            )}

            {/* --- Messages area --- */}
            <div className="chat-messages">
                {messages.map((msg, idx) => (
                    <div
                        key={idx}
                        className={`chat-bubble ${msg.role === 'user' ? 'chat-bubble-user' : 'chat-bubble-ai'}`}
                    >
                        <div className="chat-bubble-label">
                            {msg.role === 'user' ? 'You' : 'AI Assistant'}
                        </div>
                        <div className="chat-bubble-text">{msg.text}</div>
                    </div>
                ))}

                {/* Loading indicator */}
                {loading && (
                    <div className="chat-bubble chat-bubble-ai">
                        <div className="chat-bubble-label">AI Assistant</div>
                        <div className="chat-bubble-text">
                            <div className="spinner-border spinner-border-sm text-success me-2" role="status" />
                            Thinking…
                        </div>
                    </div>
                )}

                <div ref={messagesEndRef} />
            </div>

            {/* --- Input bar --- */}
            <div className="chat-input-bar">
                <textarea
                    className="form-control chat-textarea"
                    rows="1"
                    placeholder="Ask about your sustainability results…"
                    value={input}
                    onChange={(e) => setInput(e.target.value)}
                    onKeyDown={handleKeyDown}
                    disabled={loading}
                />
                <button
                    className="btn btn-success chat-send-btn"
                    onClick={handleSend}
                    disabled={loading || !input.trim()}
                    title="Send message"
                >
                    {loading ? (
                        <span className="spinner-border spinner-border-sm" role="status" />
                    ) : (
                        'Send'
                    )}
                </button>
            </div>
        </div>
    );
};

export default AIChat;
