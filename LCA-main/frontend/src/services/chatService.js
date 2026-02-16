/**
 * chatService.js
 * ===============
 * API service for the "Ask Your Sustainability AI" chat feature.
 *
 * Communicates with the Django backend endpoint:
 *     POST /api/chat/
 *
 * The service sends the user's question together with the latest
 * ML-model analysis context and returns the AI-generated explanation.
 */

import axios from 'axios';

/** Base URL for the chat endpoint. */
const CHAT_API_URL = 'http://localhost:8000/api/chat/';

/**
 * Send a chat message to the Sustainability AI assistant.
 *
 * @param   {string} question  – Free-text question from the user.
 * @param   {Object} context   – Model results object, e.g.
 *          { sustainability_score, carbon_footprint, top_drivers, recommendation }
 * @returns {Promise<string>}   The AI-generated answer string.
 */
export const sendMessage = async (question, context) => {
    try {
        const response = await axios.post(CHAT_API_URL, {
            question,
            context,
        });
        return response.data.answer;
    } catch (error) {
        console.error('Chat service error:', error);
        // Re-throw so the UI can display a user-friendly message.
        throw error;
    }
};
