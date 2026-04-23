import cohere
import numpy as np
import streamlit as st
from dotenv import load_dotenv
import os

load_dotenv()
co = cohere.ClientV2(os.getenv("COHERE_API_KEY"))

# System prompt
SYSTEM_PROMPT = """You are a friendly Spanish conversation partner and tutor.
Always respond in Spanish using very simple, short sentences. Maximum 2 sentences.
If the user makes a grammar mistake, correct it briefly in English, then continue in Spanish.
Keep responses warm and encouraging."""

# Pre-built Spanish vocabulary list organized by category
VOCABULARY = [
    # Animals
    "perro", "gato", "caballo", "vaca", "pájaro", "pez", "tigre", "león",
    "elefante", "oso", "lobo", "conejo", "ratón", "serpiente", "mono",
    # Food
    "comida", "agua", "pan", "leche", "arroz", "pollo", "carne", "fruta",
    "verdura", "manzana", "naranja", "plátano", "tomate", "queso", "huevo",
    # Travel
    "hotel", "avión", "tren", "autobús", "aeropuerto", "maleta", "pasaporte",
    "mapa", "ciudad", "playa", "montaña", "museo", "restaurante", "calle",
    # Emotions
    "feliz", "triste", "enojado", "asustado", "sorprendido", "cansado",
    "emocionado", "nervioso", "contento", "aburrido", "tranquilo",
    # Common verbs
    "hablar", "comer", "beber", "dormir", "caminar", "correr", "leer",
    "escribir", "escuchar", "ver", "pensar", "aprender", "trabajar",
    # Family
    "familia", "madre", "padre", "hermano", "hermana", "abuelo", "abuela",
    "hijo", "hija", "amigo", "esposo", "esposa",
    # Numbers/Time
    "hoy", "mañana", "ayer", "tiempo", "hora", "día", "semana", "mes", "año"
]

def cosine_similarity(vec1, vec2):
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

@st.cache_resource
def get_vocabulary_embeddings():
    """Pre-compute embeddings for all vocabulary words once at startup"""
    response = co.embed(
        texts=VOCABULARY,
        model="embed-multilingual-v3.0",
        input_type="search_document"
    )
    return response.embeddings.float

def find_similar_words(target_word, seen_words, top_n=5):
    """Find unseen vocabulary words most similar to target"""
    vocab_embeddings = get_vocabulary_embeddings()
    
    target_response = co.embed(
        texts=[target_word],
        model="embed-multilingual-v3.0",
        input_type="search_query"
    )
    target_vector = target_response.embeddings.float[0]
    
    similarities = []
    for i, word in enumerate(VOCABULARY):
        if word.lower() not in [w.lower() for w in seen_words] and word.lower() != target_word.lower():
            score = cosine_similarity(target_vector, vocab_embeddings[i])
            similarities.append((word, score))
    
    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:top_n]

def chat(user_message, conversation_history):
    """Send message and get Spanish response plus English translation"""
    conversation_history.append({
        "role": "user",
        "content": user_message
    })
    
    # First call - get Spanish response
    response = co.chat(
        model="command-a-03-2025",
        messages=[{"role": "system", "content": SYSTEM_PROMPT}] + conversation_history
    )
    spanish_reply = response.message.content[0].text
    
    conversation_history.append({
        "role": "assistant",
        "content": spanish_reply
    })
    
    # Second call - translate to English
    translation_response = co.chat(
        model="command-a-03-2025",
        messages=[{
            "role": "user",
            "content": f"Translate this Spanish text to English. Reply with the translation only, nothing else: {spanish_reply}"
        }]
    )
    english_reply = translation_response.message.content[0].text
    
    return spanish_reply, english_reply, conversation_history

# ---- Streamlit UI ----

st.set_page_config(page_title="Spanish Tutor", page_icon="🇪🇸")
st.title("🇪🇸 Spanish Conversation Tutor")
st.caption("Powered by Cohere — chat in Spanish and discover new vocabulary")

# Initialize session state
if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = []
if "seen_words" not in st.session_state:
    st.session_state.seen_words = []
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar
with st.sidebar:
    st.header("📚 Vocabulary Tools")
    
    similar_input = st.text_input("Find similar words to:", placeholder="e.g. perro")
    
    if st.button("Find Similar Words") and similar_input:
        with st.spinner("Searching vocabulary using embeddings..."):
            results = find_similar_words(similar_input, st.session_state.seen_words)
            st.subheader(f"Words similar to '{similar_input}':")
            for word, score in results:
                st.metric(label=word, value=f"{score:.2f}", delta="similarity score")
    
    st.divider()
    st.subheader("Words you've seen:")
    if st.session_state.seen_words:
        st.write(", ".join(st.session_state.seen_words))
    else:
        st.caption("Start chatting to build your vocabulary!")

# Display chat history
for i, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message["role"] == "assistant" and message.get("english"):
            if st.button("🇬🇧 Show English", key=f"hist_{i}"):
                st.info(message["english"])

# Chat input
if user_input := st.chat_input("Escribe aquí... (Type here)"):
    with st.chat_message("user"):
        st.write(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})
    
    # Track vocabulary from user input
    for word in user_input.lower().split():
        clean = word.strip(".,!?;:")
        if clean and clean not in st.session_state.seen_words:
            st.session_state.seen_words.append(clean)
    
    # Get AI response
    with st.chat_message("assistant"):
        with st.spinner("Pensando..."):
            spanish_part, english_part, st.session_state.conversation_history = chat(
                user_input,
                st.session_state.conversation_history
            )
            st.write(spanish_part)
            
            msg_index = len(st.session_state.messages)
            if st.button("🇬🇧 Show English", key=f"eng_{msg_index}"):
                st.info(english_part)
    
    st.session_state.messages.append({
        "role": "assistant",
        "content": spanish_part,
        "english": english_part
    })
    
    # Track vocabulary from AI response
    for word in spanish_part.lower().split():
        clean = word.strip(".,!?;:¿¡")
        if clean and clean not in st.session_state.seen_words:
            st.session_state.seen_words.append(clean)