import cohere
import numpy as np
import streamlit as st
from dotenv import load_dotenv
import os

load_dotenv()
co = cohere.ClientV2(os.getenv("COHERE_API_KEY"))

# Conversation history - this is the memory we talked about
conversation_history = []

# Vocabulary list - grows as you chat
vocabulary = []

# System prompt - this shapes the entire personality of the app
SYSTEM_PROMPT = """You are a Spanish conversation tutor. You MUST follow these rules exactly:

1. ALWAYS respond in Spanish only. Maximum 2 short sentences.
2. ALWAYS end every single response with this exact separator on its own line: ---ENGLISH---
3. After ---ENGLISH--- write the English translation of your Spanish response.
4. If the user makes a grammar mistake, correct it in English before the ---ENGLISH--- separator.

Example of correct response format:
¡Hola! ¿Cómo estás hoy?
---ENGLISH---
Hello! How are you today?

Never skip the ---ENGLISH--- separator. Never write more than 2 sentences in Spanish."""

def chat(user_message, conversation_history):
    """Send message and get Spanish response"""
    conversation_history.append({
        "role": "user",
        "content": user_message
    })
    
    response = co.chat(
        model="command-a-03-2025",
        messages=[{"role": "system", "content": SYSTEM_PROMPT}] + conversation_history
    )
    
    spanish_reply = response.message.content[0].text
    
    conversation_history.append({
        "role": "assistant",
        "content": spanish_reply
    })
    
    # Second call just to translate
    translation_response = co.chat(
        model="command-a-03-2025",
        messages=[{
            "role": "user",
            "content": f"Translate this Spanish text to English. Reply with the translation only, nothing else: {spanish_reply}"
        }]
    )
    
    english_reply = translation_response.message.content[0].text
    
    return spanish_reply, english_reply, conversation_history

def cosine_similarity(vec1, vec2):
    """Calculate how similar two vectors are"""
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

def find_similar_words(target_word, top_n=5):
    """Use embeddings to find similar words from vocabulary"""
    
    if len(vocabulary) < 2:
        return "Keep chatting to build up your vocabulary first!"
    
    # Get embedding for the target word
    target_response = co.embed(
        texts=[target_word],
        model="embed-multilingual-v3.0",
        input_type="search_query"
    )
    target_vector = target_response.embeddings.float[0]

    
    # Get embeddings for entire vocabulary
    vocab_response = co.embed(
        texts=vocabulary,
        model="embed-multilingual-v3.0",
        input_type="search_document"
    )
    
    # Calculate similarity scores
    similarities = []
    for i, word in enumerate(vocabulary):
        if word != target_word:
            score = cosine_similarity(target_vector, vocab_response.embeddings.float[i])
            similarities.append((word, score))
    
    # Sort by similarity score, highest first
    similarities.sort(key=lambda x: x[1], reverse=True)
    
    # Return top results
    results = similarities[:top_n]
    output = f"\nWords most similar to '{target_word}':\n"
    for word, score in results:
        output += f"  {word} — similarity: {score:.2f}\n"
    return output

def main():
    print("=== Spanish Conversation Tutor ===")
    print("Commands:")
    print("  'similar: <word>' — find similar words using embeddings")
    print("  'vocab' — see your vocabulary list")
    print("  'quit' — exit")
    print("==================================\n")
    
    while True:
        user_input = input("You: ").strip()
        
        if not user_input:
            continue
            
        if user_input.lower() == "quit":
            print("¡Hasta luego!")
            break
            
        elif user_input.lower() == "vocab":
            print(f"\nYour vocabulary so far: {', '.join(vocabulary) if vocabulary else 'nothing yet!'}\n")
            
        elif user_input.lower().startswith("similar:"):
            target = user_input[8:].strip()
            print(find_similar_words(target))
            
        else:
            response = chat(user_input)
            print(f"\nTutor: {response}\n")

if __name__ == "__main__":
    main()