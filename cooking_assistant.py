"""
cooking_assistant.py — AI Cooking Assistant using LangChain
============================================================

WHAT THIS PROJECT IS:
  A multi-turn cooking assistant chatbot that can:
  - Suggest recipes based on ingredients you have
  - Adapt recipes for dietary restrictions
  - Answer cooking technique questions
  - Remember context across the conversation (e.g. "make it vegetarian")

  This is a standalone project — a cooking domain is easy to understand
  and lets us focus purely on learning LangChain concepts.

WHY LANGCHAIN:
  LangChain is a framework that provides ready-made components for
  common LLM application patterns:
  - Prompt templates (reusable, parameterised prompts)
  - Conversation memory (managing chat history)
  - Chains (linking multiple steps together)
  - Tools (letting the AI call functions)

  We'll build the same features TWO ways — raw API first, then LangChain —
  so you understand exactly what LangChain does under the hood.

HOW TO RUN:
  pip install -r requirements.txt
  export ANTHROPIC_API_KEY=your_key_here
  python cooking_assistant.py
"""

import os
import anthropic

# LangChain imports — explained in the README
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.chat_history import InMemoryChatMessageHistory


print("=" * 65)
print("COOKING ASSISTANT — LangChain vs Raw API Comparison")
print("=" * 65)


# ════════════════════════════════════════════════════════════════
# PART 1: RAW ANTHROPIC API
# Understanding the baseline before introducing LangChain
# ════════════════════════════════════════════════════════════════

print("\n\n📌 PART 1: Raw API — Simple Recipe Suggestion")
print("-" * 50)

def suggest_recipe_raw(ingredients: list[str], dietary: str = "none") -> str:
    """
    Suggest a recipe using the raw Anthropic API.
    No LangChain — just plain Python + the SDK.
    """
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    # We manually format the prompt as a string
    dietary_note = f"Dietary restriction: {dietary}" if dietary != "none" else ""
    prompt = f"""I have these ingredients: {', '.join(ingredients)}.
{dietary_note}
Suggest ONE simple recipe I can make. Include: dish name, cooking time, and 3-step instructions."""

    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=400,
        system="You are a helpful cooking assistant. Be concise and practical.",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.content[0].text


print("Asking for a recipe with: chicken, garlic, lemon, pasta")
result = suggest_recipe_raw(["chicken", "garlic", "lemon", "pasta"])
print(f"Answer:\n{result[:300]}...")


# ════════════════════════════════════════════════════════════════
# PART 2: LANGCHAIN PROMPT TEMPLATES
# Reusable, parameterised prompts
# ════════════════════════════════════════════════════════════════

print("\n\n📌 PART 2: LangChain PromptTemplate")
print("-" * 50)
print("What it does: defines a reusable prompt with variable slots")
print("Advantage: one template, used for many different inputs\n")

# Create the LLM object (LangChain's wrapper around Claude)
llm = ChatAnthropic(
    model="claude-sonnet-4-20250514",
    anthropic_api_key=os.environ["ANTHROPIC_API_KEY"],
    max_tokens=400
)

# ChatPromptTemplate: a reusable prompt with {variable} placeholders
# You define it once, then fill in the variables each time you use it
recipe_template = ChatPromptTemplate.from_messages([
    # SystemMessage: sets the AI's behaviour/persona
    ("system", "You are a {cuisine_style} cooking expert. Be concise and practical."),

    # HumanMessage template with {variable} placeholders
    ("human", """I have: {ingredients}
Dietary restriction: {dietary}
Suggest ONE recipe. Include: dish name, cooking time, and 3-step instructions.""")
])

# Build a "chain" by piping the template into the LLM
# The | operator (pipe) means: output of left → input of right
recipe_chain = recipe_template | llm

# Invoke the chain — fill in all {variables}
response = recipe_chain.invoke({
    "cuisine_style": "Italian",
    "ingredients": "chicken, garlic, lemon, pasta",
    "dietary": "none"
})
print("Italian style result:")
print(response.content[:300] + "...")

# Same template, different variables — no code changes needed
response2 = recipe_chain.invoke({
    "cuisine_style": "Asian",
    "ingredients": "tofu, soy sauce, ginger, rice",
    "dietary": "vegetarian"
})
print("\nAsian vegetarian result:")
print(response2.content[:200] + "...")

print("\n✅ Key point: one template, two very different recipes")
print("   Raw API: you'd manually format different strings each time")
print("   LangChain: just change the variables")


# ════════════════════════════════════════════════════════════════
# PART 3: CONVERSATION MEMORY
# The core advantage of LangChain for chatbots
# ════════════════════════════════════════════════════════════════

print("\n\n📌 PART 3: Conversation Memory")
print("-" * 50)

# ── First, the RAW API way (manual history) ───────────────────────
print("RAW API: Manual history management")
print("(You have to maintain and pass the history array yourself)\n")

def raw_cooking_chat():
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    history = []  # We manually maintain this list

    conversation = [
        "I have salmon and dill. What can I make?",
        "Can you make it work without butter? I'm dairy-free.",
        "How long does salmon keep in the fridge?"
    ]

    for user_msg in conversation:
        # Add user message to history
        history.append({"role": "user", "content": user_msg})

        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=200,
            system="You are a helpful cooking assistant. Be concise.",
            messages=history  # We send the FULL history every time
        )

        assistant_msg = response.content[0].text
        # Add AI response to history (so next turn includes it)
        history.append({"role": "assistant", "content": assistant_msg})

        print(f"  You: {user_msg}")
        print(f"  AI:  {assistant_msg[:120]}...\n")

raw_cooking_chat()


# ── LangChain way (automatic memory) ─────────────────────────────
print("\nLANGCHAIN: Automatic memory management")
print("(LangChain handles the history — you just call chain.invoke)\n")

def langchain_cooking_chat():
    history = InMemoryChatMessageHistory()

    chat_template = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful cooking assistant. Be concise."),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}")
    ])

    chain = chat_template | llm

    def chat(user_message: str) -> str:
        response = chain.invoke({
            "history": history.messages,
            "input": user_message
        })
        history.add_user_message(user_message)
        history.add_ai_message(response.content)
        return response.content

    conversation = [
        "I have salmon and dill. What can I make?",
        "Can you make it work without butter? I'm dairy-free.",
        "How long does salmon keep in the fridge?"
    ]

    for msg in conversation:
        reply = chat(msg)
        print(f"  You: {msg}")
        print(f"  AI:  {reply[:120]}...\n")

langchain_cooking_chat()


# ════════════════════════════════════════════════════════════════
# PART 4: SUMMARY MEMORY (for longer conversations)
# ════════════════════════════════════════════════════════════════

print("\n📌 PART 4: Summary Memory (for long conversations)")
print("-" * 50)
print("""
Problem with ConversationBufferMemory:
  - It stores EVERYTHING verbatim
  - Long conversations → huge history → eventually exceeds context window
  - Each API call sends more and more tokens → expensive

Solution: ConversationSummaryMemory
  - After each turn, uses an LLM to write a SUMMARY of the conversation so far
  - Instead of "You said X, AI said Y, You said Z, AI said W..."
  - It stores "User is cooking salmon, prefers dairy-free options, asked about storage"
  - Much more compact — can handle very long conversations

When to use which:
  Buffer Memory    → short conversations, exact history matters, < 10 turns
  Summary Memory   → long conversations, general context is enough, > 10 turns
""")


# ════════════════════════════════════════════════════════════════
# PART 5: WHEN TO USE LANGCHAIN VS RAW API
# ════════════════════════════════════════════════════════════════

print("\n📌 PART 5: Decision Guide — LangChain vs Raw API")
print("-" * 50)
print("""
USE RAW API WHEN:
  ✓ You only use one LLM provider (no need to swap)
  ✓ You need precise control over every prompt
  ✓ Simple single-turn tasks (one question → one answer)
  ✓ You want minimal dependencies and easier debugging
  ✓ Production systems where you need to understand exactly what's sent

USE LANGCHAIN WHEN:
  ✓ You want to swap between Claude / GPT-4 / Gemini without rewriting
  ✓ You need reusable prompt templates across many use cases
  ✓ Building chatbots where memory management is a pain
  ✓ Building RAG pipelines (LangChain has good document loaders)
  ✓ Rapid prototyping where developer speed > fine-grained control

INTERVIEW ANSWER:
  "I understand both approaches. For production systems I prefer the native
  SDK for control and debuggability. I use LangChain when I need to
  standardise across multiple LLM providers or when its pre-built components
  (like document loaders for RAG) genuinely save time."
""")

print("✅ All demonstrations complete.")
