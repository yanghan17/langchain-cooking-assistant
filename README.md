# LangChain Cooking Assistant

A multi-turn AI cooking assistant that demonstrates core LangChain concepts by building the same features twice — once with the raw Anthropic SDK, then with LangChain — so you can see exactly what the framework adds.

---

## Overview

The app itself is a cooking assistant: give it ingredients, get recipe suggestions, ask follow-up questions. It remembers context across the conversation — "make it dairy-free" correctly refers back to the recipe mentioned two turns earlier.

The real purpose is the side-by-side comparison. Every feature is implemented two ways so the LangChain abstractions are never magic — you always know what they replace.

```
Part 1: Raw API — simple recipe suggestion (baseline, no LangChain)
Part 2: LangChain PromptTemplate — reusable parameterised prompts
Part 3: Conversation memory — raw API (manual history) vs LangChain (automatic)
Part 4: Summary memory — when to use it over buffer memory
Part 5: Decision guide — when LangChain is worth it vs raw SDK
```

The script runs all five parts sequentially and prints results. Read the output alongside the code.

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| LLM framework | LangChain v1.x |
| AI model | Claude (Anthropic API) |
| LangChain Claude wrapper | langchain-anthropic |
| Language | Python 3.11+ |

---

## Project Structure

```
langchain-cooking-assistant/
├── cooking_assistant.py    # All five parts with detailed comments
├── requirements.txt        # Python dependencies
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.11+
- An Anthropic API key — get one at [console.anthropic.com](https://console.anthropic.com)

### Installation

**1. Clone the repository**
```powershell
git clone https://github.com/yanghan17/langchain-cooking-assistant.git
cd langchain-cooking-assistant
```

**2. Create and activate a virtual environment**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**3. Install dependencies**
```powershell
pip install -r requirements.txt
pip install langchain-community
```

Note: LangChain splits its packages across multiple installs. If you hit any `ModuleNotFoundError`, install the missing package directly with pip.

### Setting Your API Key

**PowerShell (per session):**
```powershell
$env:ANTHROPIC_API_KEY = "sk-ant-your-key-here"
```

**PowerShell (permanent — recommended):**

Open your PowerShell profile:
```powershell
notepad $PROFILE
```

If the file does not exist, create it first:
```powershell
New-Item -Path $PROFILE -Type File -Force
notepad $PROFILE
```

Add this line, save and close:
```
$env:ANTHROPIC_API_KEY = "sk-ant-your-key-here"
```

Verify it is set:
```powershell
echo $env:ANTHROPIC_API_KEY
```

### Run

```powershell
python cooking_assistant.py
```

The script runs all five parts automatically and prints results to the terminal. No user input required — conversations are pre-written so you can focus on reading the output and comparing approaches.

---

## What Each Part Demonstrates

### Part 1 — Raw API baseline
A plain recipe suggester using the Anthropic SDK directly. No LangChain. This is the reference point for every comparison that follows.

### Part 2 — PromptTemplate
The same recipe suggester, but the prompt is a reusable template with `{variable}` placeholders. One template used with different cuisine styles and ingredients — change the variables, not the code.

```python
template = ChatPromptTemplate.from_messages([
    ("system", "You are a {cuisine_style} cooking expert."),
    ("human", "I have: {ingredients}. Dietary: {dietary}. Suggest one recipe.")
])
chain = template | llm
chain.invoke({"cuisine_style": "Italian", "ingredients": "pasta, tomato", "dietary": "none"})
```

### Part 3 — Conversation Memory
A three-turn cooking conversation built two ways:

**Raw API:** you maintain a `history` list manually and pass it on every request.

**LangChain:** `InMemoryChatMessageHistory` stores messages automatically. You call `.add_user_message()` and `.add_ai_message()` after each turn — LangChain injects the full history into the next prompt via `MessagesPlaceholder`.

The AI correctly understands "make it dairy-free" as referring to the salmon dish mentioned two turns earlier — because the full history is in context.

### Part 4 — Summary Memory
Explains the tradeoff between buffer memory (keeps everything verbatim, grows without limit) and summary memory (periodically summarises old turns, stays compact). Buffer memory is fine for short sessions; summary memory handles long conversations without hitting token limits.

### Part 5 — Decision Guide
Honest assessment of when LangChain is worth using versus the raw SDK — including what to say in interviews.

---

## LangChain Version Note

This project was updated for **LangChain v1.x**. The `ConversationBufferMemory` class was removed in v1.0 — this project uses `InMemoryChatMessageHistory` from `langchain_core.chat_history` instead, which is the modern equivalent.

If you see import errors related to `langchain.memory`, ensure you are on v1.x and using the imports as written in `cooking_assistant.py`.

---

## Key Concepts

**LangChain** — a framework for building LLM applications. Provides reusable components for prompt templates, memory, chains, and tool use. Most useful when you need to swap LLM providers or want pre-built RAG pipeline components.

**ChatPromptTemplate** — a reusable prompt with `{variable}` slots. Define once, fill in variables at call time. Keeps prompts centralised and testable.

**MessagesPlaceholder** — a slot in a prompt template where a list of message objects (conversation history) is automatically inserted.

**The pipe operator (`|`)** — LangChain's syntax for chaining components. `prompt | llm | parser` means: output of prompt → input of llm → output of llm → input of parser. Function composition with cleaner syntax.

**InMemoryChatMessageHistory** — stores conversation history as a list of `HumanMessage` and `AIMessage` objects. The modern replacement for `ConversationBufferMemory` in LangChain v1.x.

**Token limits** — LLMs can only read a certain amount of text per request. Long conversations eventually exceed this limit. Memory strategies (buffer vs summary) exist to stay within bounds while preserving relevant context.

---

## License

MIT
