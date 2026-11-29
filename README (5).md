# 🤖 Multi-Agent AI Customer Support Assistant using RAG and LLM

An intelligent **AI-powered customer support chatbot** for an e-commerce company, **TechMart Electronics**.

This project combines **Retrieval-Augmented Generation (RAG)**, **Large Language Models (LLMs)**, **intent detection**, **multi-agent routing**, **FAISS vector search**, **Sentence Transformers**, and **conversation memory** to provide accurate, context-aware, and knowledge-based customer support.

---

## 📌 Table of Contents

* [Project Overview](#-project-overview)
* [Problem Statement](#-problem-statement)
* [Objectives](#-objectives)
* [Key Features](#-key-features)
* [Technology Stack](#-technology-stack)
* [System Architecture](#-system-architecture)
* [How the Project Works](#-how-the-project-works)
* [Step-by-Step Workflow](#-step-by-step-workflow)
* [Knowledge Base](#-knowledge-base)
* [RAG Pipeline](#-rag-pipeline)
* [Multi-Agent Architecture](#-multi-agent-architecture)
* [Conversation Memory](#-conversation-memory)
* [Project Structure](#-project-structure)
* [Installation](#-installation)
* [API Key Setup](#-api-key-setup)
* [Running the Project](#-running-the-project)
* [Example Queries](#-example-queries)
* [Sample Output](#-sample-output)
* [Important Components](#-important-components)
* [Advantages](#-advantages)
* [Limitations](#-limitations)
* [Future Improvements](#-future-improvements)
* [Conclusion](#-conclusion)
* [Author](#-author)

---

# 📖 Project Overview

The **Multi-Agent AI Customer Support Assistant** is designed to automate customer support for an e-commerce company.

The system allows customers to ask questions related to:

* Refunds
* Billing
* Products
* Pricing
* Shipping
* Warranty
* Installation
* Login and password problems
* Technical issues
* Complaints
* General FAQs

Instead of directly asking an LLM to answer a question, the system first retrieves relevant information from the company's knowledge base.

The retrieved information is then provided to the selected specialized agent and finally sent to the **Gemini LLM**, which generates the final response.

This approach helps reduce unsupported or fabricated answers and improves the relevance of customer responses.

The project uses a structured company knowledge base, converts documents into embeddings using **`all-MiniLM-L6-v2`**, and stores those embeddings in a **FAISS vector database** for semantic search.

---

# ❗ Problem Statement

Traditional customer support systems may struggle to provide fast, accurate, and context-aware responses.

Customers can ask different types of questions, such as:

* "What is your refund policy?"
* "How much does SmartPhone X1 cost?"
* "My password is not working."
* "How long does shipping take?"
* "I want to complain about your service."

A single general-purpose chatbot may provide irrelevant or unsupported answers.

Another major problem with general AI chatbots is that they may generate information that is not actually present in the company's policies or product documentation.

This project solves this problem by:

1. Detecting the customer's intent.
2. Selecting the appropriate specialized agent.
3. Retrieving relevant information from the company knowledge base.
4. Providing the retrieved information to the LLM.
5. Generating a concise and knowledge-based response.
6. Maintaining recent conversation history.

The goal is to provide **reliable, relevant, concise, and efficient customer support**.

---

# 🎯 Objectives

The main objectives of this project are:

* Build an AI-powered customer support chatbot.
* Implement Retrieval-Augmented Generation.
* Retrieve relevant information using semantic search.
* Use FAISS as a vector database.
* Generate text embeddings using Sentence Transformers.
* Detect customer intent.
* Route queries to specialized agents.
* Use Gemini LLM for response generation.
* Maintain short-term conversation memory.
* Provide source documents with responses.
* Create an interactive chatbot using Gradio.
* Reduce unsupported or fabricated AI responses.

---

# ✨ Key Features

### 1. 🔎 Retrieval-Augmented Generation

The system retrieves relevant information from the company knowledge base before generating an answer.

### 2. 🤖 Multi-Agent Architecture

Different types of customer queries are handled by specialized agents.

### 3. 🧠 Intent Detection

Customer queries are classified into different categories such as:

* Billing
* Technical
* Product
* Complaint
* FAQ

### 4. 📚 Knowledge Base

The project contains company information related to:

* FAQs
* Refund policy
* Shipping policy
* Warranty
* Pricing
* Products
* Installation
* User manual

### 5. ⚡ FAISS Vector Search

FAISS is used to efficiently search for relevant document chunks.

### 6. 🔤 Sentence Transformers

The project uses:

`sentence-transformers/all-MiniLM-L6-v2`

to convert text into numerical embeddings.

### 7. 💬 Conversation Memory

Recent conversations are stored so the system can maintain short-term context.

### 8. 🌐 Gradio Interface

A simple chatbot interface allows users to interact with the system naturally.

### 9. 📄 Source Information

The response also displays the source documents used to generate the answer.

---

# 🛠️ Technology Stack

| Technology            | Purpose                       |
| --------------------- | ----------------------------- |
| Python                | Main programming language     |
| Google Gemini         | Large Language Model          |
| RAG                   | Knowledge-grounded generation |
| Sentence Transformers | Text embeddings               |
| all-MiniLM-L6-v2      | Embedding model               |
| FAISS                 | Vector database               |
| NumPy                 | Numerical operations          |
| Pandas                | Data handling                 |
| PyPDF                 | PDF document processing       |
| Gradio                | Chatbot interface             |
| Google Colab          | Development environment       |

---

# 🏗️ System Architecture

The overall architecture of the project can be understood as:

```text
                    User Query
                        │
                        ▼
                ┌───────────────┐
                │ Intent        │
                │ Detection     │
                └───────┬───────┘
                        │
                        ▼
                ┌───────────────┐
                │ Agent Router  │
                └───────┬───────┘
                        │
        ┌───────────────┼────────────────┐
        ▼               ▼                ▼
    Billing         Technical        Product
     Agent            Agent           Agent
        │               │                │
        └───────────────┼────────────────┘
                        ▼
                ┌───────────────┐
                │ Query         │
                │ Embedding     │
                └───────┬───────┘
                        │
                        ▼
                ┌───────────────┐
                │ FAISS Vector  │
                │ Database      │
                └───────┬───────┘
                        │
                        ▼
                Relevant Context
                        │
                        ▼
                ┌───────────────┐
                │ Conversation  │
                │ Memory        │
                └───────┬───────┘
                        │
                        ▼
                ┌───────────────┐
                │ Gemini LLM    │
                └───────┬───────┘
                        │
                        ▼
                 Final Response
                        │
                        ▼
                Gradio Chatbot
```

---

# 🔄 How the Project Works

The complete system works in several stages.

## Step 1: Install Required Libraries

The project installs the required Python libraries:

```bash
pip install -U google-genai
pip install sentence-transformers
pip install faiss-cpu
pip install pypdf
pip install gradio
pip install pandas
pip install numpy
```

These libraries provide the functionality required for:

* Gemini API
* Embeddings
* Vector search
* PDF processing
* Chatbot interface
* Data processing

The original notebook installs these packages at the beginning of the workflow.

---

# Step 2: Import Libraries

The project imports:

```python
import os
import re
import json
import numpy as np
import pandas as pd

from pathlib import Path
from datetime import datetime

from pypdf import PdfReader
import faiss

from sentence_transformers import SentenceTransformer
import gradio as gr
```

These libraries support document processing, embeddings, vector search, memory, and the chatbot interface.

---

# Step 3: Configure Gemini API

The Gemini API key is entered securely using `getpass`.

```python
from getpass import getpass
from google import genai

GEMINI_API_KEY = getpass("Enter your Gemini API Key: ")

client = genai.Client(api_key=GEMINI_API_KEY)
```

### Important

Never upload your real API key to GitHub.

Do **not** write:

```python
GEMINI_API_KEY = "your-real-api-key"
```

Instead, use an environment variable or secure secret.

---

# Step 4: Create Project Directories

The project creates the following directories:

```text
customer_support_ai/
│
├── knowledge_base/
├── vectorstore/
├── data/
└── logs/
```

The notebook creates these folders automatically.

### Purpose

**knowledge_base/**

Contains company documents.

**vectorstore/**

Stores the FAISS index and chunk metadata.

**data/**

Can be used for additional datasets.

**logs/**

Can be used to store application logs.

---

# Step 5: Create the Knowledge Base

The project creates company documents containing information about TechMart Electronics.

The knowledge base includes:

```text
FAQ.txt
RefundPolicy.txt
ShippingPolicy.txt
Warranty.txt
Pricing.txt
Products.txt
InstallationGuide.txt
UserManual.txt
```

These documents contain information about customer support hours, refunds, shipping, warranty, products, pricing, installation, and troubleshooting.

Example:

```text
TechMart Electronics - Refund Policy

Customers can request a refund within 7 days
of receiving an eligible product.

Products must be unused and returned
in their original condition.
```

---

# Step 6: Load Documents

The `load_documents()` function reads the documents from the knowledge base.

It supports:

* `.txt`
* `.pdf`

For TXT files, the system reads the text directly.

For PDF files, `PdfReader` extracts the text.

The notebook loads **8 documents** from the knowledge base.

---

# Step 7: Split Documents into Chunks

Large documents are divided into smaller chunks.

The project uses:

```python
chunk_size = 500
overlap = 100
```

The purpose of overlapping chunks is to preserve contextual information between neighboring chunks.

The project creates **12 chunks** from the loaded documents.

---

# Step 8: Generate Embeddings

Each document chunk is converted into a numerical vector.

The project uses:

```text
sentence-transformers/all-MiniLM-L6-v2
```

Example:

```python
embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)
```

The generated embeddings have a dimension of **384** in the notebook.

### What is an embedding?

An embedding represents text as numbers.

For example:

```text
"What is the refund policy?"
             ↓
       Text Embedding
             ↓
[0.12, -0.34, 0.56, ...]
```

Similar meanings produce vectors that are closer together.

---

# Step 9: Create FAISS Vector Database

The embeddings are stored in a FAISS index.

The project uses:

```python
index = faiss.IndexFlatL2(embedding_dimension)
```

The vectors are added to the index:

```python
index.add(
    np.array(embeddings).astype("float32")
)
```

The notebook creates a FAISS database containing **12 vectors**.

---

# Step 10: Retrieve Relevant Documents

When a user asks a question, the question is converted into an embedding.

FAISS then searches for the most relevant document chunks.

The retrieval function uses:

```python
retrieve_documents(query, top_k=3)
```

Later, the final answer-generation pipeline retrieves:

```python
top_k=4
```

The retrieved documents contain:

* Source
* Text
* Distance

The distance value indicates how close the retrieved vector is to the query vector.

---

# Step 11: Detect User Intent

The project uses keyword-based intent detection.

The main intents are:

```text
billing
technical
product
complaint
faq
```

Examples:

### Billing

Keywords include:

```text
payment
invoice
refund
charge
money
```

### Technical

Keywords include:

```text
login
password
error
bug
installation
crash
```

### Product

Keywords include:

```text
product
price
pricing
feature
model
availability
compare
specification
```

### Complaint

Keywords include:

```text
complaint
angry
bad service
unhappy
disappointed
terrible
worst
problem
```

### FAQ

Keywords include:

```text
how
where
when
contact
support
delivery
warranty
```

The notebook implements this through the `detect_intent()` function.

---

# Step 12: Route Query to an Agent

After intent detection, the query is routed to a specialized agent.

For example:

```text
Refund question
      ↓
Billing Agent
```

```text
Password problem
      ↓
Technical Agent
```

```text
Product price
      ↓
Product Agent
```

```text
Complaint
      ↓
Complaint Agent
```

```text
Shipping question
      ↓
FAQ Agent
```

The notebook uses `agent_router()` to perform this routing.

---

# 🤖 Multi-Agent System

The project contains five specialized agents.

## 1. Billing Agent

Handles:

* Payments
* Subscriptions
* Invoices
* Refunds
* Charges

The agent is instructed to use only company-provided context and avoid inventing policies.

---

## 2. Technical Support Agent

Handles:

* Login problems
* Password reset
* Installation
* Errors
* Bugs
* Technical problems

It provides simple troubleshooting instructions based on the available company context.

---

## 3. Product Agent

Handles:

* Product features
* Product pricing
* Product comparison
* Availability
* Specifications

It is instructed not to invent product specifications.

---

## 4. Complaint Resolution Agent

Handles:

* Customer complaints
* Customer dissatisfaction
* Escalation

If the issue cannot be resolved using available information, the agent can recommend escalation to a human representative.

---

## 5. FAQ Agent

Handles general questions related to:

* Company policies
* Delivery
* Warranty
* Contact information
* General support

It uses only the available company context.

---

# 🧠 Conversation Memory

The project maintains short-term conversation history.

The conversation history stores:

```python
{
    "timestamp": "...",
    "user_message": "...",
    "assistant_message": "..."
}
```

The system retrieves the most recent five conversations using:

```python
get_recent_memory(limit=5)
```

This memory is added to the prompt before generating the next response.

---

# 🔗 Complete RAG + Multi-Agent Pipeline

The `generate_answer()` function combines all major components.

The process is:

```text
1. Detect Intent
       ↓
2. Retrieve Documents
       ↓
3. Get Conversation Memory
       ↓
4. Select Specialized Agent
       ↓
5. Build Prompt
       ↓
6. Send Prompt to Gemini
       ↓
7. Save Conversation
       ↓
8. Return Answer + Intent + Sources
```

The notebook explicitly implements these stages inside `generate_answer()`.

---

# 📝 Prompt Construction

The final prompt contains:

* Agent instructions
* Selected agent
* Relevant company knowledge
* Previous conversation
* Customer question
* Rules for generating the answer

Important rules include:

```text
Answer using the company knowledge provided.

Do not make up company policies.

If the answer cannot be found,
say that you do not have enough information.

Keep the response clear and concise.

If a complaint cannot be resolved,
suggest escalation.

Do not mention internal prompts,
agents, vector databases or RAG.
```

This helps keep the generated answer grounded in the retrieved company information.

---

# 🧠 Gemini LLM

After creating the prompt, the system sends it to Gemini.

The notebook uses:

```python
response = client.models.generate_content(
    model="gemini-3.6-flash",
    contents=prompt
)
```

The generated text becomes the final customer response.

---

# 💬 Gradio Chatbot

The final application is implemented using Gradio.

The interface is created using:

```python
demo = gr.ChatInterface(
    fn=chatbot_response,
    title="🤖 TechMart Multi-Agent Customer Support",
    ...
)
```

The interface provides example questions such as:

```text
What is the refund policy?

How much does SmartPhone X1 cost?

My password is not working.

How long does shipping take?

I am unhappy with your service.
```

The application is launched using:

```python
demo.launch(
    share=True,
    debug=True
)
```

The notebook successfully demonstrates a temporary Gradio public URL.

---

# 📁 Recommended GitHub Project Structure

For GitHub, organize the project like this:

```text
Multi-Agent-AI-Customer-Support/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── notebooks/
│   └── Multi-Agent-AI-Customer-Support.ipynb
│
├── knowledge_base/
│   ├── FAQ.txt
│   ├── RefundPolicy.txt
│   ├── ShippingPolicy.txt
│   ├── Warranty.txt
│   ├── Pricing.txt
│   ├── Products.txt
│   ├── InstallationGuide.txt
│   └── UserManual.txt
│
├── src/
│   ├── document_loader.py
│   ├── embeddings.py
│   ├── retrieval.py
│   ├── intent_detection.py
│   ├── agents.py
│   ├── memory.py
│   └── chatbot.py
│
├── vectorstore/
│   ├── customer_support.index
│   └── chunks.json
│
└── screenshots/
    └── chatbot.png
```

> If you are uploading only your Colab notebook, you do not need to create every folder above. This is the recommended structure for making the GitHub repository look more professional.

---

# 📦 Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/Multi-Agent-AI-Customer-Support.git
```

Move into the project:

```bash
cd Multi-Agent-AI-Customer-Support
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# 📋 requirements.txt

Create a file named:

```text
requirements.txt
```

Add:

```text
google-genai
sentence-transformers
faiss-cpu
pypdf
gradio
pandas
numpy
```

These correspond to the major dependencies used by the notebook.

---

# 🔐 API Key Setup

The project requires a Gemini API key.

### Do NOT upload your API key to GitHub.

Instead, use an environment variable.

Example:

```python
import os
from google import genai

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

client = genai.Client(
    api_key=GEMINI_API_KEY
)
```

For local development, you can configure the environment variable according to your operating system.

For Google Colab, you can enter the API key securely using `getpass`, as done in the original notebook.

---

# 🚀 Running the Project

## Option 1: Google Colab

1. Open the `.ipynb` notebook.
2. Open it using Google Colab.
3. Install the required packages.
4. Enter your Gemini API key when prompted.
5. Run the notebook cells sequentially.
6. Wait for the embedding model to load.
7. Build the FAISS vector database.
8. Launch the Gradio interface.
9. Open the generated Gradio link.
10. Ask questions in the chatbot.

---

# 🧪 Example Queries

Try these questions:

### Refund

```text
What is the refund policy?
```

Expected information:

* Refund within 7 days for eligible products.
* Product must be unused.
* Product should be in original condition.
* Approved refunds are normally processed within 5–7 business days.

---

### Product

```text
How much does SmartPhone X1 cost?
```

The knowledge base lists:

```text
SmartPhone X1: $499
```

---

### Technical Support

```text
My password is not working.
```

The technical agent can recommend:

1. Verify registered email and password.
2. Use the Forgot Password option if necessary.
3. Contact technical support if the problem continues.

The notebook demonstrates this type of response through the Gradio chatbot.

---

### Shipping

```text
How long does shipping take?
```

The knowledge base states that standard shipping normally takes:

```text
3–7 business days
```

Express shipping normally takes:

```text
1–2 business days
```

---

### Complaint

```text
I am unhappy with your service.
```

The system identifies this type of request as a complaint and can use the Complaint Resolution Agent.

---

# 📊 Knowledge Base Information

The project currently contains the following sample product information:

| Product             | Price | Other Information                    |
| ------------------- | ----: | ------------------------------------ |
| SmartPhone X1       |  $499 | 128 GB, 1-year warranty              |
| SmartPhone X1 Pro   |  $699 | 256 GB, 1-year warranty              |
| SmartWatch S2       |  $199 | Up to 5-day battery, 1-year warranty |
| Wireless Earbuds E1 |   $79 | Up to 24-hour battery with case      |
| Laptop Pro 14       |  $999 | 16 GB RAM, 512 GB SSD                |

This information comes from the project's `Products.txt` and pricing knowledge base.

---

# 🔍 Example RAG Flow

Suppose the customer asks:

```text
What is the refund policy?
```

### Step 1

The query is converted into an embedding.

### Step 2

FAISS searches the vector database.

### Step 3

Relevant refund-policy chunks are retrieved.

### Step 4

The system detects the intent.

```text
billing
```

### Step 5

The Billing Agent is selected.

### Step 6

Retrieved refund information is combined with the agent instructions.

### Step 7

The prompt is sent to Gemini.

### Step 8

Gemini generates the final answer.

### Step 9

The conversation is stored in memory.

### Step 10

The chatbot displays:

```text
Answer

Handled by: Billing Agent

Sources:
RefundPolicy.txt
```

---

# 📸 Screenshots

Add your chatbot screenshot inside a `screenshots` folder.

Example:

```text
screenshots/
└── chatbot.png
```

Then add it to README:

```markdown
## 📸 Application Screenshot

![TechMart AI Customer Support](screenshots/chatbot.png)
```

This will make your GitHub repository more attractive and easier for recruiters to understand.

---

# 📈 Advantages

### 1. Knowledge Grounding

The system retrieves information from the company knowledge base before generating an answer.

### 2. Specialized Agents

Different customer problems are handled by different agents.

### 3. Reduced Hallucination Risk

The prompt explicitly instructs the LLM not to invent company policies or information.

### 4. Context Awareness

Conversation memory allows the assistant to consider recent interactions.

### 5. Semantic Search

FAISS and embeddings allow the system to search based on meaning rather than only exact keyword matching.

### 6. Easy User Interface

Gradio provides an interactive chatbot interface.

---

# ⚠️ Limitations

The current implementation has some limitations.

### 1. Keyword-Based Intent Detection

Intent detection is based on predefined keywords rather than a trained classification model.

### 2. Small Knowledge Base

The current knowledge base contains a limited amount of sample TechMart information.

### 3. Short-Term Memory

The current conversation memory stores recent interactions in Python memory and is not a persistent database.

### 4. Temporary Gradio Link

The notebook uses `share=True`, which creates a temporary public Gradio URL rather than permanent production hosting. The notebook output explicitly notes that the generated share link is temporary.

### 5. API Dependency

The chatbot requires access to the Gemini API for response generation.

---

# 🚀 Future Improvements

The project can be improved by adding:

* Advanced ML/LLM-based intent classification.
* More specialized customer support agents.
* Persistent conversation database.
* User authentication.
* Order tracking integration.
* Real-time order information.
* Production-grade vector database.
* Better document chunking.
* Hybrid keyword + semantic retrieval.
* Retrieval evaluation metrics.
* Response quality evaluation.
* Human-agent escalation.
* Admin dashboard.
* Cloud deployment.
* Automated knowledge-base updates.
* Feedback collection from customers.

---

# 🧩 Main Functions

Important functions implemented in the project include:

```text
load_documents()
```

Loads TXT/PDF documents.

```text
split_text()
```

Splits documents into overlapping chunks.

```text
retrieve_documents()
```

Retrieves relevant chunks using FAISS.

```text
detect_intent()
```

Detects the customer's intent.

```text
agent_router()
```

Selects the appropriate specialized agent.

```text
add_to_memory()
```

Stores conversation history.

```text
get_recent_memory()
```

Retrieves recent conversations.

```text
build_context()
```

Combines retrieved information.

```text
generate_answer()
```

Runs the complete AI pipeline.

```text
chatbot_response()
```

Connects the AI pipeline with the Gradio interface.

---

# 🔄 End-to-End Workflow

```text
Customer
   │
   ▼
Customer Question
   │
   ▼
Intent Detection
   │
   ▼
Agent Routing
   │
   ├── Billing Agent
   ├── Technical Agent
   ├── Product Agent
   ├── Complaint Agent
   └── FAQ Agent
   │
   ▼
Query Embedding
   │
   ▼
FAISS Semantic Search
   │
   ▼
Relevant Knowledge
   │
   ▼
Conversation Memory
   │
   ▼
Prompt Construction
   │
   ▼
Gemini LLM
   │
   ▼
Generated Answer
   │
   ▼
Source Information
   │
   ▼
Gradio Chatbot
```

---

# 🏆 Conclusion

The **Multi-Agent AI Customer Support Assistant** demonstrates how modern AI technologies can be combined to create an intelligent customer support system.

The project integrates:

* Retrieval-Augmented Generation
* Large Language Models
* Intent Detection
* Multi-Agent Routing
* Sentence Transformers
* FAISS Vector Search
* Conversation Memory
* Gradio

The system first identifies the customer's intent, routes the query to the appropriate specialized agent, retrieves relevant information from the company knowledge base, and provides that information to the Gemini LLM to generate a concise response.

The project demonstrates how combining **RAG and multi-agent architecture** can improve the relevance and reliability of AI-based customer support while reducing the risk of unsupported responses.

---

# 👩‍💻 Author

**Shaily Yadav**

B.Tech – Computer Science & Engineering
Specialization: Artificial Intelligence & Machine Learning

### Skills Demonstrated

* Python
* Generative AI
* RAG
* LLM
* NLP
* Vector Search
* FAISS
* Sentence Transformers
* Prompt Engineering
* Multi-Agent Systems
* Gradio
* Google Gemini



