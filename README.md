# LLM Assistant

A policy-first LLM assistant that enforces explicit safety rules and structured workflows. Because my friend is working on one, and I got curious about one possible solution.

## Features

- Policy-based refusal/clarification system
- Intent and risk classification
- Tool gating with confirmation flows
- Structured output validation with retries
- Decision logging for transparency

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Create `.env` file:
```bash
cp .env.example .env
```

3. Add your OpenAI API key to `.env`

## Usage

Run the CLI chat interface:
```bash
python -m app.main
```
