# Nexus Workplace Intelligence Hub

> Four specialised AI agents with live web search, in one chat interface, for everyday workplace tasks: research, communications, data analysis and operations.

## Overview

Workplace tasks such as "what are competitors doing?", "write this announcement", "what does this metric mean?" and "how do we automate this process?" usually mean switching between a search engine, documents, spreadsheets and a blank email. The Hub puts a specialist agent for each of these behind one screen. Each agent is a [Claude](https://www.anthropic.com) model with a role-specific system prompt and the Anthropic **web search** tool, so answers can use current information instead of only training data.

A small Express server sits between the browser and the Anthropic API so your API key never reaches the client.

## The four agents

| Agent | Purpose | Output structure |
|---|---|---|
| ⚡ **Research Agent** | Market intel, competitor moves, industry signals | Live Intelligence Brief → Key Findings → Action Signals |
| ✉️ **Comms Agent** | Emails, Slack messages, announcements in the right tone | Draft → Tone Notes → Variations (formal / casual) |
| 📊 **Data Analyst Agent** | Interpret metrics and benchmark performance | Analysis → What This Means → Benchmarks → Next Measurements |
| ⚙️ **Ops Automation Agent** | Map workflows, find friction, propose automation | Workflow Analysis → Friction Points → Automation Opportunities → Recommended Tools |

## Features

- Pick an agent from the sidebar; each has its own persona, colour and three **quick prompts**.
- Multi-turn conversation: the full history is sent with each message so follow-ups work.
- Responses rendered as Markdown (headings, lists, emphasis).
- Typing indicator, error banner, and a **server connected / offline** badge.
- Keyboard shortcuts: `Enter` sends, `Shift+Enter` adds a new line.
- Session panel showing message count and active agent.
- API key is held server-side only.

## Architecture

```
┌────────────────────────┐   POST /api/chat   ┌──────────────────────────┐   HTTPS   ┌───────────────────────┐
│ React client (port 3000)│ ────────────────► │ Express proxy (port 3001) │ ────────► │ Anthropic Messages API │
│ agent picker · chat UI │ ◄──────────────── │ picks system prompt,      │ ◄──────── │ + web_search tool      │
└────────────────────────┘  {content, usage}  │ adds API key, flattens    │           └───────────────────────┘
                                              │ text blocks               │
                                              └──────────────────────────┘
```

In development, the client's `proxy` setting forwards `/api/*` and `/health` to port 3001. Full design: [`docs/05-SDS.md`](docs/05-SDS.md).

## Tech stack

| Layer | Technology |
|---|---|
| Client | React 18.3, Create React App (`react-scripts` 5.0.1), `react-markdown` 9 |
| Server | Node.js, Express 4.19, `cors`, `dotenv`, `node-fetch` 2 |
| AI | Anthropic Messages API, model `claude-sonnet-4-6`, tool `web_search_20250305`, `max_tokens` 1500 |
| Tooling | `concurrently` (run both apps), `nodemon` (server reload) |

## Repository structure

```
Nexus-workplace-intel-hub/
├── client/
│   ├── public/index.html
│   └── src/
│       ├── index.js          React entry point
│       ├── App.js            Layout, state, send/switch logic
│       ├── agents.js         Agent personas and quick prompts
│       ├── api.js            fetch wrappers: sendAgentMessage, checkServerHealth
│       └── components.js     MessageBubble, AgentCard, StatusBadge, ErrorBanner, ...
├── server/
│   └── index.js              /health and /api/chat, agent system prompts
├── docs/                     Requirements, process map, UAT, SRS, SDS
├── package.json              Root scripts (install:all, dev, build, start)
└── .gitignore
```

## Getting started

### Prerequisites

- Node.js 18 or newer and npm
- An Anthropic API key with web search enabled for your organisation

### Install

```bash
git clone https://github.com/Branwilli/Projects.git
cd Projects/Nexus-workplace-intel-hub
npm run install:all
```

### Configure

```bash
echo "ANTHROPIC_API_KEY=sk-ant-your-key-here" > server/.env
```

### Run (development)

```bash
npm run dev
```

- Client: <http://localhost:3000>
- Server: <http://localhost:3001> (check <http://localhost:3001/health>)

The header badge turns green ("Server connected") when the client can reach the server.

## Configuration

Set in `server/.env`:

| Variable | Required | Default | Description |
|---|---|---|---|
| `ANTHROPIC_API_KEY` | Yes | none | Your Anthropic API key. Without it `/api/chat` returns HTTP 500 |
| `PORT` | No | `3001` | Server port. If changed, update `"proxy"` in `client/package.json` |

The model name, `max_tokens` and the CORS origin (`http://localhost:3000`) are currently constants in `server/index.js`.

## API reference

### `GET /health`

```json
{ "status": "ok", "timestamp": "2026-12-18T20:00:00.000Z" }
```

### `POST /api/chat`

Request:

```json
{
  "agentId": "researcher",
  "messages": [
    { "role": "user", "content": "What are the latest trends in AI workplace tools?" }
  ]
}
```

`agentId` is one of `researcher`, `comms`, `analyst`, `ops`. Unknown or missing values fall back to a generic assistant prompt.

Response `200`:

```json
{ "content": "📡 LIVE INTELLIGENCE BRIEF ...", "usage": { "input_tokens": 0, "output_tokens": 0 }, "stop_reason": "end_turn" }
```

| Status | Meaning |
|---|---|
| 400 | `messages` missing or not an array |
| 500 | API key not configured, or unexpected server error |
| other | Status forwarded from the Anthropic API, with its error message |

Test with curl:

```bash
curl -X POST http://localhost:3001/api/chat \
  -H "Content-Type: application/json" \
  -d '{"agentId":"comms","messages":[{"role":"user","content":"Draft a Slack message announcing our new AI tool"}]}'
```

## Scripts

| Command (repo root) | Action |
|---|---|
| `npm run install:all` | Install root, client and server dependencies |
| `npm run dev` | Run server (nodemon) and client together |
| `npm run dev:server` / `dev:client` | Run one side only |
| `npm run build` | Production build of the client into `client/build/` |
| `npm start` | Start the API server only |

## Known limitations

This is a prototype. The main items to address before wider use (details in [`docs/05-SDS.md` §12](docs/05-SDS.md#12-known-defects-and-technical-debt)):

- **No authentication or rate limiting.** Anyone who can reach the server can spend your API quota. CORS does not stop non-browser callers.
- **Request body can override the system prompt.** `/api/chat` accepts a `systemPrompt` field that replaces the agent prompt.
- **Responses can be cut off** at 1500 tokens and the UI does not say so. Sources (citations) from web search are discarded, so claims cannot be checked in the UI.
- **Production serving is incomplete.** `npm start` runs only the API; the built client is not served and `/api` is a relative path.
- No persistence: refreshing the page or switching agent clears the conversation.
- No automated tests; README and `.env.example` were missing before this rewrite.

## Contributing

1. Fork and branch: `git checkout -b feature/my-change`
2. Keep changes focused; run `npm run dev` and check the affected flow against the UAT document.
3. Open a pull request describing the change and how you tested it.

## Security and privacy

- Never commit `server/.env` (already in `.gitignore`).
- Everything typed into the chat is sent to the Anthropic API, and agents may issue web searches derived from it. Do not paste confidential or personal data unless your organisation's policy allows it.
- AI output can be wrong or out of date. Treat research briefs and benchmarks as leads to verify, not facts.

## License

No license file is included yet. Add one (for example MIT) before sharing or accepting contributions.
