# Getting Started

## What this is
Spackle Golem answers questions from this knowledge base and stages corrections for human
review. The KB is read-only to the bot; nothing changes without `/approve`.

## Kickoff
The project kickoff is April 1 every year, in the main hall.

## Commands
- Ask by @mentioning the bot or DMing it, or use `/ask <question>`.
- Suggestions and corrections from chat land in an inbox, never directly in the docs.

## Adding knowledge
Put markdown files in `kb/` and run `/reindex`. Each file can have any number of `#` headings;
each heading becomes a retrieval chunk boundary.
