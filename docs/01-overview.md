# 01 — Overview

KeepClue keeps decisions, rules, progress and lessons across coding sessions. Agents on the
same machine share a SQLite store and a local embedding model through MCP. The first
connector starts the service. After the last connector exits, the service waits five
minutes by default and shuts down. Model weights are cached locally on first use.

## A project across two sessions

Register a project once. Each call below uses the [MCP tools](05-mcp-api.md).

```python
create_project(name="checkout-api")
remember(project="checkout-api", type="decision", topic_key="auth/tokens",
         content="Keep refresh tokens in HTTP-only cookies to limit script access.",
         related_files=["src/auth/jwt.ts"])
```

In a later session, choose a read operation based on what you know.

```python
browse(project="checkout-api", type="rule")             # recent project and global rules
search(project="checkout-api", query="token storage")  # ranked active memories
get(project="checkout-api", topic_key="auth/tokens")   # current decision and version history
```

The first two calls include global records in the same result limit. An exact key belongs
to one scope. Use `scope="all"` with search or browse to include other projects.

When the decision changes, save the new text under the same key. The previous version
remains accessible by ID. The writer controls revisions. Similar wording alone never
replaces an existing decision. For an experimental synthesized answer, MCP callers can
request `recall(query="Where are tokens stored?", project="checkout-api", force=True)`.

See [installation and usage](13-usage.md), [architecture](03-architecture.md),
[model settings](06-models.md) and [implementation status](10-roadmap.md).
