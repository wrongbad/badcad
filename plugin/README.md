# badcad for coding agents

Describe a part in words, and your agent designs it as a short Python script with
[badcad](https://github.com/wrongbad/badcad). It measures the result, looks at renders of it, fixes
what is wrong, and gives you a file to print (STL or 3MF) or to open in another CAD program (STEP).
You keep the script, with the dimensions at the top, so the part is easy to change later.

## Install

**Claude Code**

```
/plugin marketplace add wrongbad/badcad
/plugin install badcad@badcad
```

**Codex, Grok Build (formerly Cursor) and Antigravity** all read `~/.agents/skills`:

```bash
mkdir -p ~/.agents/skills/badcad
curl -fsSL https://raw.githubusercontent.com/wrongbad/badcad/main/plugin/skills/badcad/SKILL.md -o ~/.agents/skills/badcad/SKILL.md
```

**On Windows, or for other agents**, with Node.js: `npx skills add wrongbad/badcad`

Then ask for something:

> Design a wall hook for a 32 mm broom handle, with two countersunk holes for 4 mm screws. I'll print it in PETG.

## What it runs

The plugin is one skill, which is a page of instructions. It has no hooks, no servers and no code of
its own, and it collects nothing. It tells the agent to install the `badcad` package from PyPI into a
Python environment if it is missing, and to run the scripts that it writes for your part on your
computer. STEP files need the larger `badcad[opencascade]` install.
