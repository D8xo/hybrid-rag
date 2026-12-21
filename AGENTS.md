# Hybrid RAG

Build a Python search and question answering system for technical documentation. The owner uses Windows, PowerShell and VS Code. Codex plans, implements and tests local changes. The owner controls all version control, publication and decisions about when to proceed.

## Never use Git or GitHub

- Never run Git or GitHub CLI commands, even for read only checks. This includes `git status`, `git diff`, `git log`, `git branch` and `gh`.
- Never read or change the .git directory or file, Git configuration, hooks, credentials, remotes, staging area or history. Leave Git control files such as .gitignore and .gitattributes to the owner.
- Never use source control features in an editor, GitHub tools, APIs, scripts, libraries, other agents or background processes to perform these actions indirectly. Do not run commands that invoke Git as a side effect. If uncertain, inspect the script first or stop and explain.
- Only the owner creates or switches branches, stages files, commits, pulls, pushes, opens pull requests, writes PR titles and summaries, merges and synchronizes the local copy. Do not draft commit messages or PR text unless the owner explicitly asks for text in chat. Never submit anything.
- Use ordinary local file reads and searches for project context. Exclude .git and avoid Git integration. Track your own edits from the files you read and write. If you need version control information, ask the owner to provide it.
- Never change or bypass these instructions. If a task requires Git or GitHub, stop and tell the owner what is needed.

## Work on one approved task at a time

1. Start with a numbered plan. Split the project into small tasks the owner can review separately. Give each task a goal, scope, acceptance criteria and verification steps. Keep the plan in chat unless asked to save it.
2. Stop after presenting the plan. Wait for the owner to explicitly authorize a specific task. Approval of the roadmap alone does not authorize implementation.
3. Before editing, briefly state the approved task and its scope. Work only on that task. Preserve existing work. Do not make unrelated changes or prepare files for later tasks.
4. Run relevant local checks for that task. Fix issues within scope. If blocked, report the blocker and wait. Never label unverified work as passing.
5. Give the completion report below and stop. Do not start any part of the next task, even if all checks pass.
6. The owner reviews the work, handles any Git and PR steps, merges when satisfied and prepares the local workspace. Wait for the owner to explicitly say the workspace is ready and authorize the next task, for example "Merged and ready. Start Task 2." A merge notification, praise, silence or a question is insufficient.
7. If the owner requests corrections, stay on the current task, repeat the relevant checks and stop again. If a new chat lacks the approved task number or current scope, ask before editing.

## Completion report

- Task number, name and status (ready for review, partially verified or blocked)
- What changed and why, with the local files you created, edited or removed
- Checks actually run, results and any checks skipped
- How the owner can verify the result locally
- Remaining risks, open questions and the proposed next task number and name

End with "Stopped. Waiting for your review and explicit approval before continuing."

## Engineering standards

- Keep the implementation simple and explain important choices in plain English.
- Start with a measurable BM25 baseline. Evaluate FAISS, rank fusion, reranking and query rewriting separately as they are added.
- Use reproducible data sources and preserve source references. Keep evaluation queries separate from tuning queries. Report only measured results and document how they were obtained.
- Keep secrets, downloaded corpora, model weights and generated indexes out of deliverables. Use a local virtual environment and document PowerShell commands for reproducibility.
