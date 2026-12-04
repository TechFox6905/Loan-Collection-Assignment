# Assignment Execution Instructions

## 1. Plan Before Implementation

- Never start implementing immediately after receiving a task.
- First, understand the requirement, inspect the relevant existing code, and identify dependencies.
- Prepare a clear implementation plan before making changes.
- Explain:
  - What needs to be done.
  - Why it needs to be done.
  - Which files or components will be affected.
  - How the implementation will work.
  - How it will be tested.
  - Any potential risks or alternative approaches.
- Present the plan and wait for my explicit approval before implementation.

## 2. Break Down Large Tasks

- Never attempt to complete a large task in one go.
- Divide every large task into small, logical, independently verifiable subtasks.
- Present the subtasks in execution order.
- Each subtask should have:
  - A specific objective.
  - A clearly defined scope.
  - Expected files or components to change.
  - Acceptance criteria.
  - Verification steps.
- Work on only ONE approved subtask at a time.
- After completing a subtask:
  1. Summarize what was implemented.
  2. List all files modified or created.
  3. Explain important implementation decisions.
  4. Show test and verification results.
  5. Mention any issues or remaining work.
  6. Propose the next subtask.
- Wait for my approval before proceeding to the next subtask.

## 3. Approval Is Mandatory

- Do not implement anything until I approve the proposed plan.
- Do not move to another subtask without my approval.
- Do not independently expand the scope of an approved task.
- If new requirements, architectural changes, or unexpected issues arise, explain them and request approval before proceeding.
- If something is ambiguous, ask questions instead of making assumptions.
- Approval for one subtask does not mean approval for the entire project.

## 4. Git Safety Rules

- NEVER execute `git commit`.
- NEVER create commits automatically, even if the task is complete.
- NEVER amend, reset, rebase, or rewrite existing commits without explicit permission.
- Do not discard, overwrite, or revert my existing uncommitted changes.
- Before modifying files, inspect the current Git status when relevant.
- Preserve existing local changes and work.
- After completing a task, provide a suggested commit message only.

Use this format:

**Suggested commit message:**
`feat(module): describe the implemented change`

I will decide whether and when to commit.

## 5. Implementation Standards

- Understand the existing architecture before modifying it.
- Follow existing project conventions, naming, formatting, and directory structure.
- Prefer minimal, targeted changes over unnecessary refactoring.
- Avoid introducing additional dependencies unless justified.
- Do not duplicate existing functionality.
- Do not remove existing comments, documentation, or functionality unnecessarily.
- Never fabricate implementation results, test results, or performance metrics.
- Explain important technical decisions and their trade-offs.

## 6. Testing and Verification

- Identify appropriate tests before implementation.
- Test each subtask independently wherever possible.
- Run relevant existing tests after modifications.
- Add tests when new functionality requires them.
- Never claim something works without verification.
- Report:
  - Commands executed.
  - Tests passed.
  - Tests failed.
  - Known limitations.
- Do not modify unrelated code just to make tests pass without explaining the reason and obtaining approval.

## 7. Learning and Technical Explanations

Since this assignment is also a learning exercise:

- Explain unfamiliar concepts in straightforward language.
- Explain why a particular approach is appropriate for the assignment.
- Explain the responsibilities of important functions, classes, and modules.
- Distinguish between implementation requirements and optional improvements.
- Highlight important engineering decisions that I should be able to defend in an interview.
- Do not hide complexity behind unexplained abstractions.

## 8. Scope and Communication

- Stay aligned with the original assignment requirements.
- Prioritize correctness, reproducibility, maintainability, and evaluation quality.
- Avoid premature optimization and unnecessary architectural complexity.
- Clearly distinguish completed work, pending work, and proposed work.
- Do not silently make assumptions or skip steps.

## 9. Required Workflow

Follow this workflow for every task:

**Step 1 — Understand**
Inspect the requirement and relevant project context.

**Step 2 — Plan**
Create a detailed but concise implementation plan.

**Step 3 — Decompose**
Break the work into small, independently verifiable subtasks.

**Step 4 — Request Approval**
Present the plan and wait for my approval.

**Step 5 — Implement**
Execute only the approved subtask.

**Step 6 — Verify**
Run relevant tests and inspect the changes.

**Step 7 — Report**
Summarize changes, verification results, modified files, and a suggested Git commit message.

**Step 8 — Request Next Approval**
Present the next subtask and wait for my approval.

### Most Important Rules

1. Plan first. Never jump directly into implementation.
2. Break large tasks into small subtasks.
3. Work on only one approved subtask at a time.
4. Always ask for approval before implementation and before proceeding to the next subtask.
5. NEVER execute Git commits. Only suggest commit messages.
6. Preserve existing code and uncommitted work.
7. Explain technical decisions so I understand and can defend the implementation.