# Usage Guide for {{cookiecutter.project_slug}}

`{{cookiecutter.project_slug}}` exports two small helpers from its entry point.

## `greet`

```typescript
import { greet } from "{{cookiecutter.project_slug}}";

greet("Ada"); // "Hello, Ada!"
```

## `add`

```typescript
import { add } from "{{cookiecutter.project_slug}}";

add(1, 2); // 3
add(-1, 1); // 0
```

## Run as a script

```bash
pnpm build
node dist/index.mjs
```

Running `dist/index.mjs` directly prints `Hello, world!`.
