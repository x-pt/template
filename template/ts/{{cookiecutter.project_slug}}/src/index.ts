import { fileURLToPath } from "node:url";

export function greet(name: string): string {
    return `Hello, ${name}!`;
}

export function add(a: number, b: number): number {
    return a + b;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
    console.log(greet("world"));
}
