import { defineConfig } from "vite-plus";

export default defineConfig({
    pack: {
        dts: true,
    },
    test: {
        coverage: {
            enabled: true,
            provider: "v8",
            reporter: ["text-summary", "lcov"],
            include: ["src/**/*.ts"],
        },
    },
    lint: {
        options: {
            typeAware: true,
            typeCheck: true,
        },
    },
    fmt: {
        ignorePatterns: [".github/**", "docs/**", "*.md", "*.yml", "*.yaml", "*.toml"],
    },
    staged: {
        "*.{ts,tsx,js,jsx,json}": "vp check --fix",
    },
});
