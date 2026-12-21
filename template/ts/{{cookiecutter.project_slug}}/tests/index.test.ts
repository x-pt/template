import { add, greet } from "../src";

describe("greet", () => {
    it("greets a named user", () => {
        expect(greet("Ada")).toBe("Hello, Ada!");
    });

    it("handles an empty name", () => {
        expect(greet("")).toBe("Hello, !");
    });
});

describe("add", () => {
    it("adds positive integers", () => {
        expect(add(1, 2)).toBe(3);
    });

    it("handles negative and floating point values", () => {
        expect(add(-1, 1)).toBe(0);
        expect(add(0.5, 0.25)).toBe(0.75);
    });
});
