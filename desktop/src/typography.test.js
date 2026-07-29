import { readFileSync } from "node:fs"
import { fileURLToPath } from "node:url"

import { describe, expect, it } from "vitest"

const readStylesheet = (name) =>
  readFileSync(fileURLToPath(new URL(name, import.meta.url)), "utf8")

describe("typography", () => {
  it("uses the locally bundled Jost family throughout the interface", () => {
    const globalStyles = readStylesheet("./index.css")
    const appStyles = readStylesheet("./App.css")
    const allStyles = `${globalStyles}\n${appStyles}`

    expect(globalStyles).toContain('font-family: "Jost"')
    expect(globalStyles).toContain("jost-variable.ttf")
    expect(allStyles).not.toContain("Heming")
    expect(allStyles).not.toMatch(/font-family:\s*ui-sans-serif/)
  })
})
