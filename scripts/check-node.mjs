const [major, minor] = process.versions.node.split('.').map(Number)
const supported = (major === 20 && minor >= 19) || major >= 22

if (!supported) {
  console.error(
    `Node.js 20.19+ or 22.12+ is required; found ${process.versions.node}.`,
  )
  process.exit(1)
}
