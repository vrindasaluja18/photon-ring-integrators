/**
 * Node check that the JS reader sees exactly what Python wrote.
 *
 *   node js/limence-io.test.mjs <bundle.lmnb> <expected.json>
 *
 * expected.json is {"field": [values...], ...} produced by tests/test_io.py.
 * Exit code 0 means every float64 matched bit for bit.
 */
import { readFileSync } from "node:fs";
import { readLmnb } from "./limence-io.js";

const [, , lmnbPath, jsonPath] = process.argv;
if (!lmnbPath || !jsonPath) {
  console.error("usage: node js/limence-io.test.mjs <bundle.lmnb> <expected.json>");
  process.exit(2);
}

const buffer = readFileSync(lmnbPath);
const expected = JSON.parse(readFileSync(jsonPath, "utf8"));
const { meta, fields } = readLmnb(buffer.buffer.slice(buffer.byteOffset));

let checked = 0;
for (const [name, values] of Object.entries(expected)) {
  const got = fields[name];
  if (!got) throw new Error(`missing field ${name}`);
  if (got.length !== values.length) {
    throw new Error(`${name}: length ${got.length}, expected ${values.length}`);
  }
  for (let i = 0; i < values.length; i++) {
    if (got[i] !== values[i]) {
      throw new Error(`${name}[${i}] = ${got[i]}, python wrote ${values[i]}`);
    }
    checked++;
  }
}
console.log(`ok  ${checked} values across ${Object.keys(expected).length} fields, nrows=${meta.nrows}`);
